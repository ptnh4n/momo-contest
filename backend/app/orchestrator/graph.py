"""
graph.py — LangGraph StateGraph Orchestrator (6 bước chuẩn CONTEXT.md + Privilege Separation).

Luồng nút:
  privacy_ingress -> pre_guardrail -> llm_planner <-> tool_executor -> post_checkpoint -> finalize
"""

import json
import logging
import re
import sqlite3
from typing import Any, Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

logger = logging.getLogger(__name__)

from app.db.connection import transaction
from app.db.repo.aliases import upsert_alias
from app.orchestrator.config import OrchestratorConfig
from app.orchestrator.conversation_memory import ConversationMemoryStore, ConversationState
from app.orchestrator.demo_cache import CachedPlan, DemoPlanCache, _OCR_SPLIT_DEMO_RE, canonicalize_cache_key
from app.orchestrator.gatekeeper_hook import (
    GatekeeperHook,
    NoOpGatekeeperHook,
    merge_guardrail_and_gatekeeper,
)
from app.orchestrator.llm_client import (
    BasePlannerClient,
    GeminiPlannerClient,
    PlannerUnavailableError,
    ToolCall,
)
from app.orchestrator.ocr import OcrReceiptService
from app.orchestrator.pending_alias import (
    PendingAliasStore,
    is_affirmative_reply,
    is_negative_reply,
)
from app.orchestrator.privacy_guard import OutboundAuditLog, PiiLeakBlockedError, PrivacyGuard
from app.orchestrator.tools import (
    ToolExecutionContext,
    ToolRegistry,
    build_gemini_tool_declarations,
)
from app.wallet.currency_parser import parse_currency
from app.wallet.guardrails import SourceType, check_scam_blacklist, enforce_no_ocr_alias
from app.wallet.privacy_proxy import _mask_account_tail, _sanitize_alias_no_pii
from app.wallet.schemas import (
    ChatRequest,
    ChatResponse,
    ClarifyChoice,
    ClarifyOptionItem,
    ClarifyOptions,
)
from app.wallet.service import (
    ClarifyContextStore,
    WalletError,
    _BANK_RE,
    _PendingClarify,
    _build_response_from_existing_draft,
    _extract_bank_code,
    _extract_recipient_query,
    create_draft_transfer,
    handle_chat_message,
    lookup_contact,
)

# Cụm từ chỉ ý định chuyển tiền (dùng để kích hoạt chặn số tiền mơ hồ kiểu "chuyển 500 cho Nam")
_TRANSFER_INTENT_RE = re.compile(
    r"\b(?:chuyển|chuyen|ck|gửi|gui|bắn|ban|trả|tra|nộp|nop|đóng|dong|thanh\s*toán|thanh\s*toan)\b",
    re.IGNORECASE,
)
# Loại bỏ cụm số phi tiền tệ ("4 người", "3 bạn", "tháng 11", "bàn 5") trước khi kiểm tra currency mơ hồ
_NON_MONEY_PRE_RE = re.compile(
    r"(?i)\b(?:tháng|thang|ngày|ngay|năm|nam|bàn|ban|lần|lan|mức|muc|quận|quan|"
    r"phòng|phong|tầng|tang|lớp|lop|nhóm|nhom|top|mã|ma|số|so)\s+\d{1,4}\b"
)
_NON_MONEY_POST_RE = re.compile(
    r"(?i)\b\d{1,4}\s*(?:người|nguoi|bạn|ban|đứa|dua|lần|lan|lượt|luot|phút|phut|giờ|gio|"
    r"ngày|ngay|tháng|thang|tuần|tuan|năm|nam|món|mon|ly|cốc|coc|phần|phan|suất|suat|%)\b"
)
_DISPLAY_TOKEN_RE = re.compile(r"<(ACCT|PHONE|CCCD)_\d+>")
_REPEAT_TRANSFER_RE = re.compile(
    r"(?i)(?:y\s+chang|giống\s+(?:vậy|vay|cái\s+trước|cai\s+truoc|lần\s+trước|lan\s+truoc|giao\s+dịch\s+(?:trước|vừa)|vừa\s+rồi)|"
    r"giong\s+(?:vay|cai\s+truoc|lan\s+truoc|vua\s+roi)|như\s+(?:cũ|cu|trước|truoc|vậy|vay|vừa\s+rồi|vua\s+roi)|"
    r"nhu\s+(?:cu|truoc|vay|vua\s+roi)|thêm\s+(?:\d+|một|mot)\s*(?:lần|lan|lượt|luot)|"
    r"them\s+(?:\d+|mot)\s*(?:lan|luot)|lần\s+nữa|lan\s+nua|lại\s+lần|lai\s+lan|như\s+vừa\s+nãy|nhu\s+vua\s+nay)"
)


class AgentState(TypedDict, total=False):
    req: ChatRequest
    intent_id: str
    conv_key: str
    conv_meta: ConversationState | None
    session_id: str
    masked_message: str
    acct_token: str | None
    has_image: bool
    image_id: str | None
    prior_ctx: _PendingClarify | None
    clarify_hint: str | None
    selected_contact_id: str | None
    had_prior_history: bool
    used_cached_plan: bool
    history: list[dict[str, Any]]
    pending_tool_calls: list[ToolCall]
    llm_final_text: str
    memory_model_text: str | None
    skip_memory_record: bool
    step_count: int
    tool_ctx: ToolExecutionContext
    short_circuit: bool
    final_response: ChatResponse | None


def _strip_non_money_counts(text: str) -> str:
    cleaned = _NON_MONEY_PRE_RE.sub(" ", text)
    cleaned = _NON_MONEY_POST_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _collect_user_forbidden_pii(conn: sqlite3.Connection, user_id: str) -> set[str]:
    """Thu thập STK danh bạ thật của user để đảm bảo không bao giờ lọt ra Gemini."""
    rows = conn.execute(
        "SELECT account_number FROM contacts WHERE owner_id = ?",
        (user_id,),
    ).fetchall()
    return {str(r["account_number"]) for r in rows if r["account_number"]}


def _lookup_zero_pii_contact_summary(
    conn: sqlite3.Connection,
    user_id: str,
    contact_id: str,
) -> tuple[str, str, str] | None:
    """Trả về (alias_safe, bank_code, masked_acct) chuẩn Zero-PII cho contact_id."""
    c_row = conn.execute(
        "SELECT full_name, account_number, bank_code FROM contacts WHERE contact_id = ? AND owner_id = ?",
        (contact_id, user_id),
    ).fetchone()
    if c_row is None:
        return None
    a_row = conn.execute(
        """
        SELECT alias_raw FROM contact_aliases
        WHERE contact_id = ?
        ORDER BY usage_count DESC, id ASC
        LIMIT 1
        """,
        (contact_id,),
    ).fetchone()
    raw_alias = str(a_row["alias_raw"]) if a_row is not None else str(c_row["full_name"])
    return (
        _sanitize_alias_no_pii(raw_alias),
        str(c_row["bank_code"]),
        _mask_account_tail(str(c_row["account_number"])),
    )


class SafePayOrchestrator:
    """
    Facade điều phối LangGraph + Gemini + PrivacyGuard + RapidOCR + Hard Guardrails + Gatekeeper Hook.
    """

    def __init__(
        self,
        *,
        config: OrchestratorConfig,
        privacy_guard: PrivacyGuard,
        clarify_store: ClarifyContextStore,
        pending_alias_store: PendingAliasStore | None = None,
        conversation_memory: ConversationMemoryStore | None = None,
        ocr_service: OcrReceiptService | None = None,
        planner_client: BasePlannerClient | None = None,
        gatekeeper_hook: GatekeeperHook | None = None,
        audit_log: OutboundAuditLog | None = None,
        demo_cache: DemoPlanCache | None = None,
    ) -> None:
        self.config = config
        self.privacy_guard = privacy_guard
        self.clarify_store = clarify_store
        self.pending_alias_store = pending_alias_store or PendingAliasStore()
        self.conversation_memory = conversation_memory or ConversationMemoryStore()
        self.ocr_service = ocr_service or OcrReceiptService(privacy_guard=privacy_guard)
        self.audit_log = audit_log or OutboundAuditLog()
        self.gatekeeper_hook: GatekeeperHook = gatekeeper_hook or NoOpGatekeeperHook()
        self.demo_cache: DemoPlanCache = demo_cache or DemoPlanCache(
            ttl_seconds=config.demo_cache_ttl_sec,
            max_entries=config.demo_cache_max_entries,
        )
        self.tool_registry = ToolRegistry()
        self.tool_declarations = build_gemini_tool_declarations()

        if planner_client is not None:
            self.planner_client: BasePlannerClient | None = planner_client
        elif config.mode != "deterministic" and config.has_api_key:
            self.planner_client = GeminiPlannerClient(
                config=config,
                privacy_guard=privacy_guard,
                audit_log=self.audit_log,
            )
        else:
            self.planner_client = None

        self._graph = self._build_graph()

    def clear_user_state(self, user_id: str) -> None:
        """Xóa toàn bộ bộ nhớ hội thoại và trạng thái tạm trong RAM của user."""
        self.conversation_memory.clear_user(user_id)
        self.pending_alias_store.pop(user_id)
        self.clarify_store.clear_user(user_id)

    def _format_reply_tokens_for_display(self, session_id: str, text: str) -> str:
        """Ẩn placeholder <ACCT_k>/<PHONE_k> thành dạng ****xxx hoặc mô tả tự nhiên khi hiển thị cho user."""
        if not text or "<" not in text:
            return text

        def _repl(match: re.Match[str]) -> str:
            tok = match.group(0)
            kind = match.group(1)
            raw = self.privacy_guard.resolve_token(session_id, tok)
            if kind == "ACCT":
                return _mask_account_tail(raw) if raw else "tài khoản vừa cung cấp"
            if kind == "PHONE":
                return _mask_account_tail(raw) if raw else "số điện thoại vừa cung cấp"
            return "số CCCD vừa cung cấp"

        return _DISPLAY_TOKEN_RE.sub(_repl, text)

    @property
    def is_llm_enabled(self) -> bool:
        return self.config.mode != "deterministic" and self.planner_client is not None

    @property
    def gatekeeper_loaded(self) -> bool:
        return bool(self.gatekeeper_hook.is_loaded)

    def _reset_tool_ctx_after_cache_miss(self, tool_ctx: ToolExecutionContext) -> None:
        tool_ctx.tool_trace.clear()
        tool_ctx.last_lookup_query = None
        tool_ctx.last_lookup_matches = []
        tool_ctx.last_fuzzy_matches = []
        tool_ctx.last_matched_count = 0
        tool_ctx.last_contact_id = None
        tool_ctx.ocr_used = False
        tool_ctx.last_masked_ocr_text = ""

    def _is_cache_eligible_turn(self, state: AgentState) -> bool:
        req = state["req"]
        return (
            int(state.get("step_count", 0)) == 0
            and not state.get("had_prior_history")
            and req.clarify_choice is None
            and state.get("clarify_hint") is None
        )

    def _execute_cached_plan(
        self, plan: CachedPlan, state: AgentState
    ) -> dict[str, Any] | None:
        """
        Thực thi lại kế hoạch Zero-PII từ DemoPlanCache qua chính ToolRegistry thật:
        - Luôn sinh `tx_id` mới theo `intent_id` hiện tại.
        - Luôn chạy De-mask theo `session_id` hiện tại, Hard Guardrails & ONNX Gatekeeper.
        - Nếu DB thay đổi làm kế hoạch không khớp (VD: xóa danh bạ), trả None để gọi Gemini thật.
        """
        tool_ctx = state["tool_ctx"]

        if plan.kind == "text_reply":
            if not plan.reply_text:
                return None
            logger.info("DemoPlanCache hit (%s, kind=text_reply).", plan.source)
            return {
                "pending_tool_calls": [],
                "llm_final_text": plan.reply_text,
                "used_cached_plan": True,
            }

        if plan.kind in ("contact_transfer", "contact_lookup_clarify"):
            if not plan.contact_query:
                return None
            self.tool_registry.execute(
                tool_ctx, "lookup_contact", {"query": plan.contact_query}
            )
            matches = tool_ctx.last_lookup_matches
            if len(matches) >= 2:
                logger.info(
                    "DemoPlanCache hit (%s, kind=%s -> clarify %d contacts).",
                    plan.source,
                    plan.kind,
                    len(matches),
                )
                return {
                    "pending_tool_calls": [],
                    "llm_final_text": "Tìm thấy nhiều người nhận trùng tên. Vui lòng chọn đúng người.",
                    "tool_ctx": tool_ctx,
                    "used_cached_plan": True,
                }
            if len(matches) == 1 and plan.kind == "contact_transfer" and plan.amount and plan.amount > 0:
                match = matches[0]
                self.tool_registry.execute(
                    tool_ctx,
                    "create_draft_transfer",
                    {
                        "intent_id": tool_ctx.intent_id,
                        "recipient_ref": match["contact_id"],
                        "bank_code": match["bank_code"],
                        "amount": plan.amount,
                        "note": plan.note or tool_ctx.masked_user_message,
                        "source_type": "CHAT_CONTACT",
                    },
                )
                if (
                    tool_ctx.draft_response is not None
                    or tool_ctx.clarify_response is not None
                    or tool_ctx.terminal_wallet_error is not None
                ):
                    logger.info(
                        "DemoPlanCache hit (%s, kind=contact_transfer).",
                        plan.source,
                    )
                    return {
                        "pending_tool_calls": [],
                        "llm_final_text": "",
                        "tool_ctx": tool_ctx,
                        "used_cached_plan": True,
                    }
            self._reset_tool_ctx_after_cache_miss(tool_ctx)
            return None

        if plan.kind == "raw_acct_transfer":
            recipient_ref = state.get("acct_token") or plan.recipient_ref
            if not recipient_ref or not plan.amount or plan.amount <= 0:
                return None
            self.tool_registry.execute(
                tool_ctx,
                "create_draft_transfer",
                {
                    "intent_id": tool_ctx.intent_id,
                    "recipient_ref": recipient_ref,
                    "bank_code": plan.bank_code,
                    "amount": plan.amount,
                    "note": plan.note or tool_ctx.masked_user_message,
                    "source_type": "CHAT_RAW_ACCT",
                    "suggested_alias": plan.suggested_alias,
                },
            )
            if (
                tool_ctx.draft_response is not None
                or tool_ctx.clarify_response is not None
                or tool_ctx.terminal_wallet_error is not None
            ):
                logger.info(
                    "DemoPlanCache hit (%s, kind=raw_acct_transfer).",
                    plan.source,
                )
                return {
                    "pending_tool_calls": [],
                    "llm_final_text": "",
                    "tool_ctx": tool_ctx,
                    "used_cached_plan": True,
                }
            self._reset_tool_ctx_after_cache_miss(tool_ctx)
            return None

        if plan.kind == "ocr_bill_split":
            image_id = state.get("image_id")
            if (
                not state.get("has_image")
                or not image_id
                or not plan.split_people
                or plan.split_people <= 0
                or not plan.contact_query
            ):
                return None
            receipt = self.tool_registry.execute(
                tool_ctx, "parse_receipt_image", {"image_id": image_id}
            )
            total = receipt.get("detected_total_vnd")
            if not isinstance(total, int) or total <= 0 or total % plan.split_people != 0:
                self._reset_tool_ctx_after_cache_miss(tool_ctx)
                return None
            per_person = total // plan.split_people
            self.tool_registry.execute(
                tool_ctx, "lookup_contact", {"query": plan.contact_query}
            )
            matches = tool_ctx.last_lookup_matches
            if len(matches) == 1:
                match = matches[0]
                self.tool_registry.execute(
                    tool_ctx,
                    "create_draft_transfer",
                    {
                        "intent_id": tool_ctx.intent_id,
                        "recipient_ref": match["contact_id"],
                        "bank_code": match["bank_code"],
                        "amount": per_person,
                        "note": tool_ctx.masked_user_message,
                        "source_type": "OCR_RECEIPT",
                    },
                )
                if (
                    tool_ctx.draft_response is not None
                    or tool_ctx.clarify_response is not None
                    or tool_ctx.terminal_wallet_error is not None
                ):
                    logger.info(
                        "DemoPlanCache hit (%s, kind=ocr_bill_split).",
                        plan.source,
                    )
                    return {
                        "pending_tool_calls": [],
                        "llm_final_text": "",
                        "tool_ctx": tool_ctx,
                        "used_cached_plan": True,
                    }
            elif len(matches) >= 2:
                self.clarify_store.put(
                    tool_ctx.intent_id,
                    _PendingClarify(
                        user_id=tool_ctx.user_id,
                        masked_message=tool_ctx.masked_user_message,
                        source_type="OCR_RECEIPT",
                        amount=per_person,
                        recipient_query=plan.contact_query,
                        acct_token=None,
                        bank_code="MB",
                        suggested_alias=None,
                        session_id=tool_ctx.session_id,
                        expires_at=0.0,
                    ),
                )
                options = [
                    ClarifyOptionItem(
                        label=f"{m['alias']} — {m['bank_code']} {m['masked_acct']}",
                        contact_id=m["contact_id"],
                    )
                    for m in matches
                ]
                tool_ctx.clarify_response = ChatResponse(
                    reply_text="Tìm thấy nhiều người nhận trùng tên. Vui lòng chọn đúng người.",
                    decision="CLARIFY",
                    risk_score=0.0,
                    xai_reasons=["AMBIGUOUS_CONTACT: Có từ 2 danh bạ khớp từ khóa."],
                    draft=None,
                    clarify_options=ClarifyOptions(kind="CONTACT", options=options),
                    new_balance=None,
                )
                return {
                    "pending_tool_calls": [],
                    "llm_final_text": "",
                    "tool_ctx": tool_ctx,
                    "used_cached_plan": True,
                }
            self._reset_tool_ctx_after_cache_miss(tool_ctx)
            return None

        return None

    def _run_deterministic_fallback(
        self, conn: sqlite3.Connection, state: AgentState
    ) -> dict[str, Any]:
        """Tầng dự phòng cục bộ cuối cùng khi toàn bộ Gemini key/model đều 429/503."""
        req = state["req"]
        tool_ctx = state["tool_ctx"]
        fallback_req = req
        masked_ocr_text: str | None = tool_ctx.last_masked_ocr_text or None

        if state.get("has_image") and state.get("image_id") and req.clarify_choice is None:
            receipt = self.ocr_service.parse_receipt(
                req.user_id,
                state["session_id"],
                str(state["image_id"]),
                require_total_label=False,
            )
            masked_ocr_text = str(receipt.get("masked_ocr_text") or "").strip() or None
            key = canonicalize_cache_key(state.get("masked_message") or "")
            m = _OCR_SPLIT_DEMO_RE.fullmatch(key)
            total = receipt.get("detected_total_vnd")
            if m is not None and isinstance(total, int) and total > 0:
                people = int(m.group(1) or m.group(2))
                target = (m.group(3) or "").strip()
                if people > 0 and total % people == 0 and target:
                    fallback_req = req.model_copy(
                        update={
                            "message": f"Chuyển cho {target}",
                            "clarify_choice": ClarifyChoice(amount=total // people),
                        }
                    )

        try:
            resp = handle_chat_message(
                conn,
                fallback_req,
                proxy=self.privacy_guard.proxy,
                clarify_store=self.clarify_store,
                gatekeeper_hook=self.gatekeeper_hook,
                masked_ocr_text=masked_ocr_text,
            )
        except WalletError as exc:
            tool_ctx.terminal_wallet_error = exc
            return {
                "pending_tool_calls": [],
                "llm_final_text": "",
                "tool_ctx": tool_ctx,
                "used_cached_plan": True,
            }

        return {
            "pending_tool_calls": [],
            "used_cached_plan": True,
            "final_response": resp,
        }

    def _maybe_store_dynamic_plan(
        self,
        conn: sqlite3.Connection,
        state: AgentState,
        final_response: ChatResponse,
        *,
        awaiting_amount: bool = False,
    ) -> None:
        """Lưu kế hoạch single-turn sạch PII vào Dynamic LRU Cache sau khi Gemini suy luận thành công."""
        if self.config.demo_cache_mode not in ("proactive", "fallback"):
            return
        if (
            state.get("used_cached_plan")
            or state.get("short_circuit")
            or state.get("skip_memory_record")
            or state.get("had_prior_history")
            or state.get("has_image")
            or state.get("clarify_hint") is not None
            or state["req"].clarify_choice is not None
        ):
            return

        tool_ctx = state.get("tool_ctx")
        session_id = state.get("session_id")
        masked_message = state.get("masked_message") or ""
        if tool_ctx is None or not session_id or not masked_message:
            return
        if (
            tool_ctx.terminal_wallet_error is not None
            or tool_ctx.pending_confirm_transfer
            or tool_ctx.no_ocr_alias_blocked
            or tool_ctx.alias_saved_direct
            or "upsert_contact_alias" in tool_ctx.tool_trace
            or "get_recent_transactions" in tool_ctx.tool_trace
        ):
            return

        candidate: CachedPlan | None = None
        if (
            len(tool_ctx.tool_trace) == 0
            and final_response.draft is None
            and final_response.clarify_options is None
            and final_response.decision == "CLARIFY"
            and not awaiting_amount
            and final_response.reply_text
            and not _DISPLAY_TOKEN_RE.search(final_response.reply_text)
        ):
            candidate = CachedPlan(
                kind="text_reply",
                source="dynamic_cache",
                reply_text=final_response.reply_text,
            )
        elif (
            tool_ctx.tool_trace == ["lookup_contact", "create_draft_transfer"]
            and tool_ctx.last_lookup_query
            and len(tool_ctx.last_lookup_matches) == 1
            and final_response.draft is not None
            and final_response.draft.source_type == "CHAT_CONTACT"
        ):
            candidate = CachedPlan(
                kind="contact_transfer",
                source="dynamic_cache",
                contact_query=tool_ctx.last_lookup_query,
                amount=final_response.draft.amount,
                note=masked_message,
            )
        elif (
            tool_ctx.last_lookup_query
            and len(tool_ctx.last_lookup_matches) >= 2
            and final_response.clarify_options is not None
            and final_response.clarify_options.kind == "CONTACT"
        ):
            candidate = CachedPlan(
                kind="contact_lookup_clarify",
                source="dynamic_cache",
                contact_query=tool_ctx.last_lookup_query,
            )
        elif (
            "create_draft_transfer" in tool_ctx.tool_trace
            and "lookup_contact" not in tool_ctx.tool_trace
            and state.get("acct_token") is not None
            and final_response.draft is not None
            and final_response.draft.source_type == "CHAT_RAW_ACCT"
        ):
            candidate = CachedPlan(
                kind="raw_acct_transfer",
                source="dynamic_cache",
                recipient_ref=state["acct_token"],
                bank_code=final_response.draft.bank_code,
                amount=final_response.draft.amount,
                note=masked_message,
                suggested_alias=final_response.draft.suggested_alias,
            )

        if candidate is None:
            return

        # Fail-closed Zero-PII check trước khi lưu vào cache động
        extra_forbidden = _collect_user_forbidden_pii(conn, tool_ctx.user_id)
        try:
            self.privacy_guard.assert_zero_pii_outbound(
                session_id,
                {"key": masked_message, "plan": candidate.to_audit_dict()},
                extra_forbidden=extra_forbidden,
            )
        except PiiLeakBlockedError:
            logger.warning("Bỏ qua lưu DemoPlanCache vì phát hiện PII chưa ẩn danh.")
            return

        self.demo_cache.put_dynamic(masked_message=masked_message, plan=candidate)

    def handle_chat(self, conn: sqlite3.Connection, req: ChatRequest) -> ChatResponse:
        if self.planner_client is None:
            raise PlannerUnavailableError("Orchestrator chưa cấu hình LLM Planner Client.")

        initial_state: AgentState = {
            "req": req,
            "intent_id": str(req.intent_id),
            "step_count": 0,
            "short_circuit": False,
            "history": [],
            "pending_tool_calls": [],
            "llm_final_text": "",
            "memory_model_text": None,
            "skip_memory_record": False,
            "clarify_hint": None,
            "selected_contact_id": None,
            "had_prior_history": False,
            "used_cached_plan": False,
            "final_response": None,
        }
        # Truyền conn qua config["configurable"] để không đưa sqlite3.Connection vào state serialization
        out_state = self._graph.invoke(
            initial_state,
            config={"configurable": {"conn": conn}},
        )
        resp = out_state.get("final_response")
        if resp is None:
            raise RuntimeError("Orchestrator graph kết thúc mà không tạo final_response.")
        return resp

    def _build_graph(self):
        builder = StateGraph(AgentState)

        def privacy_ingress(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
            conn: sqlite3.Connection = config["configurable"]["conn"]
            req = state["req"]
            intent_str = state["intent_id"]

            # (1) Idempotency Key check — trả draft cũ ngay, không gọi LLM
            existing = conn.execute(
                "SELECT * FROM draft_transactions WHERE intent_id = ?",
                (intent_str,),
            ).fetchone()
            if existing is not None:
                return {
                    "short_circuit": True,
                    "skip_memory_record": True,
                    "final_response": _build_response_from_existing_draft(
                        conn, existing, req.user_id
                    ),
                }

            user = conn.execute(
                "SELECT user_id FROM users WHERE user_id = ?", (req.user_id,)
            ).fetchone()
            if user is None:
                raise WalletError(
                    404, "NOT_FOUND", f"Không tìm thấy người dùng '{req.user_id}'."
                )

            prior_ctx: _PendingClarify | None = None
            if req.clarify_choice and req.clarify_choice.ref_intent_id is not None:
                prior_ctx = self.clarify_store.pop(str(req.clarify_choice.ref_intent_id))

            conv_key = (
                f"{req.user_id}:{req.conversation_id}"
                if req.conversation_id
                else f"{req.user_id}:default"
            )
            conv_meta = self.conversation_memory.get_meta(conv_key)

            if prior_ctx:
                session_id = prior_ctx.session_id
            elif req.conversation_id:
                session_id = f"{req.user_id}:conv:{req.conversation_id}"
            elif (
                not req.image_base64
                and req.clarify_choice is None
                and conv_meta is not None
                and conv_meta.awaiting_amount
                and conv_meta.pending_acct_token
                and conv_meta.pending_session_id
            ):
                session_id = conv_meta.pending_session_id
            else:
                session_id = f"{req.user_id}:{intent_str}"

            mask_res = self.privacy_guard.mask_text(session_id, req.message)
            acct_token = next(
                (tok for tok, kind in mask_res.tokens.items() if kind == "ACCT"),
                None,
            )
            if acct_token is None and _BANK_RE.search(mask_res.masked_text):
                acct_token = next(
                    (tok for tok, kind in mask_res.tokens.items() if kind == "PHONE"),
                    None,
                )
            if acct_token is None and prior_ctx is not None:
                acct_token = prior_ctx.acct_token

            has_image = bool(req.image_base64)
            image_id: str | None = None
            if has_image and req.image_base64 is not None:
                try:
                    image_id = self.ocr_service.stage_image(req.user_id, req.image_base64)
                except ValueError as exc:
                    raise WalletError(422, "VALIDATION_ERROR", str(exc)) from exc

            resolved_clarify_cid = (
                req.clarify_choice.contact_id
                if (req.clarify_choice and req.clarify_choice.contact_id)
                else (conv_meta.resolved_contact_id if conv_meta else None)
            )
            has_image = bool(req.image_base64)
            is_repeat_req = bool(
                not has_image
                and req.clarify_choice is None
                and acct_token is None
                and conv_meta is not None
                and conv_meta.last_draft_contact_id is not None
                and _REPEAT_TRANSFER_RE.search(mask_res.masked_text)
            )
            has_transfer_intent_ctx = bool(
                has_image
                or req.clarify_choice is not None
                or _TRANSFER_INTENT_RE.search(mask_res.masked_text)
                or is_repeat_req
                or (
                    conv_meta is not None
                    and (
                        conv_meta.awaiting_amount
                        or conv_meta.awaiting_contact_choice
                        or conv_meta.pending_confirm_transfer
                        or conv_meta.resolved_contact_id is not None
                        or conv_meta.pending_acct_token is not None
                    )
                )
            )
            pending_suggested_alias = (
                enforce_no_ocr_alias(
                    "CHAT_RAW_ACCT",
                    _extract_recipient_query(mask_res.masked_text),
                )
                if (acct_token is not None and not has_image)
                else (
                    conv_meta.pending_suggested_alias
                    if (conv_meta is not None and not has_image)
                    else None
                )
            )
            tool_ctx = ToolExecutionContext(
                conn=conn,
                user_id=req.user_id,
                intent_id=intent_str,
                session_id=session_id,
                masked_user_message=mask_res.masked_text,
                has_image=has_image,
                image_id=image_id,
                privacy_guard=self.privacy_guard,
                clarify_store=self.clarify_store,
                pending_alias_store=self.pending_alias_store,
                ocr_service=self.ocr_service,
                resolved_by_clarify_contact_id=resolved_clarify_cid,
                has_transfer_intent_context=has_transfer_intent_ctx,
                pending_suggested_alias=pending_suggested_alias,
                last_draft_contact_id=(conv_meta.last_draft_contact_id if conv_meta else None),
                is_repeat_transfer_request=is_repeat_req,
                gatekeeper_hook=self.gatekeeper_hook,
            )

            return {
                "conv_key": conv_key,
                "conv_meta": conv_meta,
                "session_id": session_id,
                "masked_message": mask_res.masked_text,
                "acct_token": acct_token,
                "has_image": has_image,
                "image_id": image_id,
                "prior_ctx": prior_ctx,
                "tool_ctx": tool_ctx,
            }

        def pre_guardrail(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
            conn: sqlite3.Connection = config["configurable"]["conn"]
            req = state["req"]
            intent_str = state["intent_id"]
            conv_key = state["conv_key"]
            conv_meta = state.get("conv_meta")
            session_id = state["session_id"]
            masked_text = state["masked_message"]
            acct_token = state["acct_token"]
            has_image = state["has_image"]
            image_id = state["image_id"]
            prior_ctx = state.get("prior_ctx")
            tool_ctx = state["tool_ctx"]
            clarify_hint: str | None = None
            selected_contact_id: str | None = None

            # (A) Option B: Lượt 2 xác nhận lưu alias cho STK mới
            if not has_image and req.clarify_choice is None:
                pending = self.pending_alias_store.get(req.user_id)
                if pending is not None:
                    if is_affirmative_reply(req.message):
                        self.pending_alias_store.pop(req.user_id)
                        bl = check_scam_blacklist(conn, pending.raw_account, pending.bank_code)
                        if bl.is_blacklisted:
                            reason = f"BLACKLIST_HARD_VETO: Tài khoản nằm trong danh sách đen ({bl.scam_type})."
                            return {
                                "short_circuit": True,
                                "final_response": ChatResponse(
                                    reply_text=f"Từ chối lưu danh bạ vì tài khoản thuộc danh sách đen ({bl.scam_type}).",
                                    decision="BLOCK_ANOMALY",
                                    risk_score=1.0,
                                    xai_reasons=[reason],
                                    draft=None,
                                    clarify_options=None,
                                    new_balance=None,
                                ),
                            }
                        with transaction(conn):
                            found = conn.execute(
                                """
                                SELECT contact_id FROM contacts
                                WHERE owner_id = ? AND account_number = ? AND UPPER(bank_code) = UPPER(?)
                                """,
                                (req.user_id, pending.raw_account, pending.bank_code),
                            ).fetchone()
                            if found is not None:
                                target_cid = str(found["contact_id"])
                            else:
                                from uuid import uuid4

                                target_cid = f"C_{uuid4().hex[:8]}"
                                conn.execute(
                                    """
                                    INSERT INTO contacts
                                        (contact_id, owner_id, full_name, account_number, bank_code)
                                    VALUES (?, ?, ?, ?, ?)
                                    """,
                                    (
                                        target_cid,
                                        req.user_id,
                                        pending.alias_raw,
                                        pending.raw_account,
                                        pending.bank_code,
                                    ),
                                )
                            upsert_alias(conn, target_cid, pending.alias_raw, from_ocr=False)

                        return {
                            "short_circuit": True,
                            "final_response": ChatResponse(
                                reply_text=(
                                    f"Đã lưu biệt danh '{pending.alias_raw}' cho tài khoản "
                                    f"{pending.masked_acct} ({pending.bank_code})."
                                ),
                                decision="PASS_AUTO",
                                risk_score=0.05,
                                xai_reasons=[],
                                draft=None,
                                clarify_options=None,
                                new_balance=None,
                            ),
                        }
                    if is_negative_reply(req.message):
                        self.pending_alias_store.pop(req.user_id)
                        return {
                            "short_circuit": True,
                            "final_response": ChatResponse(
                                reply_text="Đã hủy thao tác lưu biệt danh mới.",
                                decision="CLARIFY",
                                risk_score=0.0,
                                xai_reasons=[
                                    "USER_CANCELLED_ALIAS: Người dùng đã hủy thao tác lưu biệt danh."
                                ],
                                draft=None,
                                clarify_options=None,
                                new_balance=None,
                            ),
                        }
                    # Người dùng gửi lệnh khác -> bỏ pending cũ và xử lý lệnh mới bình thường
                    self.pending_alias_store.pop(req.user_id)

            # (A2) Xác nhận nhanh cho câu rút gọn ('Nam 100k') hoặc gợi ý sai dấu ('Năm 100k' -> 'thằng Nam')
            if (
                not has_image
                and req.clarify_choice is None
                and conv_meta is not None
                and conv_meta.pending_confirm_transfer
            ):
                if is_affirmative_reply(req.message):
                    if conv_meta.resolved_contact_id and conv_meta.pending_confirm_amount:
                        confirm_note = (
                            conv_meta.messages[-2]["text"]
                            if len(conv_meta.messages) >= 2
                            else masked_text
                        )
                        resp = create_draft_transfer(
                            conn,
                            intent_id=intent_str,
                            sender_id=req.user_id,
                            amount=conv_meta.pending_confirm_amount,
                            source_type="CHAT_CONTACT",
                            bank_code=conv_meta.pending_bank_code or "MB",
                            contact_id=conv_meta.resolved_contact_id,
                            note=confirm_note,
                            suggested_alias=None,
                            proxy=self.privacy_guard.proxy,
                            session_id=session_id,
                            gatekeeper_hook=self.gatekeeper_hook,
                            masked_message=confirm_note,
                            tool_name="create_draft_transfer",
                            matched_contact_count=1,
                        )
                        tool_ctx.draft_response = resp
                        tool_ctx.last_contact_id = conv_meta.resolved_contact_id
                        tool_ctx.last_matched_count = 1
                        return {"short_circuit": False, "final_response": None, "tool_ctx": tool_ctx}
                    if conv_meta.resolved_contact_id:
                        summary = _lookup_zero_pii_contact_summary(conn, req.user_id, conv_meta.resolved_contact_id)
                        if summary is not None:
                            alias_safe, c_bank, c_masked = summary
                            clarify_hint = (
                                f'[CLARIFY_SELECTED_CONTACT: contact_id="{conv_meta.resolved_contact_id}", '
                                f'alias="{alias_safe}", bank_code="{c_bank}", masked_acct="{c_masked}"]'
                            )
                        selected_contact_id = conv_meta.resolved_contact_id
                        tool_ctx.resolved_by_clarify_contact_id = conv_meta.resolved_contact_id
                elif is_negative_reply(req.message):
                    return {
                        "short_circuit": True,
                        "final_response": ChatResponse(
                            reply_text="Đã hủy yêu cầu nhé. Bạn cần mình hỗ trợ gì thêm không ạ?",
                            decision="CLARIFY",
                            risk_score=0.0,
                            xai_reasons=[],
                            draft=None,
                            clarify_options=None,
                            new_balance=None,
                        ),
                    }

            # (B) Xử lý phản hồi clarify_choice từ lượt CLARIFY trước (xác định 100% khi đủ thông tin)
            if prior_ctx is not None and req.clarify_choice is not None:
                resolved_amount = (
                    req.clarify_choice.amount
                    if req.clarify_choice.amount is not None
                    else prior_ctx.amount
                )
                resolved_cid = req.clarify_choice.contact_id or prior_ctx.resolved_contact_id
                if resolved_amount is not None and (resolved_cid or prior_ctx.acct_token):
                    suggested_alias = enforce_no_ocr_alias(
                        prior_ctx.source_type,
                        prior_ctx.recipient_query if resolved_cid else prior_ctx.suggested_alias,
                    )
                    resp = create_draft_transfer(
                        conn,
                        intent_id=intent_str,
                        sender_id=req.user_id,
                        amount=resolved_amount,
                        source_type=prior_ctx.source_type,
                        bank_code=prior_ctx.bank_code,
                        recipient_account=prior_ctx.acct_token if resolved_cid is None else None,
                        contact_id=resolved_cid,
                        note=prior_ctx.masked_message,
                        suggested_alias=suggested_alias,
                        proxy=self.privacy_guard.proxy,
                        session_id=session_id,
                        gatekeeper_hook=self.gatekeeper_hook,
                        masked_message=prior_ctx.masked_message,
                        tool_name=(
                            "parse_receipt_image"
                            if prior_ctx.source_type == "OCR_RECEIPT"
                            else "create_draft_transfer"
                        ),
                        matched_contact_count=1 if resolved_cid is not None else 0,
                    )
                    tool_ctx.draft_response = resp
                    tool_ctx.last_contact_id = resolved_cid
                    return {"short_circuit": False, "final_response": None, "tool_ctx": tool_ctx}

                if resolved_amount is not None and prior_ctx.recipient_query:
                    matches = lookup_contact(conn, req.user_id, prior_ctx.recipient_query)["matches"]
                    if len(matches) == 1:
                        resp = create_draft_transfer(
                            conn,
                            intent_id=intent_str,
                            sender_id=req.user_id,
                            amount=resolved_amount,
                            source_type=prior_ctx.source_type,
                            bank_code=prior_ctx.bank_code,
                            contact_id=matches[0]["contact_id"],
                            note=prior_ctx.masked_message,
                            suggested_alias=prior_ctx.suggested_alias,
                            proxy=self.privacy_guard.proxy,
                            session_id=session_id,
                            gatekeeper_hook=self.gatekeeper_hook,
                            masked_message=prior_ctx.masked_message,
                            tool_name=(
                                "parse_receipt_image"
                                if prior_ctx.source_type == "OCR_RECEIPT"
                                else "create_draft_transfer"
                            ),
                            matched_contact_count=1,
                        )
                        tool_ctx.draft_response = resp
                        tool_ctx.last_contact_id = matches[0]["contact_id"]
                        tool_ctx.last_matched_count = 1
                        return {"short_circuit": False, "final_response": None, "tool_ctx": tool_ctx}
                    if len(matches) >= 2:
                        self.clarify_store.put(
                            intent_str,
                            _PendingClarify(
                                user_id=req.user_id,
                                masked_message=prior_ctx.masked_message,
                                source_type=prior_ctx.source_type,
                                amount=resolved_amount,
                                recipient_query=prior_ctx.recipient_query,
                                acct_token=None,
                                bank_code=prior_ctx.bank_code,
                                suggested_alias=None,
                                session_id=session_id,
                                expires_at=0.0,
                            ),
                        )
                        options = [
                            ClarifyOptionItem(
                                label=f"{m['alias']} — {m['bank_code']} {m['masked_acct']}",
                                contact_id=m["contact_id"],
                            )
                            for m in matches
                        ]
                        return {
                            "short_circuit": True,
                            "final_response": ChatResponse(
                                reply_text="Tìm thấy nhiều người nhận trùng tên. Vui lòng chọn đúng người.",
                                decision="CLARIFY",
                                risk_score=0.0,
                                xai_reasons=["AMBIGUOUS_CONTACT: Có từ 2 danh bạ khớp từ khóa."],
                                draft=None,
                                clarify_options=ClarifyOptions(kind="CONTACT", options=options),
                                new_balance=None,
                            ),
                        }

                # Đã chọn người nhận từ CLARIFY nhưng chưa có số tiền -> chuyển sang AI hỏi số tiền tự nhiên
                if resolved_cid is not None and resolved_amount is None:
                    summary = _lookup_zero_pii_contact_summary(conn, req.user_id, resolved_cid)
                    if summary is not None:
                        alias_safe, c_bank, c_masked = summary
                        clarify_hint = (
                            f'[CLARIFY_SELECTED_CONTACT: contact_id="{resolved_cid}", '
                            f'alias="{alias_safe}", bank_code="{c_bank}", masked_acct="{c_masked}"]'
                        )
                    else:
                        clarify_hint = f'[CLARIFY_SELECTED_CONTACT: contact_id="{resolved_cid}"]'
                    selected_contact_id = resolved_cid
                    tool_ctx.resolved_by_clarify_contact_id = resolved_cid
                elif resolved_amount is not None:
                    clarify_hint = f"[CLARIFY_SELECTED_AMOUNT: amount={resolved_amount}]"

            # (C) Deterministic Currency Parser chặn số mơ hồ ("500") trong ngữ cảnh chuyển tiền trước khi gọi LLM
            # Không chặn câu trò chuyện thông thường có số 0/0đ hoặc câu thiếu số tiền -> pass sang AI trả lời tự nhiên.
            if not has_image and req.clarify_choice is None:
                cur_scan = _strip_non_money_counts(masked_text)
                cur_res = parse_currency(cur_scan)
                is_transfer_ctx = bool(_TRANSFER_INTENT_RE.search(masked_text))
                is_awaiting_amount = bool(conv_meta and conv_meta.awaiting_amount)
                if cur_res.status == "AMBIGUOUS" and (is_transfer_ctx or is_awaiting_amount):
                    extracted_recipient = _extract_recipient_query(masked_text)
                    eff_recipient = extracted_recipient or (
                        conv_meta.pending_recipient_query if (is_awaiting_amount and conv_meta) else None
                    )
                    eff_acct = acct_token or (
                        conv_meta.pending_acct_token
                        if (is_awaiting_amount and conv_meta and not extracted_recipient)
                        else None
                    )
                    eff_cid = (
                        conv_meta.resolved_contact_id
                        if (is_awaiting_amount and conv_meta and not extracted_recipient and acct_token is None)
                        else None
                    )
                    default_bank = (
                        conv_meta.pending_bank_code
                        if (is_awaiting_amount and conv_meta and conv_meta.pending_bank_code)
                        else "MB"
                    )
                    bank_code = _extract_bank_code(masked_text, default=default_bank)
                    eff_source: SourceType = "CHAT_RAW_ACCT" if eff_acct is not None else "CHAT_CONTACT"
                    suggested_alias = enforce_no_ocr_alias(
                        eff_source,
                        eff_recipient
                        if eff_acct is not None
                        else (conv_meta.pending_suggested_alias if (is_awaiting_amount and conv_meta) else None),
                    )
                    note_msg = masked_text
                    if is_awaiting_amount and not is_transfer_ctx and eff_recipient:
                        note_msg = f"Chuyển {masked_text} cho {eff_recipient}"
                    self.clarify_store.put(
                        intent_str,
                        _PendingClarify(
                            user_id=req.user_id,
                            masked_message=note_msg,
                            source_type=eff_source,
                            amount=None,
                            recipient_query=eff_recipient,
                            acct_token=eff_acct,
                            bank_code=bank_code,
                            suggested_alias=suggested_alias,
                            session_id=session_id,
                            expires_at=0.0,
                            resolved_contact_id=eff_cid,
                        ),
                    )
                    return {
                        "short_circuit": True,
                        "final_response": ChatResponse(
                            reply_text=cur_res.reason or "Vui lòng xác nhận đơn vị tiền tệ.",
                            decision="CLARIFY",
                            risk_score=0.0,
                            xai_reasons=[
                                "AMBIGUOUS_CURRENCY_UNIT: Số tiền không kèm đơn vị rõ ràng."
                            ],
                            draft=None,
                            clarify_options=ClarifyOptions(
                                kind="CURRENCY_UNIT",
                                options=[
                                    ClarifyOptionItem(label=opt.label, amount=opt.amount)
                                    for opt in cur_res.options
                                ],
                            ),
                            new_balance=None,
                        ),
                    }

            # (D) Chuẩn bị prompt ban đầu (100% Zero-PII) kèm lịch sử hội thoại nhiều lượt
            if (
                clarify_hint is None
                and tool_ctx.is_repeat_transfer_request
                and tool_ctx.last_draft_contact_id
            ):
                summary = _lookup_zero_pii_contact_summary(
                    conn, req.user_id, tool_ctx.last_draft_contact_id
                )
                if summary is not None:
                    alias_safe, c_bank, c_masked = summary
                    clarify_hint = (
                        f'[LAST_TRANSFER_CONTACT: contact_id="{tool_ctx.last_draft_contact_id}", '
                        f'alias="{alias_safe}", bank_code="{c_bank}", masked_acct="{c_masked}"]'
                    )
            prior_history = self.conversation_memory.get_history(conv_key)
            hint_block = f"{clarify_hint}\n" if clarify_hint else ""
            if has_image and image_id:
                user_prompt = (
                    f"{masked_text}\n"
                    f"{hint_block}"
                    f'[IMAGE_ATTACHED: image_id="{image_id}", source_type="OCR_RECEIPT"]\n'
                    '[CONTEXT: intent_id="CURRENT_TURN"]'
                )
            else:
                user_prompt = f'{masked_text}\n{hint_block}[CONTEXT: intent_id="CURRENT_TURN"]'

            return {
                "history": [*prior_history, {"role": "user", "text": user_prompt}],
                "short_circuit": False,
                "clarify_hint": clarify_hint,
                "selected_contact_id": selected_contact_id,
                "had_prior_history": bool(prior_history),
                "tool_ctx": tool_ctx,
            }

        def llm_planner(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
            conn: sqlite3.Connection = config["configurable"]["conn"]
            tool_ctx = state["tool_ctx"]
            # Nếu pre_guardrail đã tạo draft_response từ clarify_choice, bỏ qua LLM
            if tool_ctx.draft_response is not None:
                return {"pending_tool_calls": [], "llm_final_text": ""}

            # T13 (Chế độ proactive): Kiểm tra Zero-PII Demo Plan Cache trước khi gọi Gemini
            if (
                self.config.demo_cache_mode == "proactive"
                and self._is_cache_eligible_turn(state)
            ):
                cached_plan = self.demo_cache.lookup(
                    masked_message=state.get("masked_message") or "",
                    has_image=bool(state.get("has_image")),
                    acct_token=state.get("acct_token"),
                )
                if cached_plan is not None:
                    cached_out = self._execute_cached_plan(cached_plan, state)
                    if cached_out is not None:
                        return cached_out

            history = list(state.get("history") or [])
            extra_forbidden = _collect_user_forbidden_pii(conn, tool_ctx.user_id)

            assert self.planner_client is not None
            try:
                turn = self.planner_client.plan_step(
                    session_id=state["session_id"],
                    history=history,
                    tool_declarations=self.tool_declarations,
                    extra_forbidden_pii=extra_forbidden,
                )
            except PiiLeakBlockedError as exc:
                tool_ctx.xai_reasons.append(f"PRIVACY_PROXY_BLOCK: {exc}")
                return {
                    "pending_tool_calls": [],
                    "final_response": ChatResponse(
                        reply_text="Hệ thống bảo vệ dữ liệu đã chặn yêu cầu vì phát hiện PII chưa ẩn danh.",
                        decision="BLOCK_ANOMALY",
                        risk_score=1.0,
                        xai_reasons=list(tool_ctx.xai_reasons),
                        draft=None,
                        clarify_options=None,
                        new_balance=None,
                    ),
                }
            except PlannerUnavailableError as exc:
                logger.warning("PlannerUnavailableError: %s", exc)
                # T13 Fallback 1: Nếu chế độ fallback cache đang bật, thử DemoPlanCache trước
                if (
                    self.config.demo_cache_mode == "fallback"
                    and self._is_cache_eligible_turn(state)
                ):
                    cached_plan = self.demo_cache.lookup(
                        masked_message=state.get("masked_message") or "",
                        has_image=bool(state.get("has_image")),
                        acct_token=state.get("acct_token"),
                    )
                    if cached_plan is not None:
                        cached_out = self._execute_cached_plan(cached_plan, state)
                        if cached_out is not None:
                            return cached_out

                # T13 Fallback 2: Degrade xuống Local Deterministic Wallet Parser (vẫn qua Guardrails + ONNX)
                if self.config.deterministic_fallback_on_error:
                    logger.warning(
                        "Gemini unavailable across all keys/models; falling back to local deterministic parser."
                    )
                    return self._run_deterministic_fallback(conn, state)

                tool_ctx.xai_reasons.append(
                    "LLM_PLANNER_UNAVAILABLE: Tạm hoãn để đảm bảo an toàn giao dịch."
                )
                return {
                    "pending_tool_calls": [],
                    "skip_memory_record": True,
                    "final_response": ChatResponse(
                        reply_text="Trợ lý AI tạm thời quá tải hoặc mất kết nối. Vui lòng thử lại sau giây lát.",
                        decision="CLARIFY",
                        risk_score=0.0,
                        xai_reasons=list(tool_ctx.xai_reasons),
                        draft=None,
                        clarify_options=None,
                        new_balance=None,
                    ),
                }

            if turn.tool_calls:
                history.append(
                    {
                        "role": "model",
                        "raw_content": turn.raw_model_content,
                        "text": turn.text,
                        "tool_calls": [
                            {"name": tc.name, "args": tc.args} for tc in turn.tool_calls
                        ],
                    }
                )
                return {
                    "history": history,
                    "pending_tool_calls": turn.tool_calls,
                    "step_count": int(state.get("step_count", 0)) + 1,
                }

            return {
                "history": history,
                "pending_tool_calls": [],
                "llm_final_text": turn.text,
            }

        def tool_executor(state: AgentState) -> dict[str, Any]:
            tool_ctx = state["tool_ctx"]
            history = list(state.get("history") or [])
            calls = list(state.get("pending_tool_calls") or [])
            responses: list[dict[str, Any]] = []

            for tc in calls:
                res = self.tool_registry.execute(tool_ctx, tc.name, tc.args)
                responses.append({"name": tc.name, "response": res})
                if (
                    tool_ctx.terminal_wallet_error is not None
                    or tool_ctx.draft_response is not None
                    or tool_ctx.clarify_response is not None
                ):
                    break

            history.append({"role": "tool_responses", "responses": responses})
            return {
                "history": history,
                "pending_tool_calls": [],
                "tool_ctx": tool_ctx,
            }

        def post_checkpoint(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
            if state.get("final_response") is not None:
                return {}

            conn: sqlite3.Connection = config["configurable"]["conn"]
            tool_ctx = state["tool_ctx"]

            if tool_ctx.terminal_wallet_error is not None:
                raise tool_ctx.terminal_wallet_error

            if tool_ctx.clarify_response is not None:
                return {"final_response": tool_ctx.clarify_response}

            if tool_ctx.draft_response is not None:
                hard_resp = tool_ctx.draft_response
                if tool_ctx.xai_reasons:
                    merged_xai = list(dict.fromkeys([*hard_resp.xai_reasons, *tool_ctx.xai_reasons]))
                    hard_resp = hard_resp.model_copy(update={"xai_reasons": merged_xai})
                    if hard_resp.draft is not None:
                        with transaction(conn):
                            conn.execute(
                                "UPDATE draft_transactions SET xai_reasons = ? WHERE tx_id = ?",
                                (json.dumps(merged_xai, ensure_ascii=False), hard_resp.draft.tx_id),
                            )
                return {"final_response": hard_resp}

            # Trường hợp LLM gọi xong upsert_contact_alias (lưu trực tiếp) hoặc chỉ trả lời text
            raw_llm_text = (state.get("llm_final_text") or "").strip()
            display_llm_text = self._format_reply_tokens_for_display(
                tool_ctx.session_id, raw_llm_text
            )
            if tool_ctx.alias_saved_direct:
                reply = display_llm_text or f"Đã lưu biệt danh '{tool_ctx.alias_saved_direct}' vào danh bạ."
                return {
                    "memory_model_text": raw_llm_text or reply,
                    "final_response": ChatResponse(
                        reply_text=reply,
                        decision="PASS_AUTO",
                        risk_score=0.05,
                        xai_reasons=list(tool_ctx.xai_reasons),
                        draft=None,
                        clarify_options=None,
                        new_balance=None,
                    ),
                }

            if tool_ctx.no_ocr_alias_blocked:
                reply = (
                    display_llm_text
                    or "Hệ thống đã chặn thao tác lưu biệt danh từ ảnh hóa đơn OCR để chống Memory Poisoning."
                )
                return {
                    "memory_model_text": raw_llm_text or reply,
                    "final_response": ChatResponse(
                        reply_text=reply,
                        decision="BLOCK_ANOMALY",
                        risk_score=0.95,
                        xai_reasons=list(tool_ctx.xai_reasons),
                        draft=None,
                        clarify_options=None,
                        new_balance=None,
                    ),
                }

            # Nếu LLM tự hỏi lại khi lookup_contact trả >= 2 người trùng tên (hoặc >= 2 gợi ý sai dấu) -> gắn ClarifyOptions chuẩn OpenAPI
            ambiguous_candidates = (
                tool_ctx.last_lookup_matches
                if len(tool_ctx.last_lookup_matches) >= 2
                else (
                    tool_ctx.last_fuzzy_matches
                    if len(tool_ctx.last_lookup_matches) == 0 and len(tool_ctx.last_fuzzy_matches) >= 2
                    else []
                )
            )
            if ambiguous_candidates:
                cur_res = parse_currency(_strip_non_money_counts(tool_ctx.masked_user_message))
                parsed_amt = cur_res.amount if cur_res.status == "OK" else None
                is_ocr = tool_ctx.has_image or tool_ctx.ocr_used
                self.clarify_store.put(
                    tool_ctx.intent_id,
                    _PendingClarify(
                        user_id=tool_ctx.user_id,
                        masked_message=tool_ctx.masked_user_message,
                        source_type="OCR_RECEIPT" if is_ocr else "CHAT_CONTACT",
                        amount=parsed_amt,
                        recipient_query=tool_ctx.last_lookup_query,
                        acct_token=None,
                        bank_code=_extract_bank_code(tool_ctx.masked_user_message, default="MB"),
                        suggested_alias=None,
                        session_id=tool_ctx.session_id,
                        expires_at=0.0,
                    ),
                )
                options = [
                    ClarifyOptionItem(
                        label=f"{m['alias']} — {m['bank_code']} {m['masked_acct']}",
                        contact_id=m["contact_id"],
                    )
                    for m in ambiguous_candidates
                ]
                merged_xai = list(
                    dict.fromkeys(
                        [
                            *tool_ctx.xai_reasons,
                            "AMBIGUOUS_CONTACT: Có từ 2 danh bạ khớp từ khóa.",
                        ]
                    )
                )
                reply = (
                    display_llm_text
                    or "Tìm thấy nhiều người nhận trùng tên. Vui lòng chọn đúng người."
                )
                return {
                    "memory_model_text": raw_llm_text or reply,
                    "final_response": ChatResponse(
                        reply_text=reply,
                        decision="CLARIFY",
                        risk_score=0.0,
                        xai_reasons=merged_xai,
                        draft=None,
                        clarify_options=ClarifyOptions(kind="CONTACT", options=options),
                        new_balance=None,
                    ),
                }

            # Truy vấn thông tin thuần túy (lịch sử giao dịch) -> PASS_AUTO thay vì CLARIFY
            if "get_recent_transactions" in tool_ctx.tool_trace and display_llm_text:
                return {
                    "memory_model_text": raw_llm_text or display_llm_text,
                    "final_response": ChatResponse(
                        reply_text=display_llm_text,
                        decision="PASS_AUTO",
                        risk_score=0.0,
                        xai_reasons=list(tool_ctx.xai_reasons),
                        draft=None,
                        clarify_options=None,
                        new_balance=None,
                    ),
                }

            reply = (
                display_llm_text
                or "Mình có thể hỗ trợ bạn chuyển tiền, chia hóa đơn ảnh hoặc kiểm tra lịch sử giao dịch. Bạn muốn thực hiện giao dịch nào ạ?"
            )
            return {
                "memory_model_text": raw_llm_text or reply,
                "final_response": ChatResponse(
                    reply_text=reply,
                    decision="CLARIFY",
                    risk_score=0.0,
                    xai_reasons=list(tool_ctx.xai_reasons),
                    draft=None,
                    clarify_options=None,
                    new_balance=None,
                ),
            }

        def finalize(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
            conn: sqlite3.Connection = config["configurable"]["conn"]
            final_response = state.get("final_response")
            conv_key = state.get("conv_key")
            session_id = state.get("session_id")
            awaiting_amount = False
            if (
                final_response is not None
                and not state.get("skip_memory_record")
                and conv_key
                and session_id
            ):
                has_image = bool(state.get("has_image"))
                masked_message = state.get("masked_message") or ""
                clarify_hint = state.get("clarify_hint")
                hint_part = f"\n{clarify_hint}" if clarify_hint else ""
                user_mem_text = (
                    f"[Đã gửi ảnh hóa đơn] {masked_message}{hint_part}"
                    if has_image
                    else f"{masked_message}{hint_part}"
                )
                raw_model_text = state.get("memory_model_text") or final_response.reply_text or ""
                model_mem_text = self.privacy_guard.mask_text(session_id, raw_model_text).masked_text

                if final_response.draft is not None:
                    tool_ctx = state.get("tool_ctx")
                    draft_cid = (
                        tool_ctx.last_contact_id
                        if (tool_ctx is not None and final_response.decision != "BLOCK_ANOMALY")
                        else None
                    )
                    self.conversation_memory.append_turn(
                        conv_key,
                        user_text=user_mem_text,
                        model_text=model_mem_text,
                        clear_pending=True,
                        last_draft_contact_id=draft_cid,
                        update_last_draft_contact=True,
                    )
                else:
                    tool_ctx = state.get("tool_ctx")
                    acct_token = state.get("acct_token")
                    selected_cid = state.get("selected_contact_id")
                    cur_status = parse_currency(_strip_non_money_counts(masked_message)).status

                    pending_recipient_query: str | None = None
                    pending_acct_token: str | None = None
                    pending_bank_code: str | None = None
                    pending_suggested_alias: str | None = None
                    resolved_contact_id: str | None = None
                    pending_session_id: str | None = None
                    pending_confirm_transfer = False
                    pending_confirm_amount: int | None = None
                    awaiting_contact_choice = bool(
                        final_response.decision == "CLARIFY"
                        and final_response.clarify_options is not None
                        and final_response.clarify_options.kind == "CONTACT"
                    )

                    if (
                        final_response.decision == "CLARIFY"
                        and final_response.clarify_options is None
                        and not has_image
                    ):
                        if tool_ctx is not None and tool_ctx.pending_confirm_transfer and tool_ctx.last_contact_id:
                            pending_confirm_transfer = True
                            pending_confirm_amount = tool_ctx.pending_confirm_amount
                            resolved_contact_id = tool_ctx.last_contact_id
                            pending_bank_code = _extract_bank_code(masked_message, default="MB")
                        elif tool_ctx is not None and len(tool_ctx.last_lookup_matches) == 0 and len(tool_ctx.last_fuzzy_matches) == 1:
                            fm = tool_ctx.last_fuzzy_matches[0]
                            cur_res_fm = parse_currency(_strip_non_money_counts(masked_message))
                            pending_confirm_transfer = True
                            pending_confirm_amount = (
                                cur_res_fm.amount if cur_res_fm.status == "OK" else None
                            )
                            resolved_contact_id = fm["contact_id"]
                            pending_bank_code = fm["bank_code"]
                        elif selected_cid is not None:
                            awaiting_amount = True
                            resolved_contact_id = selected_cid
                            pending_bank_code = _extract_bank_code(masked_message, default="MB")
                        elif cur_status == "NOT_FOUND":
                            if tool_ctx is not None and len(tool_ctx.last_lookup_matches) == 1:
                                m = tool_ctx.last_lookup_matches[0]
                                awaiting_amount = True
                                resolved_contact_id = m["contact_id"]
                                pending_recipient_query = (
                                    tool_ctx.last_lookup_query or _extract_recipient_query(masked_message)
                                )
                                pending_bank_code = m["bank_code"]
                            elif acct_token is not None and (
                                _TRANSFER_INTENT_RE.search(masked_message)
                                or _extract_recipient_query(masked_message) is not None
                            ):
                                awaiting_amount = True
                                pending_acct_token = acct_token
                                pending_bank_code = _extract_bank_code(masked_message, default="MB")
                                pending_recipient_query = _extract_recipient_query(masked_message)
                                pending_suggested_alias = enforce_no_ocr_alias(
                                    "CHAT_RAW_ACCT", pending_recipient_query
                                )
                                pending_session_id = session_id

                    self.conversation_memory.append_turn(
                        conv_key,
                        user_text=user_mem_text,
                        model_text=model_mem_text,
                        awaiting_amount=awaiting_amount,
                        awaiting_contact_choice=awaiting_contact_choice,
                        pending_recipient_query=pending_recipient_query,
                        pending_acct_token=pending_acct_token,
                        pending_bank_code=pending_bank_code,
                        pending_suggested_alias=pending_suggested_alias,
                        resolved_contact_id=resolved_contact_id,
                        pending_session_id=pending_session_id,
                        pending_confirm_transfer=pending_confirm_transfer,
                        pending_confirm_amount=pending_confirm_amount,
                    )

                self._maybe_store_dynamic_plan(
                    conn, state, final_response, awaiting_amount=awaiting_amount
                )

            return {"final_response": final_response}

        def route_after_ingress(state: AgentState) -> Literal["finalize", "pre_guardrail"]:
            return "finalize" if state.get("short_circuit") else "pre_guardrail"

        def route_after_pre(state: AgentState) -> Literal["finalize", "llm_planner"]:
            return "finalize" if state.get("short_circuit") else "llm_planner"

        def route_after_llm(state: AgentState) -> Literal["tool_executor", "post_checkpoint"]:
            if state.get("final_response") is not None:
                return "post_checkpoint"
            calls = state.get("pending_tool_calls") or []
            step_cnt = int(state.get("step_count", 0))
            if calls and step_cnt <= self.config.max_tool_steps:
                return "tool_executor"
            return "post_checkpoint"

        def route_after_tools(state: AgentState) -> Literal["post_checkpoint", "llm_planner"]:
            tool_ctx = state["tool_ctx"]
            if (
                tool_ctx.terminal_wallet_error is not None
                or tool_ctx.draft_response is not None
                or tool_ctx.clarify_response is not None
            ):
                return "post_checkpoint"
            if int(state.get("step_count", 0)) >= self.config.max_tool_steps:
                return "post_checkpoint"
            return "llm_planner"

        builder.add_node("privacy_ingress", privacy_ingress)
        builder.add_node("pre_guardrail", pre_guardrail)
        builder.add_node("llm_planner", llm_planner)
        builder.add_node("tool_executor", tool_executor)
        builder.add_node("post_checkpoint", post_checkpoint)
        builder.add_node("finalize", finalize)

        builder.add_edge(START, "privacy_ingress")
        builder.add_conditional_edges("privacy_ingress", route_after_ingress)
        builder.add_conditional_edges("pre_guardrail", route_after_pre)
        builder.add_conditional_edges("llm_planner", route_after_llm)
        builder.add_conditional_edges("tool_executor", route_after_tools)
        builder.add_edge("post_checkpoint", "finalize")
        builder.add_edge("finalize", END)

        return builder.compile()
