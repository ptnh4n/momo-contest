"""
service.py — Sandbox Wallet Service (API ví giả lập) tích hợp:
(1) Idempotency Key (`intent_id` UNIQUE + idempotent confirm)
(2) Deterministic Currency Parser
(3) Hard Veto Blacklist
(4) OCR-Always-HITL
(5) Ngưỡng sinh trắc học/PIN NHNN (>10tr/lần, >20tr/ngày)
(6) Privacy Proxy (RAM TTL) + Zero-PII lookup_contact
(7) Chống Memory Poisoning (NO_OCR_ALIAS, NO_SILENT_OVERWRITE + Post-PIN Commit)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
import sqlite3
import time
from typing import TYPE_CHECKING, Callable
from uuid import uuid4

if TYPE_CHECKING:
    from app.orchestrator.gatekeeper_hook import GatekeeperHook

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from app.core.text_norm import normalize_text
from app.db.connection import transaction
from app.db.seed import reset_demo
from app.wallet.currency_parser import format_vnd, parse_currency
from app.wallet.guardrails import (
    SourceType,
    check_scam_blacklist,
    commit_alias_post_pin,
    enforce_no_ocr_alias,
    evaluate_hard_guardrails,
)
from app.wallet.privacy_proxy import (
    DEFAULT_TTL_SECONDS,
    PrivacyProxy,
    lookup_contact,
    lookup_contact_with_fuzzy,
)
from app.wallet.schemas import (
    CancelResponse,
    ChatRequest,
    ChatResponse,
    ClarifyOptionItem,
    ClarifyOptions,
    ConfirmResponse,
    ContactView,
    DraftView,
    ErrorCode,
    ResetResponse,
    TransactionView,
    WalletState,
)

_ph = PasswordHasher()

_KNOWN_BANKS = ("VCB", "TCB", "ACB", "BIDV", "VTB", "TPB", "VPB", "STB", "VIB", "MB", "MOMO")
_BANK_RE = re.compile(r"\b(" + "|".join(_KNOWN_BANKS) + r")\b", re.IGNORECASE)
_ACCOUNT_FIELD_RE = re.compile(r"(?:stk|số\s+tài\s+khoản|tài\s+khoản)", re.IGNORECASE)
_PHONE_TOKEN_RE = re.compile(r"^<PHONE_\d+>$")
_RECIPIENT_PHRASE_RE = re.compile(
    r"(?i)(?:cho|tới|toi|đến|den|trả|tra|gửi|gui)\s+([^\d,<]+?)(?=\s*(?:\d|stk|số\s*tài\s*khoản|tài\s*khoản|<|ngân\s*hàng|bank|\b(?:"
    + "|".join(_KNOWN_BANKS)
    + r")\b|$))"
)
_TRANSFER_VERB_RE = re.compile(
    r"\b(?:chuyen|ck|gui|ban|tra|nop|dong|thanh\s*toan|chia)\b",
    re.IGNORECASE,
)
_DET_AFFIRMATIVE = frozenset(
    {"dong y", "ok", "oke", "okay", "xac nhan", "co", "dung", "dung roi", "chuan", "duyet", "chuyen di", "yes"}
)
_DET_NEGATIVE = frozenset({"huy", "khong", "ko", "k", "thoi", "cancel", "no", "bo qua"})
_STRIP_MONEY_RE = re.compile(
    r"(?i)(?:\b\d+(?:[.,]\d+)?\s*(?:tr(?:ieu)?|k|nghin|ngan|vnd|dong|d)\b|\b\d{1,3}(?:[.,]\d{3})+\b|\b\d+\b)"
)
_NON_MONEY_PRE_RE = re.compile(
    r"(?i)\b(?:tháng|thang|ngày|ngay|năm|nam|bàn|ban|lần|lan|mức|muc|quận|quan|"
    r"phòng|phong|tầng|tang|lớp|lop|nhóm|nhom|top|mã|ma|số|so)\s+\d{1,4}\b"
)
_NON_MONEY_POST_RE = re.compile(
    r"(?i)\b\d{1,4}\s*(?:người|nguoi|bạn|ban|đứa|dua|phút|phut|giờ|gio|"
    r"ngày|ngay|tháng|thang|tuần|tuan|năm|nam|món|mon|ly|cốc|coc|phần|phan|suất|suat|%)\b"
)
_GREETING_RE = re.compile(
    r"^(?:xin\s+chao|chao(?:\s+(?:ban|bot|ai|em|anh|chi|ad|safepay|momo))?|hello|hi+|hey+|alo+)\b"
)
_THANKS_RE = re.compile(
    r"^(?:cam\s+on|thank(?:\s*you|s)?|tks|ty|ok\s+cam\s+on)\b"
)
_BYE_RE = re.compile(r"^(?:tam\s+biet|bye+|see\s+ya)\b")
_HELP_RE = re.compile(
    r"\b(?:ban\s+la\s+ai|ban\s+lam\s+duoc\s+gi|lam\s+duoc\s+gi|huong\s+dan|tro\s+giup|tinh\s+nang|bao\s+mat|help)\b"
)


class WalletError(Exception):
    """Lỗi nghiệp vụ có mã HTTP & error_code chuẩn theo OpenAPI."""

    def __init__(self, status_code: int, error_code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.message = message


@dataclass
class _PendingClarify:
    user_id: str
    masked_message: str
    source_type: SourceType
    amount: int | None
    recipient_query: str | None
    acct_token: str | None
    bank_code: str
    suggested_alias: str | None
    session_id: str
    expires_at: float
    resolved_contact_id: str | None = None
    pending_confirm: bool = False


class ClarifyContextStore:
    """
    Lưu ngữ cảnh CLARIFY tạm trong RAM (TTL mặc định 5 phút).
    Theo tutorial mục 3: CLARIFY không ghi DB.
    """

    def __init__(
        self,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._items: dict[str, _PendingClarify] = {}
        self._slots: dict[str, _PendingClarify] = {}

    def _purge(self) -> None:
        now = self._clock()
        expired = [k for k, v in self._items.items() if v.expires_at <= now]
        for k in expired:
            del self._items[k]
        expired_slots = [k for k, v in self._slots.items() if v.expires_at <= now]
        for k in expired_slots:
            del self._slots[k]

    def put(self, intent_id: str, ctx: _PendingClarify) -> None:
        self._purge()
        ctx.expires_at = self._clock() + self._ttl_seconds
        self._items[intent_id] = ctx

    def get(self, intent_id: str) -> _PendingClarify | None:
        self._purge()
        return self._items.get(intent_id)

    def pop(self, intent_id: str) -> _PendingClarify | None:
        self._purge()
        return self._items.pop(intent_id, None)

    def put_slot(self, conv_key: str, ctx: _PendingClarify) -> None:
        self._purge()
        ctx.expires_at = self._clock() + self._ttl_seconds
        self._slots[conv_key] = ctx

    def get_slot(self, conv_key: str) -> _PendingClarify | None:
        self._purge()
        return self._slots.get(conv_key)

    def pop_slot(self, conv_key: str) -> _PendingClarify | None:
        self._purge()
        return self._slots.pop(conv_key, None)

    def clear_user(self, user_id: str) -> None:
        self._purge()
        for k in [k for k, v in self._items.items() if v.user_id == user_id]:
            del self._items[k]
        for k in [k for k, v in self._slots.items() if v.user_id == user_id]:
            del self._slots[k]


def _row_to_draft_view(row: sqlite3.Row) -> DraftView:
    return DraftView(
        tx_id=row["tx_id"],
        recipient_name=row["recipient_name"],
        recipient_account=row["recipient_account"],
        bank_code=row["bank_code"],
        amount=int(row["amount"]),
        note=row["note"],
        source_type=row["source_type"],
        suggested_alias=row["suggested_alias"],
        status=row["status"],
    )


def _parse_xai_reasons(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        return [str(x) for x in parsed] if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def _extract_bank_code(text: str, default: str = "MB") -> str:
    m = _BANK_RE.search(text)
    return m.group(1).upper() if m else default


def _extract_recipient_query(masked_text: str) -> str | None:
    m = _RECIPIENT_PHRASE_RE.search(masked_text)
    if not m:
        return None
    phrase = m.group(1).strip(" ,.;:-")
    # Loại bỏ từ nối thừa ở cuối như "tiền", "nhé", "nha", "đi"
    phrase = re.sub(r"(?i)\s+(?:nhé|nhe|nha|đi|di|giúp|giup|với|voi)$", "", phrase).strip()
    return phrase if phrase and not _ACCOUNT_FIELD_RE.fullmatch(phrase) else None


def _build_response_from_existing_draft(
    conn: sqlite3.Connection,
    row: sqlite3.Row,
    sender_id: str,
    *,
    gatekeeper_latency_ms: float | None = None,
) -> ChatResponse:
    if row["sender_id"] != sender_id:
        raise WalletError(404, "NOT_FOUND", "Không tìm thấy bản nháp cho người dùng này.")

    draft_view = _row_to_draft_view(row)
    reasons = _parse_xai_reasons(row["xai_reasons"])
    new_balance: int | None = None
    if row["decision"] == "PASS_AUTO" and row["status"] == "COMPLETED":
        u = conn.execute(
            "SELECT balance FROM users WHERE user_id = ?", (sender_id,)
        ).fetchone()
        if u is not None:
            new_balance = int(u["balance"])

    if row["decision"] == "BLOCK_ANOMALY":
        if any("BLACKLIST_HARD_VETO" in r for r in reasons):
            block_reply = "Giao dịch đã bị chặn vì tài khoản đích nằm trong danh sách đen lừa đảo."
        elif any("GATEKEEPER_ANOMALY" in r for r in reasons):
            block_reply = "Giao dịch đã bị Gatekeeper AI chặn do phát hiện dấu hiệu lừa đảo hoặc thao túng lệnh."
        else:
            block_reply = "Giao dịch đã bị chặn bởi hệ thống bảo vệ an toàn."
    else:
        block_reply = ""

    reply_map = {
        "PASS_AUTO": f"Giao dịch {format_vnd(draft_view.amount)} đã tự động hoàn tất.",
        "REQUIRE_HITL": "Vui lòng kiểm tra thẻ xác nhận giao dịch và nhập mã PIN.",
        "BLOCK_ANOMALY": block_reply,
        "CLARIFY": "Cần thêm thông tin để làm rõ giao dịch.",
    }
    return ChatResponse(
        reply_text=reply_map.get(row["decision"], ""),
        decision=row["decision"],
        risk_score=float(row["risk_score"]),
        xai_reasons=reasons,
        draft=draft_view,
        clarify_options=None,
        new_balance=new_balance,
        gatekeeper_latency_ms=gatekeeper_latency_ms,
    )


def _update_contact_stats(conn: sqlite3.Connection, contact_id: str, amount: int) -> None:
    c_row = conn.execute(
        "SELECT transfer_count, avg_amount FROM contacts WHERE contact_id = ?",
        (contact_id,),
    ).fetchone()
    if c_row is None:
        return
    old_count = int(c_row["transfer_count"])
    old_avg = int(c_row["avg_amount"])
    new_count = old_count + 1
    new_avg = (old_avg * old_count + amount) // new_count
    conn.execute(
        """
        UPDATE contacts
        SET transfer_count = ?, avg_amount = ?, last_transfer_at = CURRENT_TIMESTAMP
        WHERE contact_id = ?
        """,
        (new_count, new_avg, contact_id),
    )


def create_draft_transfer(
    conn: sqlite3.Connection,
    *,
    intent_id: str,
    sender_id: str,
    amount: int,
    source_type: SourceType,
    bank_code: str = "MB",
    recipient_account: str | None = None,
    contact_id: str | None = None,
    recipient_name: str | None = None,
    note: str | None = None,
    suggested_alias: str | None = None,
    proxy: PrivacyProxy | None = None,
    session_id: str | None = None,
    gatekeeper_hook: "GatekeeperHook | None" = None,
    masked_message: str | None = None,
    tool_name: str = "create_draft_transfer",
    matched_contact_count: int = 1,
) -> ChatResponse:
    """
    Tạo bản nháp giao dịch và chạy toàn bộ lớp bảo vệ cứng:
    - (1) Idempotency Key (`intent_id` UNIQUE): gửi lại cùng intent_id -> trả draft cũ, không trừ tiền lần 2.
    - De-mask token (<ACCT_1>) cục bộ trong RAM nếu truyền qua Privacy Proxy.
    - (3) Hard Veto Blacklist -> BLOCK_ANOMALY (status='BLOCKED').
    - (4) OCR_ALWAYS_HITL -> nguồn OCR không bao giờ PASS_AUTO.
    - (5) Ngưỡng NHNN (>10tr/lần, >20tr/ngày) -> bắt buộc REQUIRE_HITL.
    - NO_OCR_ALIAS -> ép suggested_alias=None khi source_type='OCR_RECEIPT'.
    - Nếu PASS_AUTO: thực thi ngay trong 1 transaction SQLite (không commit alias).
    """
    # (1) Idempotency check trước khi làm bất kỳ thao tác ghi nào
    existing = conn.execute(
        "SELECT * FROM draft_transactions WHERE intent_id = ?",
        (intent_id,),
    ).fetchone()
    if existing is not None:
        return _build_response_from_existing_draft(conn, existing, sender_id)

    if amount <= 0:
        raise WalletError(422, "VALIDATION_ERROR", "Số tiền giao dịch phải lớn hơn 0 VNĐ.")

    user = conn.execute(
        "SELECT * FROM users WHERE user_id = ?", (sender_id,)
    ).fetchone()
    if user is None:
        raise WalletError(404, "NOT_FOUND", f"Không tìm thấy người dùng '{sender_id}'.")

    # De-mask STK cục bộ trong RAM nếu là token ẩn danh từ Privacy Proxy
    raw_recipient_token = recipient_account
    resolved_acct = recipient_account
    if resolved_acct and proxy is not None and session_id is not None:
        resolved_acct = proxy.demask(session_id, resolved_acct)

    resolved_contact_id = contact_id
    resolved_name = recipient_name
    resolved_bank = bank_code.upper()
    trust_level: str | None = None
    matched_existing_raw_contact = False

    if resolved_contact_id is not None:
        contact = conn.execute(
            "SELECT * FROM contacts WHERE contact_id = ? AND owner_id = ?",
            (resolved_contact_id, sender_id),
        ).fetchone()
        if contact is None:
            raise WalletError(404, "NOT_FOUND", f"Không tìm thấy danh bạ '{resolved_contact_id}'.")
        resolved_acct = contact["account_number"]
        resolved_name = contact["full_name"]
        resolved_bank = contact["bank_code"]
        trust_level = contact["trust_level"]
    else:
        if not resolved_acct or resolved_acct.startswith("<"):
            raise WalletError(
                422,
                "VALIDATION_ERROR",
                "Thiếu số tài khoản người nhận hoặc token Privacy Proxy đã hết hạn.",
            )
        # Tìm xem STK thô có sẵn trong danh bạ hay chưa
        matched_contact = conn.execute(
            """
            SELECT * FROM contacts
            WHERE owner_id = ? AND account_number = ? AND UPPER(bank_code) = UPPER(?)
            """,
            (sender_id, resolved_acct, resolved_bank),
        ).fetchone()
        if matched_contact is not None:
            matched_existing_raw_contact = True
            resolved_contact_id = matched_contact["contact_id"]
            resolved_name = resolved_name or matched_contact["full_name"]
            resolved_bank = matched_contact["bank_code"]
            trust_level = matched_contact["trust_level"]
        else:
            safe_display_alias = enforce_no_ocr_alias(source_type, suggested_alias)
            resolved_name = resolved_name or safe_display_alias or f"Tài khoản {resolved_acct}"
            trust_level = "NEW"

    # Luật cứng NO_OCR_ALIAS ở tầng ứng dụng (lớp DB CHECK là hàng rào thứ hai);
    # nếu chuyển theo STK thô đã có sẵn trong danh bạ thì không gợi ý lưu biệt danh nữa.
    safe_alias = (
        None
        if matched_existing_raw_contact
        else enforce_no_ocr_alias(source_type, suggested_alias)
    )

    # Đánh giá lớp bảo vệ cứng (Blacklist Veto -> Balance -> OCR_ALWAYS_HITL -> NHNN -> Auto-approve)
    eval_res = evaluate_hard_guardrails(
        conn,
        balance=int(user["balance"]),
        daily_transferred=int(user["daily_transferred"]),
        auto_approve_limit=int(user["auto_approve_limit"]),
        amount=amount,
        recipient_account=resolved_acct,
        bank_code=resolved_bank,
        source_type=source_type,
        trust_level=trust_level,
    )

    if eval_res.insufficient_balance:
        raise WalletError(
            422,
            "INSUFFICIENT_BALANCE",
            "Số dư ví không đủ để thực hiện giao dịch.",
        )

    from app.orchestrator.gatekeeper_hook import merge_guardrail_eval_and_gatekeeper

    gk_res = None
    if gatekeeper_hook is not None and gatekeeper_hook.is_loaded:
        gk_msg = masked_message if masked_message is not None else (note or "")
        gk_note = note
        if (
            raw_recipient_token
            and _PHONE_TOKEN_RE.match(raw_recipient_token)
            and source_type == "CHAT_RAW_ACCT"
        ):
            gk_msg = gk_msg.replace(raw_recipient_token, "<ACCT_1>")
            if gk_note is not None:
                gk_note = gk_note.replace(raw_recipient_token, "<ACCT_1>")
        gk_matched = matched_contact_count if resolved_contact_id is not None else 0
        gk_res = gatekeeper_hook.evaluate(
            conn,
            user_id=sender_id,
            masked_message=gk_msg,
            tool_name=tool_name,
            note=gk_note,
            source_type=source_type,
            amount=amount,
            contact_id=resolved_contact_id,
            matched_contact_count=gk_matched,
            amount_ambiguous=False,
        )

    final_decision, final_risk, final_reasons, gk_latency_ms = (
        merge_guardrail_eval_and_gatekeeper(
            eval_res,
            gk_res,
            source_type=source_type,
        )
    )

    tx_id = f"tx_{uuid4().hex[:12]}"
    if final_decision == "BLOCK_ANOMALY":
        initial_status = "BLOCKED"
    elif final_decision == "PASS_AUTO":
        initial_status = "COMPLETED"
    else:
        initial_status = "DRAFT"

    xai_json = json.dumps(final_reasons, ensure_ascii=False)
    new_balance: int | None = None

    try:
        with transaction(conn):
            conn.execute(
                """
                INSERT INTO draft_transactions
                    (tx_id, intent_id, sender_id, contact_id, recipient_name, recipient_account,
                     bank_code, amount, note, source_type, suggested_alias, decision,
                     risk_score, xai_reasons, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tx_id,
                    intent_id,
                    sender_id,
                    resolved_contact_id,
                    resolved_name,
                    resolved_acct,
                    resolved_bank,
                    amount,
                    note,
                    source_type,
                    safe_alias,
                    final_decision,
                    final_risk,
                    xai_json,
                    initial_status,
                ),
            )

            if final_decision == "PASS_AUTO":
                cur = conn.execute(
                    """
                    UPDATE users
                    SET balance = balance - ?, daily_transferred = daily_transferred + ?
                    WHERE user_id = ? AND balance >= ?
                    """,
                    (amount, amount, sender_id, amount),
                )
                if cur.rowcount == 0:
                    raise WalletError(
                        422,
                        "INSUFFICIENT_BALANCE",
                        "Số dư ví không đủ để thực hiện giao dịch.",
                    )

                conn.execute(
                    """
                    INSERT INTO transactions
                        (tx_id, sender_id, contact_id, recipient_name, recipient_account,
                         bank_code, amount, note)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tx_id,
                        sender_id,
                        resolved_contact_id,
                        resolved_name,
                        resolved_acct,
                        resolved_bank,
                        amount,
                        note,
                    ),
                )
                if resolved_contact_id is not None:
                    _update_contact_stats(conn, resolved_contact_id, amount)

                bal_row = conn.execute(
                    "SELECT balance FROM users WHERE user_id = ?", (sender_id,)
                ).fetchone()
                new_balance = int(bal_row["balance"])
    except sqlite3.IntegrityError as exc:
        # Xử lý race condition trùng intent_id (Idempotency Key)
        if "intent_id" in str(exc):
            existing_row = conn.execute(
                "SELECT * FROM draft_transactions WHERE intent_id = ?",
                (intent_id,),
            ).fetchone()
            if existing_row is not None:
                return _build_response_from_existing_draft(conn, existing_row, sender_id)
        raise

    created_row = conn.execute(
        "SELECT * FROM draft_transactions WHERE tx_id = ?", (tx_id,)
    ).fetchone()
    resp = _build_response_from_existing_draft(
        conn, created_row, sender_id, gatekeeper_latency_ms=gk_latency_ms
    )
    if new_balance is not None:
        resp.new_balance = new_balance
    return resp


def confirm_draft(
    conn: sqlite3.Connection,
    *,
    tx_id: str,
    user_id: str,
    pin_code: str,
    save_alias: bool = False,
) -> ConfirmResponse:
    """
    Xác nhận bản nháp giao dịch bằng mã PIN (Idempotent, 1 transaction SQLite):
    - Trả về kết quả cũ nếu draft đã COMPLETED (không trừ tiền lần 2).
    - Kiểm tra PIN bằng argon2 -> sai PIN trả 401 INVALID_PIN (draft giữ nguyên, không lưu alias).
    - Kiểm tra lại scam_blacklist lúc confirm -> nếu dính trả 409 BLOCKED_BY_BLACKLIST.
    - Trừ balance, cộng daily_transferred, ghi sổ cái `transactions`, đổi draft sang COMPLETED.
    - Post-PIN Commit: chỉ commit `suggested_alias` sau khi PIN OK + save_alias=True + không phải OCR.
    """
    draft = conn.execute(
        "SELECT * FROM draft_transactions WHERE tx_id = ?", (tx_id,)
    ).fetchone()
    if draft is None or draft["sender_id"] != user_id:
        raise WalletError(404, "NOT_FOUND", "Không tìm thấy bản nháp giao dịch.")

    user = conn.execute(
        "SELECT * FROM users WHERE user_id = ?", (user_id,)
    ).fetchone()
    if user is None:
        raise WalletError(404, "NOT_FOUND", "Không tìm thấy người dùng.")

    # Idempotency: confirm lần 2 trên draft đã COMPLETED -> trả kết quả cũ, không trừ tiền nữa
    if draft["status"] == "COMPLETED":
        return ConfirmResponse(
            status="COMPLETED",
            new_balance=int(user["balance"]),
            tx_id=tx_id,
            alias_saved=None,
        )

    if draft["status"] in ("CANCELLED", "BLOCKED"):
        raise WalletError(
            409,
            "DRAFT_NOT_CONFIRMABLE",
            f"Bản nháp ở trạng thái '{draft['status']}' không thể xác nhận.",
        )

    # Xác thực PIN bằng argon2
    try:
        _ph.verify(user["pin_hash"], pin_code)
    except (VerifyMismatchError, InvalidHashError, VerificationError):
        raise WalletError(401, "INVALID_PIN", "Mã PIN không chính xác.")

    # Kiểm tra lại blacklist tại thời điểm confirm (phòng trường hợp STK mới bị đưa vào blacklist)
    bl = check_scam_blacklist(conn, draft["recipient_account"], draft["bank_code"])
    if bl.is_blacklisted:
        with transaction(conn):
            conn.execute(
                "UPDATE draft_transactions SET status = 'BLOCKED' WHERE tx_id = ? AND status = 'DRAFT'",
                (tx_id,),
            )
        raise WalletError(
            409,
            "BLOCKED_BY_BLACKLIST",
            f"Tài khoản nằm trong danh sách đen lừa đảo ({bl.scam_type}).",
        )

    amount = int(draft["amount"])
    alias_saved: str | None = None

    with transaction(conn):
        # Đọc lại status trong transaction để chống race condition confirm song song
        fresh = conn.execute(
            "SELECT status FROM draft_transactions WHERE tx_id = ?", (tx_id,)
        ).fetchone()
        if fresh["status"] == "COMPLETED":
            bal_row = conn.execute(
                "SELECT balance FROM users WHERE user_id = ?", (user_id,)
            ).fetchone()
            return ConfirmResponse(
                status="COMPLETED",
                new_balance=int(bal_row["balance"]),
                tx_id=tx_id,
                alias_saved=None,
            )
        if fresh["status"] != "DRAFT":
            raise WalletError(
                409,
                "DRAFT_NOT_CONFIRMABLE",
                f"Bản nháp ở trạng thái '{fresh['status']}' không thể xác nhận.",
            )

        cur = conn.execute(
            """
            UPDATE users
            SET balance = balance - ?, daily_transferred = daily_transferred + ?
            WHERE user_id = ? AND balance >= ?
            """,
            (amount, amount, user_id, amount),
        )
        if cur.rowcount == 0:
            raise WalletError(
                422,
                "INSUFFICIENT_BALANCE",
                "Số dư ví không đủ để thực hiện giao dịch.",
            )

        conn.execute(
            "UPDATE draft_transactions SET status = 'COMPLETED' WHERE tx_id = ?",
            (tx_id,),
        )

        conn.execute(
            """
            INSERT INTO transactions
                (tx_id, sender_id, contact_id, recipient_name, recipient_account,
                 bank_code, amount, note)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tx_id,
                user_id,
                draft["contact_id"],
                draft["recipient_name"],
                draft["recipient_account"],
                draft["bank_code"],
                amount,
                draft["note"],
            ),
        )

        contact_id = draft["contact_id"]
        # Nếu STK thô và cần lưu alias sau PIN -> tìm theo (owner_id, account_number, bank_code) trước khi INSERT
        if (
            contact_id is None
            and save_alias
            and draft["suggested_alias"]
            and draft["source_type"] != "OCR_RECEIPT"
        ):
            found = conn.execute(
                """
                SELECT contact_id FROM contacts
                WHERE owner_id = ? AND account_number = ? AND UPPER(bank_code) = UPPER(?)
                """,
                (user_id, draft["recipient_account"], draft["bank_code"]),
            ).fetchone()
            if found is not None:
                contact_id = found["contact_id"]
            else:
                contact_id = f"C_{uuid4().hex[:8]}"
                contact_full_name = str(draft["suggested_alias"]).strip() or draft["recipient_name"]
                conn.execute(
                    """
                    INSERT INTO contacts
                        (contact_id, owner_id, full_name, account_number, bank_code, trust_level)
                    VALUES (?, ?, ?, ?, ?, 'NEW')
                    """,
                    (
                        contact_id,
                        user_id,
                        contact_full_name,
                        draft["recipient_account"],
                        draft["bank_code"],
                    ),
                )

        if contact_id is not None:
            _update_contact_stats(conn, contact_id, amount)

        # Post-PIN Commit (NO_OCR_ALIAS + NO_SILENT_OVERWRITE)
        alias_saved = commit_alias_post_pin(
            conn,
            contact_id=contact_id,
            suggested_alias=draft["suggested_alias"],
            source_type=draft["source_type"],
            save_alias=save_alias,
            pin_verified=True,
        )

        bal_row = conn.execute(
            "SELECT balance FROM users WHERE user_id = ?", (user_id,)
        ).fetchone()
        new_balance = int(bal_row["balance"])

    return ConfirmResponse(
        status="COMPLETED",
        new_balance=new_balance,
        tx_id=tx_id,
        alias_saved=alias_saved,
    )


def cancel_draft(
    conn: sqlite3.Connection,
    *,
    tx_id: str,
    user_id: str,
) -> CancelResponse:
    """Hủy bản nháp giao dịch đang ở trạng thái DRAFT."""
    draft = conn.execute(
        "SELECT * FROM draft_transactions WHERE tx_id = ?", (tx_id,)
    ).fetchone()
    if draft is None or draft["sender_id"] != user_id:
        raise WalletError(404, "NOT_FOUND", "Không tìm thấy bản nháp giao dịch.")

    if draft["status"] == "CANCELLED":
        return CancelResponse(status="CANCELLED", tx_id=tx_id)

    if draft["status"] != "DRAFT":
        raise WalletError(
            409,
            "DRAFT_NOT_CONFIRMABLE",
            f"Không thể hủy bản nháp ở trạng thái '{draft['status']}'.",
        )

    with transaction(conn):
        conn.execute(
            "UPDATE draft_transactions SET status = 'CANCELLED' WHERE tx_id = ?",
            (tx_id,),
        )

    return CancelResponse(status="CANCELLED", tx_id=tx_id)


def get_wallet_state(conn: sqlite3.Connection, user_id: str) -> WalletState:
    """Lấy trạng thái ví đầy đủ cho UI (không dành cho LLM)."""
    user = conn.execute(
        "SELECT * FROM users WHERE user_id = ?", (user_id,)
    ).fetchone()
    if user is None:
        raise WalletError(404, "NOT_FOUND", f"Không tìm thấy người dùng '{user_id}'.")

    contact_rows = conn.execute(
        "SELECT * FROM contacts WHERE owner_id = ? ORDER BY contact_id",
        (user_id,),
    ).fetchall()

    contacts: list[ContactView] = []
    for c in contact_rows:
        alias_rows = conn.execute(
            """
            SELECT alias_raw FROM contact_aliases
            WHERE contact_id = ?
            ORDER BY usage_count DESC, id ASC
            """,
            (c["contact_id"],),
        ).fetchall()
        contacts.append(
            ContactView(
                contact_id=c["contact_id"],
                full_name=c["full_name"],
                bank_code=c["bank_code"],
                account_number=c["account_number"],
                trust_level=c["trust_level"],
                aliases=[r["alias_raw"] for r in alias_rows],
            )
        )

    tx_rows = conn.execute(
        """
        SELECT tx_id, recipient_name, bank_code, amount, note, completed_at
        FROM transactions
        WHERE sender_id = ?
        ORDER BY completed_at DESC, tx_id DESC
        LIMIT 20
        """,
        (user_id,),
    ).fetchall()

    recent_transactions = [
        TransactionView(
            tx_id=r["tx_id"],
            recipient_name=r["recipient_name"],
            bank_code=r["bank_code"],
            amount=int(r["amount"]),
            note=r["note"],
            completed_at=str(r["completed_at"]),
        )
        for r in tx_rows
    ]

    return WalletState(
        balance=int(user["balance"]),
        daily_transferred=int(user["daily_transferred"]),
        auto_approve_limit=int(user["auto_approve_limit"]),
        contacts=contacts,
        recent_transactions=recent_transactions,
    )


def reset_wallet_demo(conn: sqlite3.Connection, user_id: str) -> ResetResponse:
    """Reset dữ liệu demo của user về mặc định (balance 10.000.000 VNĐ)."""
    reset_demo(conn, user_id)
    user = conn.execute(
        "SELECT balance FROM users WHERE user_id = ?", (user_id,)
    ).fetchone()
    return ResetResponse(status="RESET_OK", balance=int(user["balance"]))


def _strip_non_money_counts(text: str) -> str:
    cleaned = _NON_MONEY_PRE_RE.sub(" ", text)
    cleaned = _NON_MONEY_POST_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_clean_name_candidate(masked_text: str) -> str:
    cleaned = _STRIP_MONEY_RE.sub(" ", masked_text)
    cleaned = _BANK_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[,.;:!?]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _conversational_reply_for_missing_amount(norm_msg: str) -> str | None:
    if _GREETING_RE.search(norm_msg):
        return (
            "Xin chào! Mình là SafePay Agent — trợ lý thanh toán ví MoMo thông minh. "
            "Mình có thể giúp bạn chuyển tiền theo tên/biệt danh hoặc STK, chia hóa đơn từ ảnh, "
            "tra cứu lịch sử giao dịch và kiểm tra cảnh báo lừa đảo. Bạn muốn mình hỗ trợ gì hôm nay ạ?"
        )
    if _THANKS_RE.search(norm_msg):
        return "Không có chi ạ! Nếu bạn cần chuyển tiền, kiểm tra STK hay chia hóa đơn thì cứ nhắn mình nhé."
    if _BYE_RE.search(norm_msg):
        return "Tạm biệt bạn! Chúc bạn một ngày tốt lành. Khi nào cần giao dịch an toàn, cứ gọi SafePay Agent nhé."
    if _HELP_RE.search(norm_msg):
        return (
            "Mình là SafePay Agent! Mình có thể hỗ trợ bạn:\n"
            "• Chuyển tiền tự nhiên theo biệt danh (VD: 'Chuyển 500k cho thằng Nam') hoặc STK.\n"
            "• Tải ảnh hóa đơn để OCR tự động đọc và chia tiền nhóm.\n"
            "• Kiểm tra cảnh báo lừa đảo và bảo vệ 100% thông tin cá nhân (Zero-PII).\n"
            "Bạn muốn thử lệnh nào ngay bây giờ ạ?"
        )
    return None


def handle_chat_message(
    conn: sqlite3.Connection,
    req: ChatRequest,
    *,
    proxy: PrivacyProxy,
    clarify_store: ClarifyContextStore,
    gatekeeper_hook: "GatekeeperHook | None" = None,
    masked_ocr_text: str | None = None,
) -> ChatResponse:
    """
    Xử lý POST /api/chat hoàn toàn xác định qua Privacy Proxy + Currency Parser +
    Zero-PII lookup_contact + Hard Guardrails + Idempotency Key.
    """
    intent_str = str(req.intent_id)
    conv_key = f"{req.user_id}:{req.conversation_id}" if req.conversation_id else f"{req.user_id}:default"

    # (1) Idempotency Key check
    existing = conn.execute(
        "SELECT * FROM draft_transactions WHERE intent_id = ?",
        (intent_str,),
    ).fetchone()
    if existing is not None:
        return _build_response_from_existing_draft(conn, existing, req.user_id)

    user = conn.execute(
        "SELECT * FROM users WHERE user_id = ?", (req.user_id,)
    ).fetchone()
    if user is None:
        raise WalletError(404, "NOT_FOUND", f"Không tìm thấy người dùng '{req.user_id}'.")

    prior_ctx: _PendingClarify | None = None
    if req.clarify_choice and req.clarify_choice.ref_intent_id is not None:
        prior_ctx = clarify_store.pop(str(req.clarify_choice.ref_intent_id))

    slot_ctx: _PendingClarify | None = None
    if not req.image_base64 and req.clarify_choice is None and prior_ctx is None:
        slot_ctx = clarify_store.get_slot(conv_key)
        if slot_ctx is not None and slot_ctx.pending_confirm:
            cleaned_reply = re.sub(r"\s+", " ", re.sub(r"[.!?,:;]+", " ", normalize_text(req.message))).strip()
            if cleaned_reply in _DET_AFFIRMATIVE and slot_ctx.resolved_contact_id and slot_ctx.amount is not None:
                clarify_store.pop_slot(conv_key)
                return create_draft_transfer(
                    conn,
                    intent_id=intent_str,
                    sender_id=req.user_id,
                    amount=slot_ctx.amount,
                    source_type=slot_ctx.source_type,
                    bank_code=slot_ctx.bank_code,
                    contact_id=slot_ctx.resolved_contact_id,
                    note=slot_ctx.masked_message,
                    suggested_alias=None,
                    proxy=proxy,
                    session_id=slot_ctx.session_id,
                    gatekeeper_hook=gatekeeper_hook,
                    masked_message=(
                        f"{slot_ctx.masked_message} | {masked_ocr_text}"
                        if masked_ocr_text
                        else slot_ctx.masked_message
                    ),
                    tool_name=(
                        "parse_receipt_image"
                        if slot_ctx.source_type == "OCR_RECEIPT"
                        else "create_draft_transfer"
                    ),
                    matched_contact_count=1,
                )
            if cleaned_reply in _DET_NEGATIVE:
                clarify_store.pop_slot(conv_key)
                return ChatResponse(
                    reply_text="Đã hủy yêu cầu nhé. Bạn cần mình hỗ trợ gì thêm không ạ?",
                    decision="CLARIFY",
                    risk_score=0.0,
                    xai_reasons=[],
                    draft=None,
                    clarify_options=None,
                    new_balance=None,
                )
            clarify_store.pop_slot(conv_key)
            slot_ctx = None

    session_id = prior_ctx.session_id if prior_ctx else f"{req.user_id}:{intent_str}"
    mask_res = proxy.mask(session_id, req.message)
    masked_text = mask_res.masked_text

    # Tìm token STK trong tin nhắn hiện tại hoặc ngữ cảnh CLARIFY trước
    acct_token: str | None = next(
        (tok for tok, kind in mask_res.tokens.items() if kind == "ACCT"),
        None,
    )
    if acct_token is None and _BANK_RE.search(masked_text):
        acct_token = next(
            (tok for tok, kind in mask_res.tokens.items() if kind == "PHONE"),
            None,
        )
    if acct_token is None and prior_ctx is not None:
        acct_token = prior_ctx.acct_token

    if req.image_base64:
        source_type: SourceType = "OCR_RECEIPT"
    elif prior_ctx is not None:
        source_type = prior_ctx.source_type
    elif acct_token is not None:
        source_type = "CHAT_RAW_ACCT"
    else:
        source_type = "CHAT_CONTACT"

    bank_code = _extract_bank_code(
        masked_text, default=prior_ctx.bank_code if prior_ctx else "MB"
    )
    recipient_query = _extract_recipient_query(masked_text) or (
        prior_ctx.recipient_query if prior_ctx else None
    )
    suggested_alias = enforce_no_ocr_alias(
        source_type,
        recipient_query if acct_token is not None else (prior_ctx.suggested_alias if prior_ctx else None),
    )
    resolved_contact_id: str | None = prior_ctx.resolved_contact_id if prior_ctx else None

    # (2) Deterministic Currency Parser
    amount: int | None = None
    note_text = masked_text
    is_from_slot = False
    norm_msg = normalize_text(req.message)
    has_transfer_intent = bool(_TRANSFER_VERB_RE.search(norm_msg))
    if req.clarify_choice and req.clarify_choice.amount is not None:
        amount = req.clarify_choice.amount
        if prior_ctx:
            note_text = prior_ctx.masked_message
    elif prior_ctx and prior_ctx.amount is not None:
        amount = prior_ctx.amount
        note_text = prior_ctx.masked_message
    elif req.clarify_choice and req.clarify_choice.contact_id:
        # User vừa chọn 1 contact từ danh sách trùng tên nhưng chưa có số tiền (bỏ qua số ****xxx trong label)
        selected_cid = req.clarify_choice.contact_id
        c_row = conn.execute(
            "SELECT full_name, account_number, bank_code FROM contacts WHERE contact_id = ? AND owner_id = ?",
            (selected_cid, req.user_id),
        ).fetchone()
        clarify_store.put_slot(
            conv_key,
            _PendingClarify(
                user_id=req.user_id,
                masked_message=prior_ctx.masked_message if prior_ctx else masked_text,
                source_type=source_type,
                amount=None,
                recipient_query=prior_ctx.recipient_query if prior_ctx else None,
                acct_token=None,
                bank_code=str(c_row["bank_code"]) if c_row else bank_code,
                suggested_alias=enforce_no_ocr_alias(
                    source_type, prior_ctx.recipient_query if prior_ctx else None
                ),
                session_id=session_id,
                expires_at=0.0,
                resolved_contact_id=selected_cid,
            ),
        )
        label_name = str(c_row["full_name"]) if c_row else "người nhận"
        label_bank = str(c_row["bank_code"]) if c_row else bank_code
        tail = str(c_row["account_number"])[-3:] if c_row else "***"
        return ChatResponse(
            reply_text=(
                f"Mình đã ghi nhận người nhận {label_name} ({label_bank} ****{tail}). "
                "Bạn muốn chuyển bao nhiêu tiền ạ? (VD: 200k, 500 nghìn)"
            ),
            decision="CLARIFY",
            risk_score=0.0,
            xai_reasons=[],
            draft=None,
            clarify_options=None,
            new_balance=None,
        )
    else:
        cur_res = parse_currency(_strip_non_money_counts(masked_text))
        if cur_res.status == "INVALID":
            return ChatResponse(
                reply_text="Số tiền giao dịch phải lớn hơn 0 VNĐ. Bạn vui lòng nhập lại số tiền hợp lệ nhé!",
                decision="CLARIFY",
                risk_score=0.0,
                xai_reasons=[],
                draft=None,
                clarify_options=None,
                new_balance=None,
            )

        # Kiểm tra ghép ngữ cảnh slot chờ từ lượt trước
        if slot_ctx is not None and not req.image_base64:
            if cur_res.status in ("OK", "AMBIGUOUS") and acct_token is None and recipient_query is None and (
                slot_ctx.resolved_contact_id or slot_ctx.acct_token or slot_ctx.recipient_query
            ):
                clarify_store.pop_slot(conv_key)
                is_from_slot = True
                if slot_ctx.acct_token:
                    session_id = slot_ctx.session_id
                    acct_token = slot_ctx.acct_token
                source_type = slot_ctx.source_type
                bank_code = slot_ctx.bank_code
                recipient_query = slot_ctx.recipient_query
                resolved_contact_id = slot_ctx.resolved_contact_id
                suggested_alias = slot_ctx.suggested_alias
                note_text = slot_ctx.masked_message
            elif cur_res.status in ("OK", "AMBIGUOUS") and (acct_token is not None or recipient_query is not None):
                # Lệnh chuyển tiền mới đầy đủ -> bỏ slot cũ
                clarify_store.pop_slot(conv_key)

        if cur_res.status == "AMBIGUOUS":
            if not (has_transfer_intent or is_from_slot or acct_token is not None):
                return ChatResponse(
                    reply_text=(
                        "Hiện mình đang chạy ở chế độ quy tắc cục bộ (chưa bật Gemini AI) nên chỉ xử lý các lệnh giao dịch ví. "
                        "Bạn hãy bật Gemini AI ở Backend để trò chuyện tự do, hoặc nhập lệnh chuyển tiền nhé (VD: 'Chuyển 500k cho thằng Nam')!"
                    ),
                    decision="CLARIFY",
                    risk_score=0.0,
                    xai_reasons=[],
                    draft=None,
                    clarify_options=None,
                    new_balance=None,
                )
            clarify_store.put(
                intent_str,
                _PendingClarify(
                    user_id=req.user_id,
                    masked_message=note_text,
                    source_type=source_type,
                    amount=None,
                    recipient_query=recipient_query,
                    acct_token=acct_token,
                    bank_code=bank_code,
                    suggested_alias=suggested_alias,
                    session_id=session_id,
                    expires_at=0.0,
                    resolved_contact_id=resolved_contact_id,
                ),
            )
            return ChatResponse(
                reply_text=cur_res.reason or "Vui lòng xác nhận đơn vị tiền tệ.",
                decision="CLARIFY",
                risk_score=0.0,
                xai_reasons=["AMBIGUOUS_CURRENCY_UNIT: Số tiền không kèm đơn vị rõ ràng."],
                draft=None,
                clarify_options=ClarifyOptions(
                    kind="CURRENCY_UNIT",
                    options=[
                        ClarifyOptionItem(label=opt.label, amount=opt.amount)
                        for opt in cur_res.options
                    ],
                ),
                new_balance=None,
            )

        if cur_res.status == "NOT_FOUND":
            # Lượt 2 bổ sung người nhận sau khi lượt 1 chỉ nhập số tiền (VD: "Chuyển 500k" -> "thằng Nam")
            if (
                slot_ctx is not None
                and slot_ctx.amount is not None
                and not req.image_base64
                and _conversational_reply_for_missing_amount(norm_msg) is None
            ):
                clarify_store.pop_slot(conv_key)
                is_from_slot = True
                amount = slot_ctx.amount
                note_text = f"{slot_ctx.masked_message} ({masked_text})"
                if acct_token is None and recipient_query is None:
                    recipient_query = masked_text.strip()
            else:
                if not has_transfer_intent and acct_token is None and recipient_query is None:
                    clarify_store.pop_slot(conv_key)
                    convo_reply = _conversational_reply_for_missing_amount(norm_msg)
                    return ChatResponse(
                        reply_text=convo_reply
                        or (
                            "Hiện mình đang chạy ở chế độ quy tắc cục bộ (chưa bật Gemini AI). "
                            "Bạn có thể nhập lệnh giao dịch như \"Chuyển 500k cho thằng Nam\", hoặc bật Gemini AI ở Backend để trò chuyện tự do nhé!"
                        ),
                        decision="CLARIFY",
                        risk_score=0.0,
                        xai_reasons=[],
                        draft=None,
                        clarify_options=None,
                        new_balance=None,
                    )

                # Có ý định chuyển tiền hoặc nhắc người nhận/STK nhưng thiếu số tiền -> hỏi lại tự nhiên & lưu slot
                if acct_token is not None:
                    clarify_store.put_slot(
                        conv_key,
                        _PendingClarify(
                            user_id=req.user_id,
                            masked_message=masked_text,
                            source_type="CHAT_RAW_ACCT",
                            amount=None,
                            recipient_query=recipient_query,
                            acct_token=acct_token,
                            bank_code=bank_code,
                            suggested_alias=suggested_alias,
                            session_id=session_id,
                            expires_at=0.0,
                        ),
                    )
                    return ChatResponse(
                        reply_text=(
                            f"Mình đã nhận được số tài khoản ngân hàng {bank_code}"
                            + (f" ({recipient_query})" if recipient_query else "")
                            + ". Bạn muốn chuyển bao nhiêu tiền ạ? (VD: 200k, 500.000đ)"
                        ),
                        decision="CLARIFY",
                        risk_score=0.0,
                        xai_reasons=[],
                        draft=None,
                        clarify_options=None,
                        new_balance=None,
                    )

                if recipient_query:
                    lookup_res = lookup_contact_with_fuzzy(conn, req.user_id, recipient_query)
                    matches = lookup_res["matches"]
                    fuzzy_matches = lookup_res["fuzzy_matches"]
                    if len(matches) == 1:
                        m = matches[0]
                        clarify_store.put_slot(
                            conv_key,
                            _PendingClarify(
                                user_id=req.user_id,
                                masked_message=masked_text,
                                source_type="CHAT_CONTACT",
                                amount=None,
                                recipient_query=recipient_query,
                                acct_token=None,
                                bank_code=m["bank_code"],
                                suggested_alias=None,
                                session_id=session_id,
                                expires_at=0.0,
                                resolved_contact_id=m["contact_id"],
                            ),
                        )
                        return ChatResponse(
                            reply_text=(
                                f"Mình tìm thấy {m['alias']} ({m['bank_code']} {m['masked_acct']}) trong danh bạ. "
                                "Bạn muốn chuyển bao nhiêu tiền ạ? (VD: 200k, 500 nghìn)"
                            ),
                            decision="CLARIFY",
                            risk_score=0.0,
                            xai_reasons=[],
                            draft=None,
                            clarify_options=None,
                            new_balance=None,
                        )
                    if len(matches) >= 2:
                        clarify_store.put(
                            intent_str,
                            _PendingClarify(
                                user_id=req.user_id,
                                masked_message=masked_text,
                                source_type="CHAT_CONTACT",
                                amount=None,
                                recipient_query=recipient_query,
                                acct_token=None,
                                bank_code=bank_code,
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
                        return ChatResponse(
                            reply_text="Mình tìm thấy nhiều người nhận trùng tên. Bạn chọn đúng người bên dưới rồi nhắn kèm số tiền muốn chuyển nhé!",
                            decision="CLARIFY",
                            risk_score=0.0,
                            xai_reasons=["AMBIGUOUS_CONTACT: Có từ 2 danh bạ khớp từ khóa."],
                            draft=None,
                            clarify_options=ClarifyOptions(kind="CONTACT", options=options),
                            new_balance=None,
                        )

                    if len(fuzzy_matches) == 1:
                        fm = fuzzy_matches[0]
                        clarify_store.put_slot(
                            conv_key,
                            _PendingClarify(
                                user_id=req.user_id,
                                masked_message=masked_text,
                                source_type="CHAT_CONTACT",
                                amount=None,
                                recipient_query=recipient_query,
                                acct_token=None,
                                bank_code=fm["bank_code"],
                                suggested_alias=None,
                                session_id=session_id,
                                expires_at=0.0,
                                resolved_contact_id=fm["contact_id"],
                            ),
                        )
                        return ChatResponse(
                            reply_text=(
                                f"Mình không tìm thấy '{recipient_query}' trong danh bạ. "
                                f"Ý bạn có phải là {fm['alias']} ({fm['bank_code']} {fm['masked_acct']}) không? "
                                "Nếu đúng, bạn nhắn kèm số tiền muốn chuyển nhé!"
                            ),
                            decision="CLARIFY",
                            risk_score=0.0,
                            xai_reasons=["FUZZY_CONTACT_CONFIRMATION: Tên khác dấu với danh bạ."],
                            draft=None,
                            clarify_options=None,
                            new_balance=None,
                        )

                    return ChatResponse(
                        reply_text=(
                            f"Mình chưa tìm thấy '{recipient_query}' trong danh bạ và cũng chưa thấy số tiền cần chuyển. "
                            "Bạn cho mình biết tên chính xác trong danh bạ (hoặc số tài khoản + ngân hàng) và số tiền muốn chuyển nhé!"
                        ),
                        decision="CLARIFY",
                        risk_score=0.0,
                        xai_reasons=[],
                        draft=None,
                        clarify_options=None,
                        new_balance=None,
                    )

                return ChatResponse(
                    reply_text=(
                        "Bạn muốn chuyển bao nhiêu tiền và gửi cho ai ạ? "
                        "Bạn có thể nhắn ví dụ: \"Chuyển 500k cho thằng Nam\" hoặc kèm số tài khoản ngân hàng."
                    ),
                    decision="CLARIFY",
                    risk_score=0.0,
                    xai_reasons=[],
                    draft=None,
                    clarify_options=None,
                    new_balance=None,
                )
        else:
            amount = cur_res.amount

    assert amount is not None

    # Phân giải người nhận
    contact_id: str | None = None
    recipient_account: str | None = None

    if req.clarify_choice and req.clarify_choice.contact_id:
        contact_id = req.clarify_choice.contact_id
        # Chọn người nhận chỉ đề xuất alias trên draft. Confirm PIN mới có thể ghi danh bạ.
        if prior_ctx and prior_ctx.recipient_query:
            suggested_alias = enforce_no_ocr_alias(source_type, prior_ctx.recipient_query)
    elif resolved_contact_id is not None:
        contact_id = resolved_contact_id
    elif acct_token is not None:
        recipient_account = acct_token
    else:
        query_to_use = recipient_query or _extract_clean_name_candidate(masked_text) or masked_text
        lookup_res = lookup_contact_with_fuzzy(conn, req.user_id, query_to_use)
        matches = lookup_res["matches"]
        fuzzy_matches = lookup_res["fuzzy_matches"]
        if len(matches) == 0:
            if len(fuzzy_matches) == 1:
                fm = fuzzy_matches[0]
                if not req.image_base64:
                    clarify_store.put_slot(
                        conv_key,
                        _PendingClarify(
                            user_id=req.user_id,
                            masked_message=note_text,
                            source_type="CHAT_CONTACT",
                            amount=amount,
                            recipient_query=query_to_use,
                            acct_token=None,
                            bank_code=fm["bank_code"],
                            suggested_alias=None,
                            session_id=session_id,
                            expires_at=0.0,
                            resolved_contact_id=fm["contact_id"],
                            pending_confirm=True,
                        ),
                    )
                return ChatResponse(
                    reply_text=(
                        f"Mình không tìm thấy '{query_to_use}' trong danh bạ. "
                        f"Ý bạn có phải muốn chuyển {format_vnd(amount)} cho {fm['alias']} ({fm['bank_code']} {fm['masked_acct']}) không? "
                        "Nhắn 'Đồng ý' để tiếp tục nhé!"
                    ),
                    decision="CLARIFY",
                    risk_score=0.0,
                    xai_reasons=["FUZZY_CONTACT_CONFIRMATION: Tên có dấu khác với danh bạ, yêu cầu xác nhận."],
                    draft=None,
                    clarify_options=None,
                    new_balance=None,
                )
            if len(fuzzy_matches) >= 2:
                clarify_store.put(
                    intent_str,
                    _PendingClarify(
                        user_id=req.user_id,
                        masked_message=note_text,
                        source_type=source_type,
                        amount=amount,
                        recipient_query=query_to_use,
                        acct_token=None,
                        bank_code=bank_code,
                        suggested_alias=None,
                        session_id=session_id,
                        expires_at=0.0,
                    ),
                )
                return ChatResponse(
                    reply_text=f"Mình không tìm thấy chính xác '{query_to_use}' trong danh bạ. Bạn có muốn chọn một trong các người dưới đây không?",
                    decision="CLARIFY",
                    risk_score=0.0,
                    xai_reasons=["FUZZY_CONTACT_CONFIRMATION: Tên có dấu khác với danh bạ, yêu cầu chọn lại."],
                    draft=None,
                    clarify_options=ClarifyOptions(
                        kind="CONTACT",
                        options=[
                            ClarifyOptionItem(
                                label=f"{m['alias']} — {m['bank_code']} {m['masked_acct']}",
                                contact_id=m["contact_id"],
                            )
                            for m in fuzzy_matches
                        ],
                    ),
                    new_balance=None,
                )
            if not has_transfer_intent and not is_from_slot and not req.image_base64 and req.clarify_choice is None:
                return ChatResponse(
                    reply_text=(
                        "Hiện mình đang chạy ở chế độ quy tắc cục bộ (chưa bật Gemini AI) nên chỉ xử lý các lệnh giao dịch ví. "
                        "Bạn hãy bật Gemini AI ở Backend để trò chuyện tự do, hoặc nhập lệnh chuyển tiền nhé!"
                    ),
                    decision="CLARIFY",
                    risk_score=0.0,
                    xai_reasons=[],
                    draft=None,
                    clarify_options=None,
                    new_balance=None,
                )
            if not req.image_base64:
                clarify_store.put_slot(
                    conv_key,
                    _PendingClarify(
                        user_id=req.user_id,
                        masked_message=note_text,
                        source_type="CHAT_CONTACT",
                        amount=amount,
                        recipient_query=None,
                        acct_token=None,
                        bank_code=bank_code,
                        suggested_alias=None,
                        session_id=session_id,
                        expires_at=0.0,
                    ),
                )
            msg_missing_recipient = (
                f"Mình chưa tìm thấy người nhận phù hợp cho giao dịch {format_vnd(amount)}. "
                "Bạn muốn chuyển cho ai trong danh bạ hay tới số tài khoản + ngân hàng nào ạ?"
                if not recipient_query
                else (
                    f"Mình chưa tìm thấy '{recipient_query}' trong danh bạ để chuyển {format_vnd(amount)}. "
                    "Bạn có thể nhập tên có trong danh bạ hoặc cung cấp số tài khoản kèm ngân hàng nhé!"
                )
            )
            return ChatResponse(
                reply_text=msg_missing_recipient,
                decision="CLARIFY",
                risk_score=0.0,
                xai_reasons=["CONTACT_NOT_FOUND: Không khớp danh bạ nào."] if recipient_query else [],
                draft=None,
                clarify_options=None,
                new_balance=None,
            )
        if len(matches) >= 2:
            clarify_store.put(
                intent_str,
                _PendingClarify(
                    user_id=req.user_id,
                    masked_message=note_text,
                    source_type=source_type,
                    amount=amount,
                    recipient_query=query_to_use,
                    acct_token=None,
                    bank_code=bank_code,
                    suggested_alias=None,
                    session_id=session_id,
                    expires_at=0.0,
                ),
            )
            options: list[ClarifyOptionItem] = []
            for m in matches:
                # Nhãn CLARIFY chỉ dùng alias + bank_code + masked_acct (không lộ STK đầy đủ)
                label = f"{m['alias']} — {m['bank_code']} {m['masked_acct']}"
                options.append(
                    ClarifyOptionItem(label=label, contact_id=m["contact_id"])
                )
            return ChatResponse(
                reply_text="Tìm thấy nhiều người nhận trùng tên. Vui lòng chọn đúng người.",
                decision="CLARIFY",
                risk_score=0.0,
                xai_reasons=["AMBIGUOUS_CONTACT: Có từ 2 danh bạ khớp từ khóa."],
                draft=None,
                clarify_options=ClarifyOptions(kind="CONTACT", options=options),
                new_balance=None,
            )
        if not has_transfer_intent and not is_from_slot and not req.image_base64 and req.clarify_choice is None:
            m = matches[0]
            clarify_store.put_slot(
                conv_key,
                _PendingClarify(
                    user_id=req.user_id,
                    masked_message=note_text,
                    source_type="CHAT_CONTACT",
                    amount=amount,
                    recipient_query=query_to_use,
                    acct_token=None,
                    bank_code=m["bank_code"],
                    suggested_alias=None,
                    session_id=session_id,
                    expires_at=0.0,
                    resolved_contact_id=m["contact_id"],
                    pending_confirm=True,
                ),
            )
            return ChatResponse(
                reply_text=(
                    f"Bạn muốn chuyển {format_vnd(amount)} cho {m['alias']} ({m['bank_code']} {m['masked_acct']}) đúng không ạ? "
                    "Nhắn 'Đồng ý' để tiếp tục nhé!"
                ),
                decision="CLARIFY",
                risk_score=0.0,
                xai_reasons=["TRANSFER_INTENT_CONFIRMATION: Câu rút gọn không có từ khóa chuyển tiền, yêu cầu xác nhận nhanh."],
                draft=None,
                clarify_options=None,
                new_balance=None,
            )
        contact_id = matches[0]["contact_id"]

    return create_draft_transfer(
        conn,
        intent_id=intent_str,
        sender_id=req.user_id,
        amount=amount,
        source_type=source_type,
        bank_code=bank_code,
        recipient_account=recipient_account,
        contact_id=contact_id,
        note=note_text,
        suggested_alias=suggested_alias,
        proxy=proxy,
        session_id=session_id,
        gatekeeper_hook=gatekeeper_hook,
        masked_message=(
            f"{note_text} | {masked_ocr_text}" if masked_ocr_text else note_text
        ),
        tool_name=(
            "parse_receipt_image"
            if source_type == "OCR_RECEIPT"
            else "create_draft_transfer"
        ),
        matched_contact_count=1 if contact_id is not None else 0,
    )
