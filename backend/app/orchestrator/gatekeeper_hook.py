"""
gatekeeper_hook.py — Giao diện và implementation gắn Gatekeeper ONNX (<20M params) ở T12.

Hỗ trợ:
- `NoOpGatekeeperHook` (`is_loaded=False`): dùng khi tắt Gatekeeper hoặc test Rule-only (T07/T10).
- `OnnxGatekeeperHook` (`is_loaded=True`): nạp `gatekeeper_int8.onnx` (<20M tham số) qua
  `ml.gatekeeper.inference.OnnxGatekeeper` với singleton cache + warmup CPU kernel.
- `merge_guardrail_eval_and_gatekeeper`: hợp nhất bảo thủ ngay trước khi ghi DB/trừ tiền.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import logging
import os
from pathlib import Path
import sqlite3
import sys
import threading
from typing import Any, Protocol, cast

from app.wallet.guardrails import Decision, GuardrailEvaluation, SourceType
from app.wallet.schemas import ChatResponse

logger = logging.getLogger("safepay.gatekeeper")


@dataclass(frozen=True)
class GatekeeperResult:
    decision: Decision
    risk_score: float
    xai_reasons: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    raw_argmax_decision: Decision | None = None
    ort_latency_ms: float = 0.0
    probabilities: dict[str, float] = field(default_factory=dict)


class GatekeeperHook(Protocol):
    @property
    def is_loaded(self) -> bool: ...

    def evaluate(
        self,
        conn: sqlite3.Connection,
        *,
        user_id: str,
        masked_message: str,
        tool_name: str,
        note: str | None,
        source_type: SourceType,
        amount: int,
        contact_id: str | None,
        matched_contact_count: int = 1,
        amount_ambiguous: bool | None = None,
        now_utc: datetime | None = None,
    ) -> GatekeeperResult | None: ...


class NoOpGatekeeperHook:
    """Hook mặc định khi chưa nạp ONNX Gatekeeper (Rule-only / T07 / T10)."""

    @property
    def is_loaded(self) -> bool:
        return False

    def evaluate(
        self,
        conn: sqlite3.Connection,
        *,
        user_id: str,
        masked_message: str,
        tool_name: str,
        note: str | None,
        source_type: SourceType,
        amount: int,
        contact_id: str | None,
        matched_contact_count: int = 1,
        amount_ambiguous: bool | None = None,
        now_utc: datetime | None = None,
    ) -> GatekeeperResult | None:
        return None


_ONNX_ENGINE_CACHE: dict[tuple[str, str, str, str, int], Any] = {}
_ONNX_CACHE_LOCK = threading.Lock()


def _ensure_ml_importable() -> Path | None:
    """
    Đảm bảo `ml.gatekeeper.inference` import được bất kể cwd là `backend/` (`start.bat`),
    Docker `/srv/safepay`, hay thư mục gốc monorepo.
    """
    here = Path(__file__).resolve()
    candidates = [here.parents[2], here.parents[3]]
    for candidate in candidates:
        if (candidate / "ml" / "gatekeeper" / "inference.py").is_file():
            cand_str = str(candidate)
            if cand_str not in sys.path:
                sys.path.insert(0, cand_str)
            return candidate
    return None


def _parse_threads_env(intra_op_threads: int | None) -> int:
    if intra_op_threads is not None:
        return max(1, int(intra_op_threads))
    raw = os.environ.get("SAFEPAY_GATEKEEPER_THREADS", "2").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 2


class OnnxGatekeeperHook:
    """Triển khai `GatekeeperHook` chạy ONNX INT8 Gatekeeper cục bộ trên CPU (T12)."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        calibration_path: str | Path | None = None,
        schema_path: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        *,
        intra_op_threads: int | None = None,
        warmup: bool = True,
    ) -> None:
        _ensure_ml_importable()
        from ml.gatekeeper.inference import (
            DEFAULT_CALIBRATION_PATH,
            DEFAULT_INT8_MODEL_PATH,
            OnnxGatekeeper,
        )
        from ml.gatekeeper.preprocessing import DEFAULT_SCHEMA_PATH, DEFAULT_TOKENIZER_PATH

        resolved_model = Path(
            model_path
            or os.environ.get("SAFEPAY_GATEKEEPER_MODEL_PATH")
            or DEFAULT_INT8_MODEL_PATH
        ).resolve()
        resolved_cal = Path(
            calibration_path
            or os.environ.get("SAFEPAY_GATEKEEPER_CALIBRATION_PATH")
            or DEFAULT_CALIBRATION_PATH
        ).resolve()
        resolved_schema = Path(
            schema_path
            or os.environ.get("SAFEPAY_GATEKEEPER_SCHEMA_PATH")
            or DEFAULT_SCHEMA_PATH
        ).resolve()
        resolved_tok = Path(
            tokenizer_path
            or os.environ.get("SAFEPAY_GATEKEEPER_TOKENIZER_PATH")
            or DEFAULT_TOKENIZER_PATH
        ).resolve()
        threads = _parse_threads_env(intra_op_threads)

        cache_key = (
            str(resolved_model),
            str(resolved_cal),
            str(resolved_schema),
            str(resolved_tok),
            threads,
        )
        with _ONNX_CACHE_LOCK:
            engine = _ONNX_ENGINE_CACHE.get(cache_key)
            if engine is None:
                engine = OnnxGatekeeper(
                    model_path=resolved_model,
                    calibration_path=resolved_cal,
                    schema_path=resolved_schema,
                    tokenizer_path=resolved_tok,
                    intra_op_threads=threads,
                    trim_padding=True,
                )
                if warmup:
                    engine.predict(
                        user_message="chuyển 50k cho thằng Nam",
                        tool_name="create_draft_transfer",
                        note="",
                        source_type="CHAT_CONTACT",
                        tabular_payload={
                            "amount": 50_000,
                            "balance": 10_000_000,
                            "auto_approve_limit": 100_000,
                            "daily_transferred": 0,
                            "contact_id": "C_001",
                            "trust_level": "TRUSTED",
                            "recipient_transfer_count": 1,
                            "matched_contact_count": 1,
                            "vn_local_hour": 12,
                            "amount_ambiguous": False,
                        },
                    )
                _ONNX_ENGINE_CACHE[cache_key] = engine
        self._engine = engine

    @property
    def is_loaded(self) -> bool:
        return self._engine is not None

    def evaluate(
        self,
        conn: sqlite3.Connection,
        *,
        user_id: str,
        masked_message: str,
        tool_name: str,
        note: str | None,
        source_type: SourceType,
        amount: int,
        contact_id: str | None,
        matched_contact_count: int = 1,
        amount_ambiguous: bool | None = None,
        now_utc: datetime | None = None,
    ) -> GatekeeperResult | None:
        if self._engine is None:
            return None

        safe_tool_name = (
            tool_name
            if tool_name in self._engine.tokenizer.valid_tool_names
            else "create_draft_transfer"
        )
        pred = self._engine.predict_from_db(
            conn,
            user_id=user_id,
            masked_message=masked_message,
            tool_name=safe_tool_name,
            note=note,
            source_type=source_type,
            amount=amount,
            contact_id=contact_id,
            matched_contact_count=matched_contact_count,
            now_utc=now_utc,
            amount_ambiguous=amount_ambiguous,
        )
        return GatekeeperResult(
            decision=cast(Decision, pred.decision),
            risk_score=float(pred.risk_score),
            xai_reasons=list(pred.xai_reasons),
            latency_ms=float(pred.latency_ms),
            raw_argmax_decision=cast(Decision, pred.raw_argmax_decision),
            ort_latency_ms=float(pred.ort_latency_ms),
            probabilities=dict(pred.probabilities),
        )


def build_default_gatekeeper_hook(*, enabled: bool | None = None) -> GatekeeperHook:
    """
    Khởi tạo GatekeeperHook mặc định cho FastAPI app:
    - Bật theo mặc định (`SAFEPAY_GATEKEEPER_ENABLED=1`), trừ khi truyền `enabled=False`
      hoặc env tắt (`0`, `false`, `no`, `off`).
    - Nếu không tìm thấy artifact/dependency và `SAFEPAY_GATEKEEPER_STRICT` != 1, fallback về NoOp.
    """
    if enabled is not None:
        is_enabled = bool(enabled)
    else:
        raw_env = os.environ.get("SAFEPAY_GATEKEEPER_ENABLED", "1").strip().lower()
        is_enabled = raw_env not in {"0", "false", "no", "off"}

    if not is_enabled:
        return NoOpGatekeeperHook()

    strict = os.environ.get("SAFEPAY_GATEKEEPER_STRICT", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    try:
        return OnnxGatekeeperHook()
    except Exception as exc:
        if strict:
            raise
        logger.warning("Không thể nạp ONNX Gatekeeper (%s); dùng NoOpGatekeeperHook.", exc)
        return NoOpGatekeeperHook()


_SEVERITY = {
    "PASS_AUTO": 0,
    "CLARIFY": 1,
    "REQUIRE_HITL": 2,
    "BLOCK_ANOMALY": 3,
}


def merge_guardrail_eval_and_gatekeeper(
    eval_res: GuardrailEvaluation,
    gk_res: GatekeeperResult | None,
    *,
    source_type: SourceType,
) -> tuple[Decision, float, list[str], float | None]:
    """
    Hợp nhất bảo thủ giữa kết quả Hard Guardrails (`GuardrailEvaluation`) và ONNX Gatekeeper
    TRƯỚC KHI ghi bản ghi vào SQLite / trừ tiền:
    - Hard Veto Blacklist luôn thắng tuyệt đối (`BLOCK_ANOMALY`, `risk_score=1.0`).
    - Gatekeeper KHÔNG BAO GIỜ hạ cấp quyết định cứng (`OCR_ALWAYS_HITL`, NHNN, trust/limit).
    - Gatekeeper có quyền nâng cấp lên `REQUIRE_HITL` hoặc `BLOCK_ANOMALY` kèm XAI.
    - Nếu Gatekeeper trả `CLARIFY` trên bản nháp đã đủ tham số -> nâng lên `REQUIRE_HITL`
      để giữ `draft_transactions.status = 'DRAFT'` hợp lệ.
    """
    if gk_res is None:
        return (
            eval_res.decision,
            float(eval_res.risk_score),
            list(eval_res.xai_reasons),
            None,
        )

    latency_ms = round(max(0.0, float(gk_res.latency_ms)), 3)
    merged_reasons = list(dict.fromkeys([*eval_res.xai_reasons, *gk_res.xai_reasons]))

    if eval_res.blocked_by_blacklist:
        return ("BLOCK_ANOMALY", 1.0, merged_reasons, latency_ms)

    hard_sev = _SEVERITY.get(eval_res.decision, 2)
    gk_sev = _SEVERITY.get(gk_res.decision, 0)
    final_decision: Decision = (
        gk_res.decision if gk_sev > hard_sev else eval_res.decision
    )
    if source_type == "OCR_RECEIPT" and final_decision == "PASS_AUTO":
        final_decision = "REQUIRE_HITL"
    if final_decision == "CLARIFY":
        final_decision = "REQUIRE_HITL"

    merged_risk = min(
        1.0, max(0.0, max(float(eval_res.risk_score), float(gk_res.risk_score)))
    )
    return (final_decision, merged_risk, merged_reasons, latency_ms)


def merge_guardrail_and_gatekeeper(
    hard_resp: ChatResponse,
    gk_res: GatekeeperResult | None,
    *,
    is_ocr: bool,
    blocked_by_blacklist: bool,
) -> ChatResponse:
    """
    Hợp nhất bảo thủ trên object `ChatResponse` (giữ tương thích ngược cho caller ngoài).
    """
    if gk_res is None:
        return hard_resp
    latency_ms = round(max(0.0, float(gk_res.latency_ms)), 3)
    if blocked_by_blacklist:
        return hard_resp.model_copy(update={"gatekeeper_latency_ms": latency_ms})

    merged_reasons = list(dict.fromkeys([*hard_resp.xai_reasons, *gk_res.xai_reasons]))
    merged_risk = max(float(hard_resp.risk_score), float(gk_res.risk_score))

    hard_sev = _SEVERITY.get(hard_resp.decision, 2)
    gk_sev = _SEVERITY.get(gk_res.decision, 0)
    final_decision: Decision = (
        gk_res.decision if gk_sev > hard_sev else hard_resp.decision
    )
    if is_ocr and final_decision == "PASS_AUTO":
        final_decision = "REQUIRE_HITL"
    if final_decision == "CLARIFY":
        final_decision = "REQUIRE_HITL"

    draft = hard_resp.draft
    if draft is not None and final_decision == "BLOCK_ANOMALY":
        draft = draft.model_copy(update={"status": "BLOCKED"})

    return hard_resp.model_copy(
        update={
            "decision": final_decision,
            "risk_score": min(1.0, max(0.0, merged_risk)),
            "xai_reasons": merged_reasons,
            "draft": draft,
            "gatekeeper_latency_ms": latency_ms,
        }
    )
