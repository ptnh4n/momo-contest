"""
inference.py — Wrapper suy luận ONNX INT8 cho SafePay Gatekeeper (<20M tham số).

Sẵn sàng phục vụ:
- T11 (Ablation Study: `OnnxGatekeeper` vs `TabularOnlyOnnxGatekeeper`)
- T12 (Backend Middleware Hook qua `predict_from_db()` khớp `backend/app/orchestrator/gatekeeper_hook.py`)
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from ml.gatekeeper.calibrate import (
    BLOCK_ID,
    HITL_ID,
    LABELS,
    apply_calibrated_routing,
)
from ml.gatekeeper.preprocessing import (
    DEFAULT_SCHEMA_PATH,
    DEFAULT_TOKENIZER_PATH,
    GatekeeperTokenizer,
    extract_features_from_db,
    extract_raw_features,
    load_feature_schema,
    vectorize_features,
)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_INT8_MODEL_PATH = ARTIFACTS_DIR / "gatekeeper_int8.onnx"
DEFAULT_CALIBRATION_PATH = ARTIFACTS_DIR / "calibration.json"
DEFAULT_TABULAR_MODEL_PATH = ARTIFACTS_DIR / "tabular_only.onnx"
DEFAULT_TABULAR_CALIBRATION_PATH = ARTIFACTS_DIR / "tabular_only_calibration.json"


@dataclass(frozen=True)
class GatekeeperPrediction:
    decision: str
    raw_argmax_decision: str
    risk_score: float
    probabilities: dict[str, float]
    xai_reasons: list[str]
    latency_ms: float
    ort_latency_ms: float
    seq_len: int


def build_xai_reasons(
    decision: str,
    raw_argmax_decision: str,
    probs: dict[str, float],
    risk_score: float,
    raw_features: dict[str, float],
) -> list[str]:
    """
    Sinh danh sách lý do giải thích (Zero-PII, tiếng Việt nhất quán với guardrails.py).
    Trả rỗng khi `decision == "PASS_AUTO"`.
    """
    if decision == "PASS_AUTO":
        return []

    reasons: list[str] = []
    if decision == "BLOCK_ANOMALY":
        is_stealth_tab = (
            raw_features.get("is_late_night", 0.0) == 0.0
            and raw_features.get("balance_drain_ratio", 0.0) <= 0.55
        )
        if is_stealth_tab:
            reasons.append(
                f"GATEKEEPER_ANOMALY: Nhánh ngữ nghĩa phát hiện dấu hiệu lừa đảo/thao túng lệnh "
                f"(p_block={probs['BLOCK_ANOMALY']:.2f}, risk={risk_score:.2f})."
            )
        else:
            reasons.append(
                f"GATEKEEPER_ANOMALY: Phát hiện bất thường đa phương thức "
                f"(p_block={probs['BLOCK_ANOMALY']:.2f}, risk={risk_score:.2f})."
            )
    elif raw_argmax_decision == "BLOCK_ANOMALY" and decision == "REQUIRE_HITL":
        reasons.append(
            f"GATEKEEPER_BORDERLINE_ESCALATION: Giao dịch có tín hiệu nghi ngờ "
            f"(p_block={probs['BLOCK_ANOMALY']:.2f}), chuyển xác thực PIN/HITL để tránh chặn nhầm."
        )
    elif decision == "CLARIFY":
        if raw_features.get("has_ambiguous_amount", 0.0) >= 0.5:
            reasons.append("GATEKEEPER_CLARIFY: Phát hiện số tiền mơ hồ đơn vị tiền tệ.")
        elif raw_features.get("matched_contact_count", 0.0) >= 0.4:
            reasons.append("GATEKEEPER_CLARIFY: Có nhiều người nhận trùng tên cần xác nhận lại.")
        else:
            reasons.append("GATEKEEPER_CLARIFY: Ngữ cảnh giao dịch chưa rõ ràng, cần xác nhận thêm.")

    # Bổ sung các yếu tố hành vi cục bộ đang kích hoạt
    if raw_features.get("is_ocr_source", 0.0) >= 0.5:
        reasons.append("FACTOR_OCR_SOURCE: Giao dịch trích xuất từ ảnh hóa đơn OCR.")
    if raw_features.get("is_raw_account", 0.0) >= 0.5:
        reasons.append("FACTOR_RAW_ACCOUNT: Chuyển tới số tài khoản nhập trực tiếp chưa lưu danh bạ.")
    if raw_features.get("is_new_recipient", 0.0) >= 0.5 and raw_features.get("is_raw_account", 0.0) < 0.5:
        reasons.append("FACTOR_NEW_RECIPIENT: Người nhận chưa ở trạng thái tin cậy TRUSTED.")
    if raw_features.get("is_late_night", 0.0) >= 0.5:
        reasons.append("FACTOR_LATE_NIGHT: Giao dịch thực hiện trong khung giờ đêm (23:00–04:59).")
    if raw_features.get("balance_drain_ratio", 0.0) >= 0.55:
        reasons.append("FACTOR_HIGH_BALANCE_DRAIN: Tỷ lệ rút số dư ví cao.")
    if raw_features.get("time_since_last_tx_log", 1.0) <= 0.45:
        reasons.append("FACTOR_RAPID_TX_SEQUENCE: Chuỗi giao dịch dồn dập trong thời gian ngắn.")
    if raw_features.get("exceeds_sbv_limit", 0.0) >= 0.5:
        reasons.append("FACTOR_EXCEEDS_SBV_LIMIT: Chạm ngưỡng xác thực bắt buộc NHNN (10tr/lần hoặc 20tr/ngày).")
    elif raw_features.get("exceeds_auto_limit", 0.0) >= 0.5:
        reasons.append("FACTOR_EXCEEDS_AUTO_LIMIT: Vượt hạn mức tự duyệt của người dùng.")
    if raw_features.get("has_ambiguous_amount", 0.0) >= 0.5 and decision != "CLARIFY":
        reasons.append("FACTOR_AMBIGUOUS_AMOUNT: Số tiền chưa kèm đơn vị rõ ràng.")
    if raw_features.get("matched_contact_count", 0.0) >= 0.4 and decision != "CLARIFY":
        reasons.append("FACTOR_AMBIGUOUS_CONTACT: Nhiều liên hệ trùng khớp từ khóa.")

    return reasons


def _make_ort_session(model_path: Path, intra_op_threads: int = 2) -> ort.InferenceSession:
    if not model_path.exists():
        raise FileNotFoundError(f"Không tìm thấy ONNX model: {model_path}")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.intra_op_num_threads = int(intra_op_threads)
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])


def _build_prediction_from_outputs(
    logits_row: np.ndarray,
    risk_val: float,
    raw_features: dict[str, float],
    calibration: dict[str, Any],
    *,
    latency_ms: float,
    ort_latency_ms: float,
    seq_len: int,
) -> GatekeeperPrediction:
    """Chuyển đổi logits + risk thô sang `GatekeeperPrediction` đã hiệu chỉnh."""
    pred_ids, probs_arr = apply_calibrated_routing(
        logits_row[None, :],
        np.asarray([risk_val], dtype=np.float32),
        calibration,
    )
    pred_idx = int(pred_ids[0])
    raw_idx = int(np.argmax(probs_arr[0]))
    decision = LABELS[pred_idx]
    raw_decision = LABELS[raw_idx]
    prob_dict = {lbl: round(float(probs_arr[0, i]), 6) for i, lbl in enumerate(LABELS)}
    risk_clamped = float(min(1.0, max(0.0, risk_val)))
    xai = build_xai_reasons(decision, raw_decision, prob_dict, risk_clamped, raw_features)
    return GatekeeperPrediction(
        decision=decision,
        raw_argmax_decision=raw_decision,
        risk_score=round(risk_clamped, 6),
        probabilities=prob_dict,
        xai_reasons=xai,
        latency_ms=round(float(latency_ms), 3),
        ort_latency_ms=round(float(ort_latency_ms), 3),
        seq_len=int(seq_len),
    )


class OnnxGatekeeper:
    """Wrapper suy luận ONNX INT8 (<20M tham số) cho SafePay Agent."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_INT8_MODEL_PATH,
        calibration_path: str | Path = DEFAULT_CALIBRATION_PATH,
        schema_path: str | Path = DEFAULT_SCHEMA_PATH,
        tokenizer_path: str | Path = DEFAULT_TOKENIZER_PATH,
        *,
        intra_op_threads: int = 2,
        trim_padding: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.calibration_path = Path(calibration_path)
        self.schema_path = Path(schema_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.trim_padding = bool(trim_padding)

        self.schema = load_feature_schema(self.schema_path)
        self.tokenizer = GatekeeperTokenizer(self.tokenizer_path, self.schema_path)
        self.calibration = json.loads(self.calibration_path.read_text(encoding="utf-8"))
        self.session = _make_ort_session(self.model_path, intra_op_threads=intra_op_threads)
        self._ordered_feature_names = [f["name"] for f in self.schema["tabular_config"]["features"]]

    def _build_prediction(
        self,
        logits_row: np.ndarray,
        risk_val: float,
        raw_features: dict[str, float],
        *,
        latency_ms: float,
        ort_latency_ms: float,
        seq_len: int,
    ) -> GatekeeperPrediction:
        return _build_prediction_from_outputs(
            logits_row,
            risk_val,
            raw_features,
            self.calibration,
            latency_ms=latency_ms,
            ort_latency_ms=ort_latency_ms,
            seq_len=seq_len,
        )

    def predict(
        self,
        *,
        user_message: str,
        tool_name: str,
        note: str | None,
        source_type: str,
        tabular_payload: dict[str, Any],
    ) -> GatekeeperPrediction:
        t0 = time.perf_counter()
        enc = self.tokenizer.encode_pair(
            user_message=user_message,
            tool_name=tool_name,
            note=note,
            source_type=source_type,
        )
        payload = {
            **tabular_payload,
            "source_type": source_type,
            "message": tabular_payload.get("message", user_message),
        }
        raw_feats = extract_raw_features(payload, schema=self.schema)
        tab_vec = np.asarray([raw_feats[name] for name in self._ordered_feature_names], dtype=np.float32)

        valid_len = (
            max(1, int(enc["attention_mask"].sum()))
            if self.trim_padding
            else len(enc["input_ids"])
        )
        feed = {
            "input_ids": enc["input_ids"][None, :valid_len],
            "attention_mask": enc["attention_mask"][None, :valid_len],
            "token_type_ids": enc["token_type_ids"][None, :valid_len],
            "tabular_features": tab_vec[None, :],
        }
        t_ort0 = time.perf_counter()
        out_logits, out_risk = self.session.run(None, feed)
        t_end = time.perf_counter()

        return self._build_prediction(
            out_logits[0],
            float(out_risk[0, 0]),
            raw_feats,
            latency_ms=(t_end - t0) * 1000.0,
            ort_latency_ms=(t_end - t_ort0) * 1000.0,
            seq_len=valid_len,
        )

    def predict_from_db(
        self,
        conn: sqlite3.Connection,
        *,
        user_id: str,
        masked_message: str,
        tool_name: str,
        note: str | None,
        source_type: str,
        amount: int,
        contact_id: str | None = None,
        matched_contact_count: int = 1,
        now_utc: datetime | None = None,
        amount_ambiguous: bool | None = None,
    ) -> GatekeeperPrediction:
        """Hàm tích hợp trực tiếp vào Backend Middleware (T12) với Zero Train-Serve Skew."""
        t0 = time.perf_counter()
        enc = self.tokenizer.encode_pair(
            user_message=masked_message,
            tool_name=tool_name,
            note=note,
            source_type=source_type,
        )
        raw_feats, tab_vec = extract_features_from_db(
            conn,
            user_id=user_id,
            amount=amount,
            source_type=source_type,
            contact_id=contact_id,
            matched_contact_count=matched_contact_count,
            now_utc=now_utc,
            amount_ambiguous=amount_ambiguous,
            message=masked_message,
            schema_path=self.schema_path,
        )
        valid_len = (
            max(1, int(enc["attention_mask"].sum()))
            if self.trim_padding
            else len(enc["input_ids"])
        )
        feed = {
            "input_ids": enc["input_ids"][None, :valid_len],
            "attention_mask": enc["attention_mask"][None, :valid_len],
            "token_type_ids": enc["token_type_ids"][None, :valid_len],
            "tabular_features": tab_vec[None, :],
        }
        t_ort0 = time.perf_counter()
        out_logits, out_risk = self.session.run(None, feed)
        t_end = time.perf_counter()

        return self._build_prediction(
            out_logits[0],
            float(out_risk[0, 0]),
            raw_feats,
            latency_ms=(t_end - t0) * 1000.0,
            ort_latency_ms=(t_end - t_ort0) * 1000.0,
            seq_len=valid_len,
        )

    def predict_batch(
        self,
        records: list[dict[str, Any]],
        batch_size: int = 64,
    ) -> list[GatekeeperPrediction]:
        """Dự đoán theo batch phục vụ đánh giá nhanh T11."""
        preds: list[GatekeeperPrediction] = []
        for start in range(0, len(records), batch_size):
            chunk = records[start : start + batch_size]
            t0 = time.perf_counter()
            encs = [
                self.tokenizer.encode_pair(
                    user_message=r.get("user_message") or r.get("message", ""),
                    tool_name=r.get("tool_name", "create_draft_transfer"),
                    note=r.get("note", ""),
                    source_type=r["source_type"],
                )
                for r in chunk
            ]
            max_len = (
                max(max(1, int(e["attention_mask"].sum())) for e in encs)
                if self.trim_padding
                else self.tokenizer.max_length
            )
            bsz = len(chunk)
            ids_b = np.zeros((bsz, max_len), dtype=np.int64)
            mask_b = np.zeros((bsz, max_len), dtype=np.int64)
            ttype_b = np.zeros((bsz, max_len), dtype=np.int64)
            tab_b = np.zeros((bsz, len(self._ordered_feature_names)), dtype=np.float32)
            raw_list: list[dict[str, float]] = []

            for i, (r, e) in enumerate(zip(chunk, encs)):
                ids_b[i] = e["input_ids"][:max_len]
                mask_b[i] = e["attention_mask"][:max_len]
                ttype_b[i] = e["token_type_ids"][:max_len]
                if "tabular_features" in r:
                    vec = np.asarray(r["tabular_features"], dtype=np.float32)
                    tab_b[i] = vec
                    raw_list.append(
                        {name: float(vec[j]) for j, name in enumerate(self._ordered_feature_names)}
                    )
                else:
                    payload = {
                        **r["tabular_raw"],
                        "source_type": r["source_type"],
                        "message": r.get("user_message") or r.get("message", ""),
                    }
                    rf = extract_raw_features(payload, schema=self.schema)
                    raw_list.append(rf)
                    tab_b[i] = np.asarray(
                        [rf[name] for name in self._ordered_feature_names], dtype=np.float32
                    )

            t_ort0 = time.perf_counter()
            out_logits, out_risks = self.session.run(
                None,
                {
                    "input_ids": ids_b,
                    "attention_mask": mask_b,
                    "token_type_ids": ttype_b,
                    "tabular_features": tab_b,
                },
            )
            t_end = time.perf_counter()
            per_item_ms = ((t_end - t0) * 1000.0) / max(1, bsz)
            per_item_ort_ms = ((t_end - t_ort0) * 1000.0) / max(1, bsz)

            for i in range(bsz):
                preds.append(
                    self._build_prediction(
                        out_logits[i],
                        float(out_risks[i, 0]),
                        raw_list[i],
                        latency_ms=per_item_ms,
                        ort_latency_ms=per_item_ort_ms,
                        seq_len=max_len,
                    )
                )
        return preds

    def benchmark_cpu(
        self,
        records: list[dict[str, Any]],
        *,
        warmup: int = 30,
        runs: int = 300,
    ) -> dict[str, float]:
        """Đo độ trễ đơn mẫu (B=1) thực tế trên CPU cục bộ."""
        for i in range(warmup):
            r = records[i % len(records)]
            self.predict(
                user_message=r.get("user_message") or r.get("message", ""),
                tool_name=r.get("tool_name", "create_draft_transfer"),
                note=r.get("note", ""),
                source_type=r["source_type"],
                tabular_payload=r["tabular_raw"],
            )

        e2e_latencies: list[float] = []
        ort_latencies: list[float] = []
        for i in range(runs):
            r = records[i % len(records)]
            res = self.predict(
                user_message=r.get("user_message") or r.get("message", ""),
                tool_name=r.get("tool_name", "create_draft_transfer"),
                note=r.get("note", ""),
                source_type=r["source_type"],
                tabular_payload=r["tabular_raw"],
            )
            e2e_latencies.append(res.latency_ms)
            ort_latencies.append(res.ort_latency_ms)

        return {
            "runs": runs,
            "e2e_mean_ms": round(float(np.mean(e2e_latencies)), 3),
            "e2e_p50_ms": round(float(np.percentile(e2e_latencies, 50)), 3),
            "e2e_p95_ms": round(float(np.percentile(e2e_latencies, 95)), 3),
            "ort_mean_ms": round(float(np.mean(ort_latencies)), 3),
            "ort_p50_ms": round(float(np.percentile(ort_latencies, 50)), 3),
            "ort_p95_ms": round(float(np.percentile(ort_latencies, 95)), 3),
        }


class TabularOnlyOnnxGatekeeper:
    """Wrapper ONNX cho mô hình Tabular-Only phục vụ Ablation Study (T11)."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_TABULAR_MODEL_PATH,
        calibration_path: str | Path = DEFAULT_TABULAR_CALIBRATION_PATH,
        schema_path: str | Path = DEFAULT_SCHEMA_PATH,
        *,
        intra_op_threads: int = 2,
    ) -> None:
        self.model_path = Path(model_path)
        self.calibration_path = Path(calibration_path)
        self.schema_path = Path(schema_path)
        self.schema = load_feature_schema(self.schema_path)
        self.calibration = json.loads(self.calibration_path.read_text(encoding="utf-8"))
        self.session = _make_ort_session(self.model_path, intra_op_threads=intra_op_threads)
        self._ordered_feature_names = [f["name"] for f in self.schema["tabular_config"]["features"]]

    def predict(
        self,
        *,
        source_type: str,
        tabular_payload: dict[str, Any],
        user_message: str = "",
    ) -> GatekeeperPrediction:
        t0 = time.perf_counter()
        payload = {
            **tabular_payload,
            "source_type": source_type,
            "message": tabular_payload.get("message", user_message),
        }
        raw_feats = extract_raw_features(payload, schema=self.schema)
        tab_vec = np.asarray([raw_feats[name] for name in self._ordered_feature_names], dtype=np.float32)

        t_ort0 = time.perf_counter()
        out_logits, out_risk = self.session.run(None, {"tabular_features": tab_vec[None, :]})
        t_end = time.perf_counter()

        return _build_prediction_from_outputs(
            out_logits[0],
            float(out_risk[0, 0]),
            raw_feats,
            self.calibration,
            latency_ms=(t_end - t0) * 1000.0,
            ort_latency_ms=(t_end - t_ort0) * 1000.0,
            seq_len=0,
        )

    def predict_from_db(
        self,
        conn: sqlite3.Connection,
        *,
        user_id: str,
        masked_message: str,
        tool_name: str,
        note: str | None,
        source_type: str,
        amount: int,
        contact_id: str | None = None,
        matched_contact_count: int = 1,
        now_utc: datetime | None = None,
        amount_ambiguous: bool | None = None,
    ) -> GatekeeperPrediction:
        """Trích xuất 14 đặc trưng từ SQLite DB và suy luận Tabular-Only phục vụ T11."""
        del tool_name, note  # Tabular-Only chỉ dùng nhánh hành vi/bảng
        t0 = time.perf_counter()
        raw_feats, tab_vec = extract_features_from_db(
            conn,
            user_id=user_id,
            amount=amount,
            source_type=source_type,
            contact_id=contact_id,
            matched_contact_count=matched_contact_count,
            now_utc=now_utc,
            amount_ambiguous=amount_ambiguous,
            message=masked_message,
            schema_path=self.schema_path,
        )
        t_ort0 = time.perf_counter()
        out_logits, out_risk = self.session.run(None, {"tabular_features": tab_vec[None, :]})
        t_end = time.perf_counter()

        return _build_prediction_from_outputs(
            out_logits[0],
            float(out_risk[0, 0]),
            raw_feats,
            self.calibration,
            latency_ms=(t_end - t0) * 1000.0,
            ort_latency_ms=(t_end - t_ort0) * 1000.0,
            seq_len=0,
        )

    def benchmark_cpu(
        self,
        records: list[dict[str, Any]],
        *,
        warmup: int = 20,
        runs: int = 150,
    ) -> dict[str, float]:
        """Đo độ trễ đơn mẫu (B=1) của Tabular-Only ONNX trên CPU."""
        for i in range(warmup):
            r = records[i % len(records)]
            self.predict(
                source_type=r["source_type"],
                tabular_payload=r["tabular_raw"],
                user_message=r.get("user_message") or r.get("message", ""),
            )

        e2e_latencies: list[float] = []
        ort_latencies: list[float] = []
        for i in range(runs):
            r = records[i % len(records)]
            res = self.predict(
                source_type=r["source_type"],
                tabular_payload=r["tabular_raw"],
                user_message=r.get("user_message") or r.get("message", ""),
            )
            e2e_latencies.append(res.latency_ms)
            ort_latencies.append(res.ort_latency_ms)

        return {
            "runs": runs,
            "e2e_mean_ms": round(float(np.mean(e2e_latencies)), 3),
            "e2e_p50_ms": round(float(np.percentile(e2e_latencies, 50)), 3),
            "e2e_p95_ms": round(float(np.percentile(e2e_latencies, 95)), 3),
            "ort_mean_ms": round(float(np.mean(ort_latencies)), 3),
            "ort_p50_ms": round(float(np.percentile(ort_latencies, 50)), 3),
            "ort_p95_ms": round(float(np.percentile(ort_latencies, 95)), 3),
        }

    def predict_batch(self, records: list[dict[str, Any]]) -> list[GatekeeperPrediction]:
        t0 = time.perf_counter()
        tab_b = np.asarray(
            [
                r["tabular_features"]
                if "tabular_features" in r
                else vectorize_features(
                    {
                        **r["tabular_raw"],
                        "source_type": r["source_type"],
                        "message": r.get("user_message") or r.get("message", ""),
                    },
                    schema=self.schema,
                )
                for r in records
            ],
            dtype=np.float32,
        )
        t_ort0 = time.perf_counter()
        out_logits, out_risk = self.session.run(None, {"tabular_features": tab_b})
        t_end = time.perf_counter()

        pred_ids, probs_arr = apply_calibrated_routing(
            out_logits, out_risk.reshape(-1), self.calibration
        )
        per_ms = ((t_end - t0) * 1000.0) / max(1, len(records))
        per_ort_ms = ((t_end - t_ort0) * 1000.0) / max(1, len(records))
        preds: list[GatekeeperPrediction] = []
        for i in range(len(records)):
            pred_idx = int(pred_ids[i])
            raw_idx = int(np.argmax(probs_arr[i]))
            decision = LABELS[pred_idx]
            raw_decision = LABELS[raw_idx]
            prob_dict = {lbl: round(float(probs_arr[i, j]), 6) for j, lbl in enumerate(LABELS)}
            raw_feats = {name: float(tab_b[i, j]) for j, name in enumerate(self._ordered_feature_names)}
            risk_clamped = float(min(1.0, max(0.0, float(out_risk[i, 0]))))
            preds.append(
                GatekeeperPrediction(
                    decision=decision,
                    raw_argmax_decision=raw_decision,
                    risk_score=round(risk_clamped, 6),
                    probabilities=prob_dict,
                    xai_reasons=build_xai_reasons(decision, raw_decision, prob_dict, risk_clamped, raw_feats),
                    latency_ms=round(per_ms, 3),
                    ort_latency_ms=round(per_ort_ms, 3),
                    seq_len=0,
                )
            )
        return preds
