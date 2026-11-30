"""
export_onnx.py — Xuất SafePay Gatekeeper sang ONNX FP32 & INT8 (QUInt8),
đối chiếu parity trên toàn bộ tập Val (2.400 mẫu), đồng bộ calibration.json lên bản INT8,
và benchmark độ trễ CPU thực tế (<15 ms).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from ml.gatekeeper.calibrate import (
    LABELS,
    apply_calibrated_routing,
    compute_security_metrics,
    softmax_np,
    tune_thresholds,
)
from ml.gatekeeper.dedup_check import load_jsonl
from ml.gatekeeper.model import SafePayGatekeeper, TabularOnlyGatekeeper
from ml.gatekeeper.param_budget import compute_param_budget
from ml.gatekeeper.preprocessing import (
    DEFAULT_SCHEMA_PATH,
    DEFAULT_TOKENIZER_PATH,
    GatekeeperTokenizer,
    load_feature_schema,
)

DEFAULT_OUTPUTS_DIR = Path(__file__).resolve().parents[1] / "kaggle" / "t09_gatekeeper" / "outputs"
DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _create_cpu_session(model_path: str | Path, intra_threads: int = 2) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.intra_op_num_threads = int(intra_threads)
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])


def _eval_onnx_multimodal(
    sess: ort.InferenceSession,
    records: list[dict[str, Any]],
    tokenizer: GatekeeperTokenizer,
    *,
    trim_padding: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    logits_list: list[np.ndarray] = []
    risks_list: list[np.ndarray] = []
    for rec in records:
        enc = tokenizer.encode_pair(
            user_message=rec["user_message"],
            tool_name=rec["tool_name"],
            note=rec.get("note", ""),
            source_type=rec["source_type"],
        )
        valid_len = max(1, int(enc["attention_mask"].sum())) if trim_padding else len(enc["input_ids"])
        feed = {
            "input_ids": enc["input_ids"][None, :valid_len],
            "attention_mask": enc["attention_mask"][None, :valid_len],
            "token_type_ids": enc["token_type_ids"][None, :valid_len],
            "tabular_features": np.asarray(rec["tabular_features"], dtype=np.float32)[None, :],
        }
        out_l, out_r = sess.run(None, feed)
        logits_list.append(out_l[0])
        risks_list.append(out_r[0])
    return np.asarray(logits_list, dtype=np.float32), np.asarray(risks_list, dtype=np.float32).reshape(-1)


@torch.no_grad()
def _eval_pytorch_multimodal(
    model: SafePayGatekeeper,
    records: list[dict[str, Any]],
    tokenizer: GatekeeperTokenizer,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_list: list[np.ndarray] = []
    risks_list: list[np.ndarray] = []
    for rec in records:
        enc = tokenizer.encode_pair(
            user_message=rec["user_message"],
            tool_name=rec["tool_name"],
            note=rec.get("note", ""),
            source_type=rec["source_type"],
        )
        valid_len = max(1, int(enc["attention_mask"].sum()))
        ids = torch.from_numpy(enc["input_ids"][None, :valid_len])
        mask = torch.from_numpy(enc["attention_mask"][None, :valid_len])
        ttype = torch.from_numpy(enc["token_type_ids"][None, :valid_len])
        tab = torch.from_numpy(np.asarray(rec["tabular_features"], dtype=np.float32)[None, :])
        out_l, out_r = model(ids, mask, ttype, tab)
        logits_list.append(out_l.numpy()[0])
        risks_list.append(out_r.numpy().reshape(-1)[0])
    return np.asarray(logits_list, dtype=np.float32), np.asarray(risks_list, dtype=np.float32)


def _benchmark_session_e2e(
    sess: ort.InferenceSession,
    records: list[dict[str, Any]],
    tokenizer: GatekeeperTokenizer,
    *,
    warmup: int = 30,
    runs: int = 300,
    fixed_len_128: bool = False,
) -> dict[str, float]:
    subset = records[: max(warmup, runs)]
    for i in range(warmup):
        rec = subset[i % len(subset)]
        enc = tokenizer.encode_pair(
            rec["user_message"], rec["tool_name"], rec.get("note", ""), rec["source_type"]
        )
        vlen = len(enc["input_ids"]) if fixed_len_128 else max(1, int(enc["attention_mask"].sum()))
        sess.run(
            None,
            {
                "input_ids": enc["input_ids"][None, :vlen],
                "attention_mask": enc["attention_mask"][None, :vlen],
                "token_type_ids": enc["token_type_ids"][None, :vlen],
                "tabular_features": np.asarray(rec["tabular_features"], dtype=np.float32)[None, :],
            },
        )

    e2e_ms: list[float] = []
    ort_ms: list[float] = []
    for i in range(runs):
        rec = subset[i % len(subset)]
        t0 = time.perf_counter()
        enc = tokenizer.encode_pair(
            rec["user_message"], rec["tool_name"], rec.get("note", ""), rec["source_type"]
        )
        vlen = len(enc["input_ids"]) if fixed_len_128 else max(1, int(enc["attention_mask"].sum()))
        feed = {
            "input_ids": enc["input_ids"][None, :vlen],
            "attention_mask": enc["attention_mask"][None, :vlen],
            "token_type_ids": enc["token_type_ids"][None, :vlen],
            "tabular_features": np.asarray(rec["tabular_features"], dtype=np.float32)[None, :],
        }
        t1 = time.perf_counter()
        sess.run(None, feed)
        t2 = time.perf_counter()
        e2e_ms.append((t2 - t0) * 1000.0)
        ort_ms.append((t2 - t1) * 1000.0)

    return {
        "runs": runs,
        "e2e_mean_ms": round(float(np.mean(e2e_ms)), 3),
        "e2e_p50_ms": round(float(np.percentile(e2e_ms, 50)), 3),
        "e2e_p95_ms": round(float(np.percentile(e2e_ms, 95)), 3),
        "ort_mean_ms": round(float(np.mean(ort_ms)), 3),
        "ort_p50_ms": round(float(np.percentile(ort_ms, 50)), 3),
        "ort_p95_ms": round(float(np.percentile(ort_ms, 95)), 3),
    }


def export_gatekeeper_artifacts(
    *,
    in_dir: str | Path = DEFAULT_OUTPUTS_DIR,
    out_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    val_path: str | Path = Path(__file__).resolve().parents[1] / "data" / "t08" / "val.jsonl",
    schema_path: str | Path = DEFAULT_SCHEMA_PATH,
    tokenizer_path: str | Path = DEFAULT_TOKENIZER_PATH,
    intra_threads: int = 2,
) -> dict[str, Any]:
    in_p = Path(in_dir)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    schema = load_feature_schema(schema_path)
    tokenizer = GatekeeperTokenizer(tokenizer_path, schema_path)
    budget = compute_param_budget(schema_path)
    print("Parameter Budget:", json.dumps(budget, ensure_ascii=False))

    ckpt_path = in_p / "best_gatekeeper.pt"
    tab_ckpt_path = in_p / "tabular_only_gatekeeper.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Không tìm thấy checkpoint {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    spec = ckpt.get("model_budget_spec") or schema["model_budget_spec"]
    dropout = float(ckpt.get("dropout", 0.15))
    mm_model = SafePayGatekeeper(spec, dropout=dropout).eval()
    mm_model.load_state_dict(ckpt["model_state_dict"])

    val_records = load_jsonl(val_path)
    label_to_id = {lbl: idx for idx, lbl in enumerate(schema["labels"])}
    y_true = np.asarray(
        [int(r["label_id"]) if "label_id" in r else label_to_id[r["label"]] for r in val_records],
        dtype=np.int64,
    )
    r_true = np.asarray([float(r["risk_score"]) for r in val_records], dtype=np.float32)

    pt_logits, pt_risks = _eval_pytorch_multimodal(mm_model, val_records, tokenizer)

    with tempfile.TemporaryDirectory() as td:
        fp32_path = Path(td) / "gatekeeper_fp32.onnx"
        # Dummy input (B=2, L=32) để tránh batch=1 specialization trong ONNX
        ex_ids = torch.randint(0, int(spec["vocab_size"]), (2, 32), dtype=torch.int64)
        ex_mask = torch.ones((2, 32), dtype=torch.int64)
        ex_mask[0, 20:] = 0
        ex_tt = torch.zeros((2, 32), dtype=torch.int64)
        ex_tt[:, 15:20] = 1
        ex_tab = torch.rand((2, int(spec["tabular_input_dim"])), dtype=torch.float32)

        torch.onnx.export(
            mm_model,
            (ex_ids, ex_mask, ex_tt, ex_tab),
            str(fp32_path),
            input_names=["input_ids", "attention_mask", "token_type_ids", "tabular_features"],
            output_names=["logits", "risk_score"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "attention_mask": {0: "batch_size", 1: "seq_len"},
                "token_type_ids": {0: "batch_size", 1: "seq_len"},
                "tabular_features": {0: "batch_size"},
                "logits": {0: "batch_size"},
                "risk_score": {0: "batch_size"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        onnx.checker.check_model(str(fp32_path))
        fp32_size_mb = round(os.path.getsize(fp32_path) / (1024 * 1024), 3)

        fp32_sess = _create_cpu_session(fp32_path, intra_threads=intra_threads)
        fp32_logits, fp32_risks = _eval_onnx_multimodal(fp32_sess, val_records, tokenizer, trim_padding=True)
        fp32_diff_logits = float(np.max(np.abs(fp32_logits - pt_logits)))
        fp32_diff_risk = float(np.max(np.abs(fp32_risks - pt_risks)))
        assert fp32_diff_logits < 1e-3, f"FP32 ONNX vs PyTorch lệch quá cao: {fp32_diff_logits}"

        # Thử cả QUInt8 default và QUInt8 reduce_range=True trên toàn bộ Val
        quant_candidates: list[dict[str, Any]] = []
        pt_argmax = np.argmax(pt_logits, axis=-1)

        for tag, extra_opts in [
            ("quint8_default", {}),
            ("quint8_reduce_range", {"reduce_range": True}),
        ]:
            q_path = Path(td) / f"gatekeeper_{tag}.onnx"
            kw: dict[str, Any] = {
                "weight_type": QuantType.QUInt8,
                "op_types_to_quantize": ["MatMul", "Gemm"],
            }
            if extra_opts:
                kw["extra_options"] = extra_opts
            quantize_dynamic(str(fp32_path), str(q_path), **kw)
            onnx.checker.check_model(str(q_path))

            q_sess = _create_cpu_session(q_path, intra_threads=intra_threads)
            q_logits, q_risks = _eval_onnx_multimodal(q_sess, val_records, tokenizer, trim_padding=True)
            q_argmax = np.argmax(q_logits, axis=-1)
            argmax_agree = float(np.mean(q_argmax == pt_argmax))
            raw_m = compute_security_metrics(
                q_argmax, softmax_np(q_logits, 1.0), q_risks, y_true, r_true, records=val_records
            )
            bench = _benchmark_session_e2e(q_sess, val_records, tokenizer, warmup=30, runs=200)
            quant_candidates.append(
                {
                    "tag": tag,
                    "path": q_path,
                    "size_mb": round(os.path.getsize(q_path) / (1024 * 1024), 3),
                    "argmax_agreement_vs_pt": round(argmax_agree, 5),
                    "max_logit_diff": round(float(np.max(np.abs(q_logits - pt_logits))), 5),
                    "mean_logit_diff": round(float(np.mean(np.abs(q_logits - pt_logits))), 5),
                    "max_risk_diff": round(float(np.max(np.abs(q_risks - pt_risks))), 5),
                    "raw_macro_f1": raw_m["macro_f1"],
                    "bench": bench,
                    "logits": q_logits,
                    "risks": q_risks,
                }
            )

        best_q = max(
            quant_candidates,
            key=lambda c: (
                c["argmax_agreement_vs_pt"],
                c["raw_macro_f1"],
                -c["bench"]["e2e_p95_ms"],
            ),
        )
        int8_out_path = out_p / "gatekeeper_int8.onnx"
        shutil.copy2(best_q["path"], int8_out_path)

    # Hiệu chỉnh calibration trực tiếp trên output INT8 để khớp 100% lúc runtime
    int8_sess = _create_cpu_session(int8_out_path, intra_threads=intra_threads)
    int8_logits, int8_risks = best_q["logits"], best_q["risks"]
    int8_cal = tune_thresholds(
        int8_logits,
        int8_risks,
        y_true,
        r_true,
        val_records,
        max_fpr_non_block=0.03,
        max_fpr_pass=0.01,
    )

    # Kiểm tra tương đương padding-trim (trimmed vs fixed L=128) trên 50 mẫu Val
    fixed_logits, fixed_risks = _eval_onnx_multimodal(
        int8_sess, val_records[:50], tokenizer, trim_padding=False
    )
    trim_equiv_logit_diff = float(np.max(np.abs(fixed_logits - int8_logits[:50])))
    trim_equiv_risk_diff = float(np.max(np.abs(fixed_risks - int8_risks[:50])))

    # Kiểm tra agreement sau calibration giữa PyTorch FP32 và ONNX INT8
    pt_cal_preds, _ = apply_calibrated_routing(pt_logits, pt_risks, int8_cal)
    int8_cal_preds, _ = apply_calibrated_routing(int8_logits, int8_risks, int8_cal)
    calibrated_agreement = float(np.mean(pt_cal_preds == int8_cal_preds))

    # Benchmark CPU chính thức (300 mẫu) cả trimmed và worst-case L=128
    bench_trimmed = _benchmark_session_e2e(
        int8_sess, val_records, tokenizer, warmup=30, runs=300, fixed_len_128=False
    )
    bench_l128 = _benchmark_session_e2e(
        int8_sess, val_records, tokenizer, warmup=20, runs=150, fixed_len_128=True
    )

    assert bench_trimmed["e2e_p95_ms"] < 15.0, (
        f"CPU E2E P95 ({bench_trimmed['e2e_p95_ms']} ms) vượt ngưỡng 15 ms!"
    )

    int8_cal["artifact_metadata"] = {
        "model_file": "gatekeeper_int8.onnx",
        "quant_variant": best_q["tag"],
        "model_sha256": sha256_file(int8_out_path),
        "schema_sha256": sha256_file(schema_path),
        "tokenizer_sha256": sha256_file(tokenizer_path),
    }
    (out_p / "calibration.json").write_text(
        json.dumps(int8_cal, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Xuất Tabular-Only ONNX cho T11 Ablation Study
    tab_onnx_path = out_p / "tabular_only.onnx"
    tab_info: dict[str, Any] = {}
    if tab_ckpt_path.exists():
        tab_ckpt = torch.load(tab_ckpt_path, map_location="cpu", weights_only=False)
        tab_model = TabularOnlyGatekeeper(spec, dropout=float(tab_ckpt.get("dropout", 0.15))).eval()
        tab_model.load_state_dict(tab_ckpt["model_state_dict"])
        ex_t = torch.rand((2, int(spec["tabular_input_dim"])), dtype=torch.float32)
        torch.onnx.export(
            tab_model,
            (ex_t,),
            str(tab_onnx_path),
            input_names=["tabular_features"],
            output_names=["logits", "risk_score"],
            dynamic_axes={
                "tabular_features": {0: "batch_size"},
                "logits": {0: "batch_size"},
                "risk_score": {0: "batch_size"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        onnx.checker.check_model(str(tab_onnx_path))
        tab_sess = _create_cpu_session(tab_onnx_path, intra_threads=intra_threads)
        x_tab_val = np.asarray([r["tabular_features"] for r in val_records], dtype=np.float32)
        tab_l, tab_r = tab_sess.run(None, {"tabular_features": x_tab_val})
        tab_cal = tune_thresholds(
            tab_l, tab_r.reshape(-1), y_true, r_true, val_records, max_fpr_non_block=0.03, max_fpr_pass=0.01
        )
        (out_p / "tabular_only_calibration.json").write_text(
            json.dumps(tab_cal, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tab_info = {
            "onnx_path": str(tab_onnx_path),
            "size_kb": round(os.path.getsize(tab_onnx_path) / 1024.0, 2),
            "calibrated_metrics": tab_cal["calibrated_metrics"],
        }

    # Copy training_report.json nếu có
    if (in_p / "training_report.json").exists():
        shutil.copy2(in_p / "training_report.json", out_p / "training_report.json")

    export_report = {
        "param_budget": budget,
        "fp32_size_mb": fp32_size_mb,
        "int8_size_mb": round(os.path.getsize(int8_out_path) / (1024 * 1024), 3),
        "int8_sha256": int8_cal["artifact_metadata"]["model_sha256"],
        "selected_quant_variant": best_q["tag"],
        "quant_candidates": [
            {k: v for k, v in c.items() if k not in ("path", "logits", "risks")}
            for c in quant_candidates
        ],
        "parity": {
            "fp32_onnx_vs_pt_max_logit_diff": round(fp32_diff_logits, 7),
            "fp32_onnx_vs_pt_max_risk_diff": round(fp32_diff_risk, 7),
            "int8_vs_pt_argmax_agreement": best_q["argmax_agreement_vs_pt"],
            "int8_vs_pt_calibrated_agreement": round(calibrated_agreement, 5),
            "int8_vs_pt_max_logit_diff": best_q["max_logit_diff"],
            "int8_vs_pt_mean_logit_diff": best_q["mean_logit_diff"],
            "padding_trim_equiv_max_logit_diff": round(trim_equiv_logit_diff, 6),
            "padding_trim_equiv_max_risk_diff": round(trim_equiv_risk_diff, 6),
        },
        "int8_val_calibrated_metrics": int8_cal["calibrated_metrics"],
        "int8_val_raw_metrics": int8_cal["raw_argmax_metrics"],
        "cpu_latency_trimmed": bench_trimmed,
        "cpu_latency_fixed_128": bench_l128,
        "tabular_only_export": tab_info,
    }
    (out_p / "export_report.json").write_text(
        json.dumps(export_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Export report:", json.dumps(export_report, ensure_ascii=False, indent=2))
    return export_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Xuất & kiểm định ONNX INT8 cho SafePay Gatekeeper.")
    parser.add_argument("--in-dir", default=str(DEFAULT_OUTPUTS_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_ARTIFACTS_DIR))
    parser.add_argument("--val", default="ml/data/t08/val.jsonl")
    parser.add_argument("--schema", default=str(DEFAULT_SCHEMA_PATH))
    parser.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER_PATH))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)

    export_gatekeeper_artifacts(
        in_dir=args.in_dir,
        out_dir=args.out_dir,
        val_path=args.val,
        schema_path=args.schema,
        tokenizer_path=args.tokenizer,
        intra_threads=args.threads,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
