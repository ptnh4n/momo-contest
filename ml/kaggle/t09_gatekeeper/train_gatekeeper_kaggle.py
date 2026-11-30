"""
train_gatekeeper_kaggle.py — Script huấn luyện T09 trên Kaggle T4 GPU.

Chạy 3 cấu hình Multimodal Gatekeeper + 1 Tabular-Only Baseline trên cùng tập T08 (13.600 train / 2.400 val),
hiệu chỉnh Temperature Scaling & ngưỡng giảm FPR, đánh giá nhánh Text (zero-tabular diagnostic),
và lưu checkpoint + báo cáo vào /kaggle/working/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch


def _locate_dataset_root() -> Path:
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for p in kaggle_input.rglob("train.jsonl"):
            if (p.parent / "val.jsonl").exists():
                return p.parent
    local_root = Path(__file__).resolve().parents[3]
    if (local_root / "ml" / "data" / "t08" / "train.jsonl").exists():
        return local_root
    raise FileNotFoundError("Không tìm thấy tập dữ liệu T08 (train.jsonl / val.jsonl).")


DATA_ROOT = _locate_dataset_root()
if str(DATA_ROOT) not in sys.path:
    sys.path.insert(0, str(DATA_ROOT))

from ml.gatekeeper.calibrate import tune_thresholds
from ml.gatekeeper.dedup_check import load_jsonl
from ml.gatekeeper.param_budget import compute_param_budget
from ml.gatekeeper.preprocessing import GatekeeperTokenizer, load_feature_schema
from ml.gatekeeper.train import (
    TrainConfig,
    evaluate_text_only_diagnostic,
    train_multimodal_gatekeeper,
    train_tabular_only_gatekeeper,
)


def _resolve_file(rel_candidates: list[str]) -> Path:
    for rel in rel_candidates:
        cand = DATA_ROOT / rel
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Không tìm thấy bất kỳ file nào trong {rel_candidates} tại {DATA_ROOT}")


def main() -> int:
    schema_path = _resolve_file(["feature_schema.json", "ml/gatekeeper/feature_schema.json"])
    tok_path = _resolve_file(["safepay_spm.model", "ml/gatekeeper/tokenizer/safepay_spm.model"])
    train_path = _resolve_file(["train.jsonl", "ml/data/t08/train.jsonl"])
    val_path = _resolve_file(["val.jsonl", "ml/data/t08/val.jsonl"])

    out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

    schema = load_feature_schema(schema_path)
    tokenizer = GatekeeperTokenizer(tok_path, schema_path)
    budget = compute_param_budget(schema_path)
    print("Parameter Budget:", json.dumps(budget, ensure_ascii=False))

    train_records = load_jsonl(train_path)
    val_records = load_jsonl(val_path)
    print(f"Loaded train={len(train_records)}, val={len(val_records)}")

    candidates = [
        TrainConfig(
            name="cfg_a_balanced",
            epochs=12,
            min_epochs_for_best=5,
            early_stopping_patience=4,
            batch_size=64,
            lr=5e-4,
            dropout=0.16,
            tab_drop_prob=0.26,
            token_mask_prob=0.10,
            class_weights=(1.0, 1.35, 1.15, 2.25),
            lambda_risk=0.35,
            aux_text_weight=0.30,
            use_amp=False,
            seed=42,
        ),
        TrainConfig(
            name="cfg_b_reg_strong",
            epochs=12,
            min_epochs_for_best=5,
            early_stopping_patience=4,
            batch_size=64,
            lr=4e-4,
            dropout=0.18,
            tab_drop_prob=0.30,
            token_mask_prob=0.10,
            class_weights=(1.0, 1.35, 1.15, 2.35),
            lambda_risk=0.35,
            aux_text_weight=0.30,
            use_amp=False,
            seed=42,
        ),
        TrainConfig(
            name="cfg_c_high_block",
            epochs=12,
            min_epochs_for_best=5,
            early_stopping_patience=4,
            batch_size=64,
            lr=5e-4,
            dropout=0.16,
            tab_drop_prob=0.28,
            token_mask_prob=0.10,
            class_weights=(1.0, 1.40, 1.20, 2.50),
            lambda_risk=0.40,
            aux_text_weight=0.30,
            use_amp=False,
            seed=42,
        ),
    ]

    runs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    summaries: list[dict[str, Any]] = []

    for cfg in candidates:
        print(f"\n=== Training {cfg.name} ===")
        run = train_multimodal_gatekeeper(
            train_records, val_records, tokenizer, schema, cfg, device, num_workers=2 if device.type == "cuda" else 0
        )
        cal = tune_thresholds(
            run["val_logits"],
            run["val_risks"],
            run["val_true_ids"],
            run["val_true_risks"],
            val_records,
            max_fpr_non_block=0.03,
            max_fpr_pass=0.01,
        )
        m = cal["calibrated_metrics"]
        sel_score = (
            0.40 * m["block_recall"]
            + 0.35 * m["stealth_block_recall"]
            + 0.25 * m["macro_f1"]
            - 0.40 * m["fpr_block_on_non_block"]
        )
        if m["fpr_block_on_non_block"] >= 0.05:
            sel_score -= 1.0
        if m["stealth_block_recall"] < 0.98:
            sel_score -= 0.5
        summaries.append(
            {
                "name": cfg.name,
                "best_epoch": run["best_epoch"],
                "elapsed_seconds": run["elapsed_seconds"],
                "selection_score": round(sel_score, 5),
                "temperature": cal["temperature"],
                "tau_block": cal["tau_block"],
                "tau_block_risk": cal["tau_block_risk"],
                "raw_metrics": cal["raw_argmax_metrics"],
                "calibrated_metrics": m,
                "oof_summary": cal.get("oof_summary", {}),
            }
        )
        print(
            f"[{cfg.name}] Calibrated: MacroF1={m['macro_f1']:.4f} | BLK_rec={m['block_recall']:.4f} "
            f"| Stealth={m['stealth_block_recall']:.4f} | FPR={m['fpr_block_on_non_block']:.4f} "
            f"| FPR_PASS={m['fpr_block_on_pass_auto']:.4f} | FNR_PASS={m['fnr_pass_auto_on_block']:.4f}"
        )
        runs.append((run, cal))

    # Pick winning multimodal checkpoint
    best_idx = max(range(len(runs)), key=lambda i: summaries[i]["selection_score"])
    win_run, win_cal = runs[best_idx]
    print(f"\n>>> Winning config: {win_run['name']} (selection_score={summaries[best_idx]['selection_score']})")

    print("\n=== Training Tabular-Only Baseline ===")
    tab_run = train_tabular_only_gatekeeper(
        train_records, val_records, schema, device, epochs=25, batch_size=128, seed=42
    )
    tab_m = tab_run["calibration"]["calibrated_metrics"]
    print(
        f"[TabularOnly] Calibrated: MacroF1={tab_m['macro_f1']:.4f} | BLK_rec={tab_m['block_recall']:.4f} "
        f"| Stealth={tab_m['stealth_block_recall']:.4f} | FPR={tab_m['fpr_block_on_non_block']:.4f}"
    )

    print("\n=== Text-Only (Zero-Tabular) Diagnostic on Winner ===")
    text_diag = evaluate_text_only_diagnostic(win_run["model"], val_records, tokenizer, schema, device)
    print(
        f"[TextOnlyDiag] MacroF1={text_diag['macro_f1']:.4f} | BLK_rec={text_diag['block_recall']:.4f} "
        f"| Stealth={text_diag['stealth_block_recall']:.4f} | FPR={text_diag['fpr_block_on_non_block']:.4f}"
    )

    torch.save(
        {
            "model_state_dict": win_run["state_dict"],
            "model_budget_spec": schema["model_budget_spec"],
            "dropout": win_run["config"]["dropout"],
            "config": win_run["config"],
            "best_epoch": win_run["best_epoch"],
            "best_val_score": win_run["best_val_score"],
            "param_budget": budget,
        },
        out_dir / "best_gatekeeper.pt",
    )
    torch.save(
        {
            "model_state_dict": tab_run["state_dict"],
            "model_budget_spec": schema["model_budget_spec"],
            "dropout": 0.15,
            "param_budget": {"tabular_only_params": budget["tabular_only_params"]},
        },
        out_dir / "tabular_only_gatekeeper.pt",
    )
    (out_dir / "calibration.json").write_text(
        json.dumps(win_cal, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "tabular_only_calibration.json").write_text(
        json.dumps(tab_run["calibration"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    training_report = {
        "winning_config": win_run["name"],
        "best_epoch": win_run["best_epoch"],
        "elapsed_seconds": win_run["elapsed_seconds"],
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "param_budget": budget,
        "candidates": summaries,
        "multimodal_raw_metrics": win_run["raw_val_metrics"],
        "multimodal_calibrated_metrics": win_cal["calibrated_metrics"],
        "multimodal_oof_summary": win_cal.get("oof_summary", {}),
        "tabular_only_calibrated_metrics": tab_m,
        "tabular_only_raw_metrics": tab_run["calibration"]["raw_argmax_metrics"],
        "text_only_zero_tab_diagnostic": text_diag,
        "history": win_run["history"],
    }
    (out_dir / "training_report.json").write_text(
        json.dumps(training_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"All T09 training outputs saved in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
