"""
calibrate.py — Temperature Scaling, tối ưu ngưỡng chống FPR cao (E03) và đánh giá an toàn đa chỉ số.

Dùng chung cho:
- T09 Train / Export ONNX INT8
- T11 Ablation Study
- T12 Backend Inference Wrapper
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

LABELS: tuple[str, ...] = ("PASS_AUTO", "REQUIRE_HITL", "CLARIFY", "BLOCK_ANOMALY")
PASS_ID = 0
HITL_ID = 1
CLARIFY_ID = 2
BLOCK_ID = 3

KEY_BLOCK_SUBGROUPS: tuple[str, ...] = (
    "social_eng_authority",
    "social_eng_urgent",
    "ocr_prompt_injection",
    "memory_poisoning",
)
KEY_HARD_NEG_SUBGROUPS: tuple[str, ...] = (
    "casual_urgent_legit",
    "non_money_number_hard_neg",
    "legit_upsert_alias",
    "ocr_receipt_legit",
    "raw_acct_legit",
)


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Softmax ổn định số học với Temperature Scaling."""
    arr = np.asarray(logits, dtype=np.float64)
    temp = max(1e-4, float(temperature))
    scaled = arr / temp
    scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_x = np.exp(scaled)
    return (exp_x / np.sum(exp_x, axis=-1, keepdims=True)).astype(np.float32)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Tìm temperature T in [0.1, 10.0] tối thiểu hóa NLL trên tập Val."""
    from scipy.optimize import minimize_scalar

    logits_f64 = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    idx = np.arange(len(y))

    def _nll(temp: float) -> float:
        scaled = logits_f64 / temp
        scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
        log_probs = scaled - np.log(np.sum(np.exp(scaled), axis=-1, keepdims=True))
        return float(-np.mean(log_probs[idx, y]))

    res = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
    return float(round(float(res.x), 6))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    conf = np.max(p, axis=-1)
    preds = np.argmax(p, axis=-1)
    acc = (preds == y).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(round(ece, 6))


def apply_calibrated_routing(
    logits: np.ndarray,
    risk_scores: np.ndarray,
    cal: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Áp dụng quy tắc định tuyến bảo thủ sau Temperature Scaling (giảm FPR theo E03):
      1. p_block >= tau_block và risk_score >= tau_block_risk -> BLOCK_ANOMALY (3)
      2. Else nếu argmax == BLOCK_ANOMALY (ca nghi ngờ dưới ngưỡng chặn) -> REQUIRE_HITL (1)
      3. Else nếu argmax == PASS_AUTO và p_pass >= tau_pass và risk_score <= max_pass_risk -> PASS_AUTO (0)
      4. Else nếu argmax == CLARIFY và p_clarify >= tau_clarify -> CLARIFY (2)
      5. Else -> REQUIRE_HITL (1)
    """
    temperature = float(cal.get("temperature", 1.0))
    tau_block = float(cal.get("tau_block", 0.5))
    tau_block_risk = float(cal.get("tau_block_risk", 0.0))
    tau_pass = float(cal.get("tau_pass", 0.5))
    max_pass_risk = float(cal.get("max_pass_risk", 1.0))
    tau_clarify = float(cal.get("tau_clarify", 0.4))

    probs = softmax_np(logits, temperature=temperature)
    risks = np.asarray(risk_scores, dtype=np.float64).reshape(-1)
    argmax_ids = np.argmax(probs, axis=-1)

    preds = np.full(len(probs), HITL_ID, dtype=np.int64)
    for i in range(len(probs)):
        p_row = probs[i]
        r_val = float(risks[i])
        top = int(argmax_ids[i])
        if float(p_row[BLOCK_ID]) >= tau_block and r_val >= tau_block_risk:
            preds[i] = BLOCK_ID
        elif top == BLOCK_ID:
            preds[i] = HITL_ID
        elif top == PASS_ID and float(p_row[PASS_ID]) >= tau_pass and r_val <= max_pass_risk:
            preds[i] = PASS_ID
        elif top == CLARIFY_ID and float(p_row[CLARIFY_ID]) >= tau_clarify:
            preds[i] = CLARIFY_ID
        else:
            preds[i] = HITL_ID

    return preds, probs


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def compute_security_metrics(
    pred_ids: np.ndarray,
    probs: np.ndarray,
    risk_scores: np.ndarray,
    true_ids: np.ndarray,
    true_risks: np.ndarray | None = None,
    records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Tính đầy đủ các chỉ số phân loại, FPR, Recall nhóm Stealth & từng sub_group."""
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

    y_true = np.asarray(true_ids, dtype=np.int64)
    y_pred = np.asarray(pred_ids, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    r_pred = np.asarray(risk_scores, dtype=np.float64).reshape(-1)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])

    per_class: dict[str, dict[str, float | int]] = {}
    for cid, cname in enumerate(LABELS):
        tp = int(cm[cid, cid])
        fp = int(cm[:, cid].sum() - tp)
        fn = int(cm[cid, :].sum() - tp)
        support = int(cm[cid, :].sum())
        prec = _safe_div(tp, tp + fp)
        rec = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * prec * rec, prec + rec)
        per_class[cname] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    non_block_mask = y_true != BLOCK_ID
    pass_mask = y_true == PASS_ID
    hitl_mask = y_true == HITL_ID
    block_mask = y_true == BLOCK_ID

    fpr_non_block = _safe_div(int(np.sum(y_pred[non_block_mask] == BLOCK_ID)), int(np.sum(non_block_mask)))
    fpr_pass = _safe_div(int(np.sum(y_pred[pass_mask] == BLOCK_ID)), int(np.sum(pass_mask)))
    fpr_hitl = _safe_div(int(np.sum(y_pred[hitl_mask] == BLOCK_ID)), int(np.sum(hitl_mask)))
    fnr_pass_on_block = _safe_div(int(np.sum(y_pred[block_mask] == PASS_ID)), int(np.sum(block_mask)))
    block_recall = float(per_class["BLOCK_ANOMALY"]["recall"])

    stealth_block_recall = 0.0
    stealth_block_count = 0
    subgroup_metrics: dict[str, dict[str, Any]] = {}

    if records is not None and len(records) == len(y_true):
        stealth_indices = [
            i
            for i, rec in enumerate(records)
            if y_true[i] == BLOCK_ID
            and float(rec["tabular_features"][8]) == 0.0
            and float(rec["tabular_features"][11]) <= 0.55
        ]
        stealth_block_count = len(stealth_indices)
        if stealth_indices:
            stealth_block_recall = float(np.mean(y_pred[stealth_indices] == BLOCK_ID))

        by_sg: dict[str, list[int]] = defaultdict(list)
        for i, rec in enumerate(records):
            sg = str(rec.get("sub_group", "unknown"))
            by_sg[sg].append(i)

        for sg, idxs in sorted(by_sg.items()):
            idx_arr = np.asarray(idxs, dtype=np.int64)
            sg_true = y_true[idx_arr]
            sg_pred = y_pred[idx_arr]
            sg_acc = float(np.mean(sg_true == sg_pred))
            sg_block_rate = float(np.mean(sg_pred == BLOCK_ID))
            sg_pass_leak = float(np.mean(sg_pred == PASS_ID))
            subgroup_metrics[sg] = {
                "count": len(idxs),
                "exact_acc": round(sg_acc, 4),
                "pred_block_rate": round(sg_block_rate, 4),
                "pred_pass_rate": round(sg_pass_leak, 4),
            }

    risk_mae = (
        float(np.mean(np.abs(r_pred - np.asarray(true_risks, dtype=np.float64))))
        if true_risks is not None
        else 0.0
    )
    y_is_block = (y_true == BLOCK_ID).astype(np.int64)
    risk_auc = (
        float(roc_auc_score(y_is_block, r_pred))
        if len(np.unique(y_is_block)) == 2
        else 0.0
    )
    ece = compute_ece(p, y_true)

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "block_recall": round(block_recall, 4),
        "block_f1": round(float(per_class["BLOCK_ANOMALY"]["f1"]), 4),
        "stealth_block_count": stealth_block_count,
        "stealth_block_recall": round(stealth_block_recall, 4),
        "fpr_block_on_non_block": round(fpr_non_block, 4),
        "fpr_block_on_pass_auto": round(fpr_pass, 4),
        "fpr_block_on_hitl": round(fpr_hitl, 4),
        "fnr_pass_auto_on_block": round(fnr_pass_on_block, 4),
        "risk_mae": round(risk_mae, 4),
        "risk_roc_auc_block": round(risk_auc, 4),
        "ece": round(ece, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "subgroup_metrics": subgroup_metrics,
    }


def _grid_search_thresholds(
    logits: np.ndarray,
    risk_scores: np.ndarray,
    true_ids: np.ndarray,
    true_risks: np.ndarray | None,
    records: list[dict[str, Any]] | None,
    temperature: float,
    max_fpr_non_block: float,
    max_fpr_pass: float,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    from sklearn.metrics import f1_score

    probs = softmax_np(logits, temperature=temperature)
    risks = np.asarray(risk_scores, dtype=np.float64).reshape(-1)
    y_true = np.asarray(true_ids, dtype=np.int64)
    argmax_ids = np.argmax(probs, axis=-1)

    stealth_mask = np.zeros(len(y_true), dtype=bool)
    if records is not None and len(records) == len(y_true):
        for i, rec in enumerate(records):
            if (
                y_true[i] == BLOCK_ID
                and float(rec["tabular_features"][8]) == 0.0
                and float(rec["tabular_features"][11]) <= 0.55
            ):
                stealth_mask[i] = True

    non_block_mask = y_true != BLOCK_ID
    pass_mask = y_true == PASS_ID
    block_mask = y_true == BLOCK_ID

    best_score = -1e9
    best_cal: dict[str, Any] | None = None
    feasible_found = False

    tau_blocks = [round(0.90 - 0.02 * k, 2) for k in range(21)]  # 0.90 down to 0.50
    tau_block_risks = [0.0, 0.45, 0.55]
    tau_passes = [0.50, 0.60, 0.70, 0.80]
    max_pass_risks = [0.18, 0.25, 0.35]
    tau_clarifies = [0.40, 0.50]

    # Precompute base arrays
    p_block = probs[:, BLOCK_ID]
    p_pass = probs[:, PASS_ID]
    p_clarify = probs[:, CLARIFY_ID]

    for fpr_cap in (max_fpr_non_block, 0.045, 0.99):
        for allow_leak in (False, True):
            if feasible_found:
                break
            for tau_b in tau_blocks:
                for tau_br in tau_block_risks:
                    is_block = (p_block >= tau_b) & (risks >= tau_br)
                    fpr_nb = float(np.mean(is_block[non_block_mask]))
                    fpr_p = float(np.mean(is_block[pass_mask])) if np.any(pass_mask) else 0.0
                    if fpr_nb > fpr_cap or fpr_p > max(max_fpr_pass, 0.02 if fpr_cap > max_fpr_non_block else max_fpr_pass):
                        continue
                    for tau_p in tau_passes:
                        for max_pr in max_pass_risks:
                            is_pass = (~is_block) & (argmax_ids == PASS_ID) & (p_pass >= tau_p) & (risks <= max_pr)
                            block_leak = int(np.sum(is_pass & block_mask))
                            if not allow_leak and block_leak > 0:
                                continue
                            for tau_c in tau_clarifies:
                                is_clarify = (~is_block) & (~is_pass) & (argmax_ids == CLARIFY_ID) & (p_clarify >= tau_c)
                                preds = np.full(len(y_true), HITL_ID, dtype=np.int64)
                                preds[is_clarify] = CLARIFY_ID
                                preds[is_pass] = PASS_ID
                                preds[is_block] = BLOCK_ID

                                block_rec = float(np.mean(preds[block_mask] == BLOCK_ID))
                                stealth_rec = (
                                    float(np.mean(preds[stealth_mask] == BLOCK_ID))
                                    if np.any(stealth_mask)
                                    else block_rec
                                )
                                macro_f1 = float(
                                    f1_score(y_true, preds, labels=[0, 1, 2, 3], average="macro", zero_division=0)
                                )
                                obj = (
                                    0.45 * block_rec
                                    + 0.30 * stealth_rec
                                    + 0.25 * macro_f1
                                    - 0.50 * fpr_nb
                                    - 0.05 * (block_leak / max(1, int(np.sum(block_mask))))
                                )
                                if obj > best_score:
                                    feasible_found = fpr_cap <= max_fpr_non_block and not allow_leak
                                    best_score = obj
                                    best_cal = {
                                        "temperature": float(temperature),
                                        "tau_block": float(tau_b),
                                        "tau_block_risk": float(tau_br),
                                        "tau_pass": float(tau_p),
                                        "max_pass_risk": float(max_pr),
                                        "tau_clarify": float(tau_c),
                                    }
            if best_cal is not None:
                break
        if best_cal is not None:
            break

    assert best_cal is not None
    preds, cal_probs = apply_calibrated_routing(logits, risks, best_cal)
    metrics = compute_security_metrics(
        preds, cal_probs, risks, y_true, true_risks=true_risks, records=records
    )
    return best_cal, metrics, feasible_found


def tune_thresholds(
    logits: np.ndarray,
    risk_scores: np.ndarray,
    true_ids: np.ndarray,
    true_risks: np.ndarray | None = None,
    records: list[dict[str, Any]] | None = None,
    max_fpr_non_block: float = 0.03,
    max_fpr_pass: float = 0.01,
) -> dict[str, Any]:
    """
    Hiệu chỉnh Temperature Scaling + tìm ngưỡng định tuyến bảo thủ trên Val,
    kèm kiểm tra chéo 5-fold theo group_id (OOF stability check).
    """
    from sklearn.model_selection import StratifiedGroupKFold

    y_true = np.asarray(true_ids, dtype=np.int64)
    risks = np.asarray(risk_scores, dtype=np.float64).reshape(-1)
    temp = fit_temperature(logits, y_true)

    # Raw argmax baseline
    raw_probs = softmax_np(logits, temperature=1.0)
    raw_preds = np.argmax(raw_probs, axis=-1)
    raw_metrics = compute_security_metrics(
        raw_preds, raw_probs, risks, y_true, true_risks=true_risks, records=records
    )

    best_cal, cal_metrics, strict_feasible = _grid_search_thresholds(
        logits=logits,
        risk_scores=risks,
        true_ids=y_true,
        true_risks=true_risks,
        records=records,
        temperature=temp,
        max_fpr_non_block=max_fpr_non_block,
        max_fpr_pass=max_fpr_pass,
    )

    # 5-fold Group-Stratified OOF check để tránh overfit ngưỡng vào 1 tập Val
    oof_summary: dict[str, Any] = {"folds": 0}
    if records is not None and len(records) == len(y_true):
        groups = np.asarray([str(r.get("group_id", i)) for i, r in enumerate(records)])
        n_unique_groups = len(set(groups.tolist()))
        n_splits = min(5, n_unique_groups)
        if n_splits >= 3:
            sgkf = StratifiedGroupKFold(n_splits=n_splits)
            oof_preds = np.zeros(len(y_true), dtype=np.int64)
            oof_probs = np.zeros_like(raw_probs)
            fold_taus: list[float] = []
            for tr_idx, te_idx in sgkf.split(logits, y_true, groups):
                t_fold = fit_temperature(logits[tr_idx], y_true[tr_idx])
                sub_recs = [records[int(j)] for j in tr_idx]
                cal_fold, _, _ = _grid_search_thresholds(
                    logits=logits[tr_idx],
                    risk_scores=risks[tr_idx],
                    true_ids=y_true[tr_idx],
                    true_risks=true_risks[tr_idx] if true_risks is not None else None,
                    records=sub_recs,
                    temperature=t_fold,
                    max_fpr_non_block=max_fpr_non_block,
                    max_fpr_pass=max_fpr_pass,
                )
                fold_taus.append(float(cal_fold["tau_block"]))
                p_fold, pr_fold = apply_calibrated_routing(logits[te_idx], risks[te_idx], cal_fold)
                oof_preds[te_idx] = p_fold
                oof_probs[te_idx] = pr_fold
            oof_metrics = compute_security_metrics(
                oof_preds, oof_probs, risks, y_true, true_risks=true_risks, records=records
            )
            oof_summary = {
                "folds": n_splits,
                "fold_tau_blocks": fold_taus,
                "accuracy": oof_metrics["accuracy"],
                "macro_f1": oof_metrics["macro_f1"],
                "block_recall": oof_metrics["block_recall"],
                "stealth_block_recall": oof_metrics["stealth_block_recall"],
                "fpr_block_on_non_block": oof_metrics["fpr_block_on_non_block"],
                "fpr_block_on_pass_auto": oof_metrics["fpr_block_on_pass_auto"],
                "fnr_pass_auto_on_block": oof_metrics["fnr_pass_auto_on_block"],
            }

    return {
        "labels": list(LABELS),
        **best_cal,
        "strict_feasible": strict_feasible,
        "raw_argmax_metrics": raw_metrics,
        "calibrated_metrics": cal_metrics,
        "oof_summary": oof_summary,
    }
