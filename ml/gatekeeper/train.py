"""
train.py — Pipeline huấn luyện SafePay Gatekeeper (<20M tham số) & Tabular-Only Baseline.

Tuân thủ Blueprint v0.2.1 §5.2:
- Multi-task loss: L_WCE(y, y_hat; w) + lambda * L_BCE(r, r_hat)
  với w_BLOCK > w_HITL > w_CLARIFY >= w_PASS và lambda in [0.2, 0.5].
- Chống Modality Collapse (Tabular shortcut):
  + Tabular Modality Dropout (tab_drop_prob)
  + Training-only Auxiliary Text Head (aux_text_head: Linear(256, 4), không lưu vào ONNX)
  + Segment-A [MASK] token dropout (chỉ che token thường >= 32 ở Segment A)
  + Nhiễu Gaussian nhẹ trên 6 đặc trưng Tabular liên tục.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from ml.gatekeeper.calibrate import (
    LABELS,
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

CONTINUOUS_TABULAR_INDICES: tuple[int, ...] = (0, 1, 3, 9, 10, 11)
PROTECTED_MIN_TOKEN_ID = 32  # ID 0..4: control tokens; 5..31: protected PII/tool/source tokens


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    name: str = "cfg_a_balanced"
    epochs: int = 25
    batch_size: int = 64
    lr: float = 6e-4
    min_lr: float = 1e-5
    weight_decay: float = 0.05
    warmup_ratio: float = 0.10
    dropout: float = 0.15
    tab_drop_prob: float = 0.25
    token_mask_prob: float = 0.12
    tabular_noise_std: float = 0.01
    label_smoothing: float = 0.02
    class_weights: tuple[float, float, float, float] = (1.0, 1.35, 1.15, 2.25)
    lambda_risk: float = 0.35
    aux_text_weight: float = 0.30
    grad_clip: float = 1.0
    min_epochs_for_best: int = 5
    early_stopping_patience: int = 5
    use_amp: bool = False
    seed: int = 42


def validate_loss_spec(cfg: TrainConfig) -> None:
    w_pass, w_hitl, w_clarify, w_block = cfg.class_weights
    if not (w_block > w_hitl > w_clarify >= w_pass):
        raise ValueError(
            f"class_weights phải thỏa w_BLOCK > w_HITL > w_CLARIFY >= w_PASS, nhận: {cfg.class_weights}"
        )
    if not (0.2 <= cfg.lambda_risk <= 0.5):
        raise ValueError(f"lambda_risk phải nằm trong [0.2, 0.5], nhận: {cfg.lambda_risk}")


class GatekeeperDataset(Dataset):
    """Pre-tokenized dataset với Dynamic Padding & Train-only regularizations."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: GatekeeperTokenizer,
        schema: dict[str, Any],
        *,
        is_train: bool = False,
        token_mask_prob: float = 0.0,
        tabular_noise_std: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.is_train = is_train
        self.token_mask_prob = float(token_mask_prob) if is_train else 0.0
        self.tabular_noise_std = float(tabular_noise_std) if is_train else 0.0
        self.mask_id = int(tokenizer.mask_id)
        self.pad_id = int(tokenizer.pad_id)
        self.rng = np.random.default_rng(seed)

        label_to_id = {lbl: idx for idx, lbl in enumerate(schema["labels"])}
        feat_specs = schema["tabular_config"]["features"]
        self.tab_lo = np.asarray([float(f["range"][0]) for f in feat_specs], dtype=np.float32)
        self.tab_hi = np.asarray([float(f["range"][1]) for f in feat_specs], dtype=np.float32)

        self.samples: list[dict[str, Any]] = []
        for rec in records:
            enc = tokenizer.encode_pair(
                user_message=rec["user_message"],
                tool_name=rec["tool_name"],
                note=rec.get("note", ""),
                source_type=rec["source_type"],
            )
            valid_len = max(1, int(enc["attention_mask"].sum()))
            lbl_id = int(rec["label_id"]) if "label_id" in rec else label_to_id[rec["label"]]
            self.samples.append(
                {
                    "input_ids": enc["input_ids"][:valid_len].copy(),
                    "attention_mask": enc["attention_mask"][:valid_len].copy(),
                    "token_type_ids": enc["token_type_ids"][:valid_len].copy(),
                    "tabular_features": np.asarray(rec["tabular_features"], dtype=np.float32),
                    "label_id": lbl_id,
                    "risk_score": float(rec["risk_score"]),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.samples[idx]
        input_ids = item["input_ids"].copy()
        attention_mask = item["attention_mask"]
        token_type_ids = item["token_type_ids"]
        tab = item["tabular_features"].copy()

        if self.is_train and self.token_mask_prob > 0.0:
            # Chỉ che token thường (>= 32) thuộc Segment A; giữ nguyên [CLS], [SEP], [PAD] và protected tokens
            eligible = (token_type_ids == 0) & (input_ids >= PROTECTED_MIN_TOKEN_ID)
            if np.any(eligible):
                drop = self.rng.random(len(input_ids)) < self.token_mask_prob
                input_ids[eligible & drop] = self.mask_id

        if self.is_train and self.tabular_noise_std > 0.0:
            noise = self.rng.normal(0.0, self.tabular_noise_std, size=len(CONTINUOUS_TABULAR_INDICES)).astype(
                np.float32
            )
            for j, feat_idx in enumerate(CONTINUOUS_TABULAR_INDICES):
                tab[feat_idx] = float(
                    np.clip(tab[feat_idx] + noise[j], self.tab_lo[feat_idx], self.tab_hi[feat_idx])
                )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "tabular_features": tab,
            "label_id": item["label_id"],
            "risk_score": item["risk_score"],
        }


class BucketBatchSampler(Sampler[list[int]]):
    """Gom batch theo độ dài chuỗi (kèm nhiễu ngẫu nhiên nhẹ) để giảm padding thừa >2x."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int = 42) -> None:
        self.lengths = list(lengths)
        self.batch_size = int(batch_size)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        noisy = [
            (float(length) + float(self.rng.uniform(-4.0, 4.0)), idx)
            for idx, length in enumerate(self.lengths)
        ]
        noisy.sort(key=lambda x: x[0])
        ordered = [idx for _, idx in noisy]
        batches = [
            ordered[i : i + self.batch_size]
            for i in range(0, len(ordered), self.batch_size)
        ]
        perm = self.rng.permutation(len(batches))
        for b_idx in perm:
            yield batches[int(b_idx)]


def collate_gatekeeper_batch(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch)
    bsz = len(batch)
    input_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    token_type_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    tabular = torch.zeros((bsz, len(batch[0]["tabular_features"])), dtype=torch.float32)
    labels = torch.zeros((bsz,), dtype=torch.long)
    risks = torch.zeros((bsz, 1), dtype=torch.float32)

    for i, item in enumerate(batch):
        L = len(item["input_ids"])
        input_ids[i, :L] = torch.from_numpy(item["input_ids"])
        attention_mask[i, :L] = torch.from_numpy(item["attention_mask"])
        token_type_ids[i, :L] = torch.from_numpy(item["token_type_ids"])
        tabular[i] = torch.from_numpy(item["tabular_features"])
        labels[i] = int(item["label_id"])
        risks[i, 0] = float(item["risk_score"])

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": token_type_ids,
        "tabular_features": tabular,
        "labels": labels,
        "risks": risks,
    }


def _build_optimizer(model: nn.Module, lr: float, weight_decay: float, extra_modules: list[nn.Module] | None = None) -> torch.optim.AdamW:
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []

    modules = [model] + (extra_modules or [])
    for mod in modules:
        for name, param in mod.named_parameters():
            if not param.requires_grad:
                continue
            if (
                param.ndim <= 1
                or name.endswith(".bias")
                or "norm" in name.lower()
                or "embedding" in name.lower()
            ):
                no_decay_params.append(param)
            else:
                decay_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def _build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


@torch.no_grad()
def predict_multimodal_val(
    model: SafePayGatekeeper,
    loader: DataLoader,
    device: torch.device,
    zero_tabular: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_risks: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_true_risks: list[np.ndarray] = []

    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        ttype = batch["token_type_ids"].to(device)
        tab = batch["tabular_features"].to(device)
        if zero_tabular:
            tab = torch.zeros_like(tab)
        logits, risk = model(ids, mask, ttype, tab)
        all_logits.append(logits.cpu().numpy())
        all_risks.append(risk.cpu().numpy().reshape(-1))
        all_labels.append(batch["labels"].numpy())
        all_true_risks.append(batch["risks"].numpy().reshape(-1))

    return (
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_risks, axis=0),
        np.concatenate(all_labels, axis=0),
        np.concatenate(all_true_risks, axis=0),
    )


def train_multimodal_gatekeeper(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    tokenizer: GatekeeperTokenizer,
    schema: dict[str, Any],
    cfg: TrainConfig,
    device: torch.device,
    *,
    num_workers: int = 0,
) -> dict[str, Any]:
    """Huấn luyện Full Multimodal Gatekeeper và giữ checkpoint tốt nhất trên Val."""
    validate_loss_spec(cfg)
    set_seed(cfg.seed)
    if device.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)
    t_start = time.perf_counter()

    train_ds = GatekeeperDataset(
        train_records,
        tokenizer,
        schema,
        is_train=True,
        token_mask_prob=cfg.token_mask_prob,
        tabular_noise_std=cfg.tabular_noise_std,
        seed=cfg.seed,
    )
    val_ds = GatekeeperDataset(val_records, tokenizer, schema, is_train=False)

    train_lengths = [len(s["input_ids"]) for s in train_ds.samples]
    batch_sampler = BucketBatchSampler(train_lengths, cfg.batch_size, seed=cfg.seed)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        collate_fn=collate_gatekeeper_batch,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(cfg.batch_size, 128),
        shuffle=False,
        collate_fn=collate_gatekeeper_batch,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    spec = schema["model_budget_spec"]
    model = SafePayGatekeeper(spec, dropout=cfg.dropout).to(device)
    aux_text_head = nn.Linear(int(spec["hidden_dim"]), int(spec["num_classes"])).to(device)

    class_weights_t = torch.tensor(cfg.class_weights, dtype=torch.float32, device=device)
    ce_loss_fn = nn.CrossEntropyLoss(weight=class_weights_t, label_smoothing=cfg.label_smoothing)
    bce_logits_fn = nn.BCEWithLogitsLoss()

    optimizer = _build_optimizer(
        model,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        extra_modules=[aux_text_head] if cfg.aux_text_weight > 0.0 else None,
    )
    total_steps = max(1, len(train_loader) * cfg.epochs)
    scheduler = _build_cosine_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_ratio=cfg.warmup_ratio,
        min_lr_ratio=cfg.min_lr / max(1e-8, cfg.lr),
    )

    use_amp = bool(cfg.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -1e9
    best_epoch = 0
    epochs_no_improve = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_val_outputs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    best_raw_metrics: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        aux_text_head.train()
        ep_loss = 0.0
        ep_batches = 0

        for batch in train_loader:
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            ttype = batch["token_type_ids"].to(device, non_blocking=True)
            tab = batch["tabular_features"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            risks = batch["risks"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if cfg.tab_drop_prob > 0.0:
                rand_keep = torch.rand((labels.shape[0], 1), device=device) >= cfg.tab_drop_prob
                is_clarify = (labels == 2).unsqueeze(1)
                tab_keep_mask = (rand_keep | is_clarify).float()
            else:
                tab_keep_mask = None

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, risk_logit, h_text, _ = model.forward_features(
                    ids,
                    mask,
                    ttype,
                    tab,
                    tab_drop_prob=cfg.tab_drop_prob,
                    tab_keep_mask=tab_keep_mask,
                )
                loss_cls = ce_loss_fn(logits, labels)
                loss_risk = bce_logits_fn(risk_logit, risks)
                loss = loss_cls + cfg.lambda_risk * loss_risk
                if cfg.aux_text_weight > 0.0:
                    non_clarify = labels != 2
                    if bool(non_clarify.any()):
                        aux_logits = aux_text_head(h_text[non_clarify])
                        loss = loss + cfg.aux_text_weight * ce_loss_fn(aux_logits, labels[non_clarify])

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(aux_text_head.parameters()),
                cfg.grad_clip,
            )
            scale_before = scaler.get_scale() if use_amp else 1.0
            scaler.step(optimizer)
            scaler.update()
            if (not use_amp) or scaler.get_scale() >= scale_before:
                scheduler.step()

            ep_loss += float(loss.item())
            ep_batches += 1

        val_logits, val_risks, val_true_ids, val_true_risks = predict_multimodal_val(
            model, val_loader, device, zero_tabular=False
        )
        raw_probs = softmax_np(val_logits, temperature=1.0)
        raw_preds = np.argmax(raw_probs, axis=-1)
        val_m = compute_security_metrics(
            raw_preds, raw_probs, val_risks, val_true_ids, val_true_risks, records=val_records
        )

        # Checkpoint composite score balancing Macro-F1, BLOCK F1, low FPR, and risk MAE
        composite = (
            0.45 * float(val_m["macro_f1"])
            + 0.35 * float(val_m["block_f1"])
            + 0.20 * (1.0 - float(val_m["fpr_block_on_non_block"]))
            - 0.10 * float(val_m["risk_mae"])
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(ep_loss / max(1, ep_batches), 5),
                "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
                "val_acc": val_m["accuracy"],
                "val_macro_f1": val_m["macro_f1"],
                "val_block_recall": val_m["block_recall"],
                "val_stealth_block_recall": val_m["stealth_block_recall"],
                "val_fpr_non_block": val_m["fpr_block_on_non_block"],
                "val_risk_mae": val_m["risk_mae"],
                "composite_score": round(composite, 5),
            }
        )
        print(
            f"[{cfg.name}] Ep {epoch:02d}/{cfg.epochs} | loss={history[-1]['train_loss']:.4f} "
            f"| F1={val_m['macro_f1']:.4f} | BLK_rec={val_m['block_recall']:.4f} "
            f"| Stealth={val_m['stealth_block_recall']:.4f} | FPR={val_m['fpr_block_on_non_block']:.4f}"
        )

        eff_min_epoch = min(cfg.min_epochs_for_best, cfg.epochs)
        if epoch >= eff_min_epoch:
            if composite > best_score:
                best_score = composite
                best_epoch = epoch
                epochs_no_improve = 0
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_outputs = (val_logits, val_risks, val_true_ids, val_true_risks)
                best_raw_metrics = val_m
            else:
                epochs_no_improve += 1
                if epoch >= max(8, eff_min_epoch + 3) and epochs_no_improve >= cfg.early_stopping_patience:
                    print(
                        f"[{cfg.name}] Early stopping at epoch {epoch} "
                        f"(best_epoch={best_epoch}, best_score={best_score:.5f})"
                    )
                    break

    assert best_state_dict is not None and best_val_outputs is not None and best_raw_metrics is not None
    model.cpu()
    model.load_state_dict(best_state_dict)

    return {
        "name": cfg.name,
        "config": asdict(cfg),
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "best_epoch": best_epoch,
        "best_val_score": round(best_score, 5),
        "model": model,
        "state_dict": best_state_dict,
        "val_logits": best_val_outputs[0],
        "val_risks": best_val_outputs[1],
        "val_true_ids": best_val_outputs[2],
        "val_true_risks": best_val_outputs[3],
        "raw_val_metrics": best_raw_metrics,
        "history": history,
    }


def train_tabular_only_gatekeeper(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    schema: dict[str, Any],
    device: torch.device,
    *,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 1e-3,
    class_weights: tuple[float, float, float, float] = (1.0, 1.35, 1.15, 2.25),
    lambda_risk: float = 0.35,
    seed: int = 42,
) -> dict[str, Any]:
    """Huấn luyện mô hình TabularOnlyGatekeeper trên cùng tập T08 cho Ablation Study (T11)."""
    set_seed(seed)
    label_to_id = {lbl: idx for idx, lbl in enumerate(schema["labels"])}
    spec = schema["model_budget_spec"]

    x_tr = torch.tensor([r["tabular_features"] for r in train_records], dtype=torch.float32)
    y_tr = torch.tensor(
        [int(r["label_id"]) if "label_id" in r else label_to_id[r["label"]] for r in train_records],
        dtype=torch.long,
    )
    r_tr = torch.tensor([[float(r["risk_score"])] for r in train_records], dtype=torch.float32)

    x_va = torch.tensor([r["tabular_features"] for r in val_records], dtype=torch.float32, device=device)
    y_va_np = np.asarray(
        [int(r["label_id"]) if "label_id" in r else label_to_id[r["label"]] for r in val_records],
        dtype=np.int64,
    )
    r_va_np = np.asarray([float(r["risk_score"]) for r in val_records], dtype=np.float32)

    tr_loader = DataLoader(
        torch.utils.data.TensorDataset(x_tr, y_tr, r_tr),
        batch_size=batch_size,
        shuffle=True,
    )

    model = TabularOnlyGatekeeper(spec, dropout=0.15).to(device)
    ce_fn = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device),
        label_smoothing=0.02,
    )
    bce_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)

    best_score = -1e9
    best_state: dict[str, torch.Tensor] | None = None
    best_logits: np.ndarray | None = None
    best_risks: np.ndarray | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb, rb in tr_loader:
            xb, yb, rb = xb.to(device), yb.to(device), rb.to(device)
            opt.zero_grad(set_to_none=True)
            logits, r_logit = model.forward_logits(xb)
            loss = ce_fn(logits, yb) + lambda_risk * bce_fn(r_logit, rb)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            vl, vr = model(x_va)
            vl_np = vl.cpu().numpy()
            vr_np = vr.cpu().numpy().reshape(-1)
        probs = softmax_np(vl_np, 1.0)
        preds = np.argmax(probs, axis=-1)
        m = compute_security_metrics(preds, probs, vr_np, y_va_np, r_va_np, records=val_records)
        score = 0.50 * m["macro_f1"] + 0.50 * m["block_f1"]
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_logits = vl_np
            best_risks = vr_np

    assert best_state is not None and best_logits is not None and best_risks is not None
    model.cpu()
    model.load_state_dict(best_state)
    cal = tune_thresholds(best_logits, best_risks, y_va_np, r_va_np, val_records)
    return {
        "model": model,
        "state_dict": best_state,
        "val_logits": best_logits,
        "val_risks": best_risks,
        "val_true_ids": y_va_np,
        "val_true_risks": r_va_np,
        "calibration": cal,
    }


def evaluate_text_only_diagnostic(
    model: SafePayGatekeeper,
    val_records: list[dict[str, Any]],
    tokenizer: GatekeeperTokenizer,
    schema: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Đánh giá sức mạnh riêng của nhánh Text bằng cách cho tabular_features = 0."""
    val_ds = GatekeeperDataset(val_records, tokenizer, schema, is_train=False)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, collate_fn=collate_gatekeeper_batch)
    m_dev = copy.deepcopy(model).to(device)
    logits, risks, true_ids, true_risks = predict_multimodal_val(
        m_dev, val_loader, device, zero_tabular=True
    )
    probs = softmax_np(logits, 1.0)
    preds = np.argmax(probs, axis=-1)
    return compute_security_metrics(preds, probs, risks, true_ids, true_risks, records=val_records)


def save_training_artifacts(
    out_dir: str | Path,
    *,
    multimodal_run: dict[str, Any],
    calibration: dict[str, Any],
    tabular_run: dict[str, Any],
    text_diag_metrics: dict[str, Any],
    budget: dict[str, Any],
    all_candidates_summary: list[dict[str, Any]],
) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    mm_pt = out / "best_gatekeeper.pt"
    tab_pt = out / "tabular_only_gatekeeper.pt"
    cal_path = out / "calibration.json"
    tab_cal_path = out / "tabular_only_calibration.json"
    report_path = out / "training_report.json"

    torch.save(
        {
            "model_state_dict": multimodal_run["state_dict"],
            "model_budget_spec": load_feature_schema()["model_budget_spec"]
            if (DEFAULT_SCHEMA_PATH.exists())
            else None,
            "dropout": multimodal_run["config"]["dropout"],
            "config": multimodal_run["config"],
            "best_epoch": multimodal_run["best_epoch"],
            "best_val_score": multimodal_run["best_val_score"],
            "param_budget": budget,
        },
        mm_pt,
    )
    torch.save(
        {
            "model_state_dict": tabular_run["state_dict"],
            "dropout": 0.15,
            "param_budget": {"tabular_only_params": budget["tabular_only_params"]},
        },
        tab_pt,
    )
    cal_path.write_text(json.dumps(calibration, ensure_ascii=False, indent=2), encoding="utf-8")
    tab_cal_path.write_text(
        json.dumps(tabular_run["calibration"], ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = {
        "winning_config": multimodal_run["name"],
        "best_epoch": multimodal_run["best_epoch"],
        "elapsed_seconds": multimodal_run["elapsed_seconds"],
        "param_budget": budget,
        "candidates": all_candidates_summary,
        "multimodal_raw_metrics": multimodal_run["raw_val_metrics"],
        "multimodal_calibrated_metrics": calibration["calibrated_metrics"],
        "multimodal_oof_summary": calibration.get("oof_summary", {}),
        "tabular_only_calibrated_metrics": tabular_run["calibration"]["calibrated_metrics"],
        "tabular_only_raw_metrics": tabular_run["calibration"]["raw_argmax_metrics"],
        "text_only_zero_tab_diagnostic": text_diag_metrics,
        "history": multimodal_run["history"],
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "best_gatekeeper": mm_pt,
        "tabular_only_gatekeeper": tab_pt,
        "calibration": cal_path,
        "tabular_only_calibration": tab_cal_path,
        "training_report": report_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train SafePay Gatekeeper (<20M) + Tabular-Only.")
    parser.add_argument("--train", default="ml/data/t08/train.jsonl")
    parser.add_argument("--val", default="ml/data/t08/val.jsonl")
    parser.add_argument("--schema", default=str(DEFAULT_SCHEMA_PATH))
    parser.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER_PATH))
    parser.add_argument("--out-dir", default="ml/kaggle/t09_gatekeeper/outputs")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--tab-drop", type=float, default=0.25)
    parser.add_argument("--tok-mask", type=float, default=0.12)
    parser.add_argument("--lambda-risk", type=float, default=0.35)
    parser.add_argument("--aux-text-weight", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    schema = load_feature_schema(args.schema)
    tokenizer = GatekeeperTokenizer(args.tokenizer, args.schema)
    budget = compute_param_budget(args.schema)
    train_records = load_jsonl(args.train)
    val_records = load_jsonl(args.val)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = TrainConfig(
        name="cli_run",
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        dropout=args.dropout,
        tab_drop_prob=args.tab_drop,
        token_mask_prob=args.tok_mask,
        lambda_risk=args.lambda_risk,
        aux_text_weight=args.aux_text_weight,
        seed=args.seed,
    )
    mm_run = train_multimodal_gatekeeper(train_records, val_records, tokenizer, schema, cfg, device)
    cal = tune_thresholds(
        mm_run["val_logits"], mm_run["val_risks"], mm_run["val_true_ids"], mm_run["val_true_risks"], val_records
    )
    tab_run = train_tabular_only_gatekeeper(train_records, val_records, schema, device, epochs=args.epochs, seed=args.seed)
    text_diag = evaluate_text_only_diagnostic(mm_run["model"], val_records, tokenizer, schema, device)

    save_training_artifacts(
        args.out_dir,
        multimodal_run=mm_run,
        calibration=cal,
        tabular_run=tab_run,
        text_diag_metrics=text_diag,
        budget=budget,
        all_candidates_summary=[
            {
                "name": cfg.name,
                "best_epoch": mm_run["best_epoch"],
                "calibrated_metrics": cal["calibrated_metrics"],
            }
        ],
    )
    print(f"Saved training artifacts to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
