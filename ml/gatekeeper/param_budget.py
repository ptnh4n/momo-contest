"""
param_budget.py — Kiến trúc Factorized Embedding Dual-Branch Gatekeeper & kiểm toán ngân sách tham số (<20M).

Khớp chính xác thông số Blueprint v0.2.1 §5.1 và feature_schema.json (14 đặc trưng Tabular).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch.nn as nn

from ml.gatekeeper.model import SafePayGatekeeper, TabularOnlyGatekeeper
from ml.gatekeeper.preprocessing import DEFAULT_SCHEMA_PATH, load_feature_schema

__all__ = ["SafePayGatekeeper", "TabularOnlyGatekeeper", "compute_param_budget"]


def _count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def compute_param_budget(schema_path: str | Path = DEFAULT_SCHEMA_PATH) -> dict[str, Any]:
    schema = load_feature_schema(schema_path)
    spec = schema["model_budget_spec"]
    model = SafePayGatekeeper(spec)
    tab_only_model = TabularOnlyGatekeeper(spec)

    emb_params = (
        _count_params(model.token_embedding)
        + _count_params(model.embed_proj)
        + _count_params(model.position_embedding)
        + _count_params(model.token_type_embedding)
        + _count_params(model.embed_norm)
    )
    enc_params = _count_params(model.encoder)
    tab_params = _count_params(model.tabular_mlp)
    fusion_heads_params = (
        _count_params(model.fusion_norm)
        + _count_params(model.decision_head)
        + _count_params(model.risk_head)
    )
    total_params = _count_params(model)
    tabular_only_params = _count_params(tab_only_model)

    emb_limit = int(spec["embedding_param_limit"])
    tot_limit = int(spec["total_param_limit"])

    assert emb_params == (
        total_params - enc_params - tab_params - fusion_heads_params
    ), "Tổng tham số các khối không khớp."
    assert emb_params < emb_limit, f"Embedding params {emb_params:,} >= {emb_limit:,}"
    assert total_params < tot_limit, f"Total params {total_params:,} >= {tot_limit:,}"

    return {
        "vocab_size": int(spec["vocab_size"]),
        "tabular_input_dim": int(spec["tabular_input_dim"]),
        "embedding_params": emb_params,
        "token_embedding_only": _count_params(model.token_embedding),
        "encoder_params": enc_params,
        "tabular_params": tab_params,
        "fusion_heads_params": fusion_heads_params,
        "total_params": total_params,
        "tabular_only_params": tabular_only_params,
        "embedding_limit": emb_limit,
        "total_limit": tot_limit,
        "fp32_size_mb": round((total_params * 4) / (1024 * 1024), 2),
        "est_onnx_int8_mb": round(total_params / (1024 * 1024), 2),
    }


if __name__ == "__main__":
    summary = compute_param_budget()
    print("=== SafePay Gatekeeper Parameter Budget Audit ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
