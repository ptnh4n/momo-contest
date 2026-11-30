"""
model.py — Kiến trúc Factorized Embedding Dual-Branch Gatekeeper (<20M tham số)
và biến thể Tabular-Only phục vụ Ablation Study (T11).

Thiết kế Transformer Encoder tường minh (q_proj/k_proj/v_proj/out_proj + additive attention bias)
để tránh 2 lỗi của nn.TransformerEncoder / nn.MultiheadAttention:
1. copy.deepcopy làm 4 tầng Encoder khởi tạo trọng số giống hệt nhau.
2. TorchScript ONNX export (dynamo=False) hardcode seq_len/batch_size trong Reshape_4
   và gây sai số lượng tử hóa INT8 lớn.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention thuần tensor ops, xuất ONNX dynamic seq_len/batch ổn định."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) phải chia hết cho num_heads ({num_heads}).")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias
        probs = self.attn_dropout(torch.softmax(scores, dim=-1))
        ctx = torch.matmul(probs, v).transpose(1, 2).reshape(bsz, seq_len, self.hidden_dim)
        return self.out_proj(ctx)


class PreNormTransformerLayer(nn.Module):
    """Pre-LayerNorm Transformer Encoder layer (GELU FFN)."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.self_attn = MultiHeadSelfAttention(hidden_dim, num_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(hidden_dim)
        self.linear1 = nn.Linear(hidden_dim, ffn_dim)
        self.drop_ff = nn.Dropout(dropout)
        self.linear2 = nn.Linear(ffn_dim, hidden_dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        x = x + self.drop1(self.self_attn(self.norm1(x), attn_bias))
        ff = self.linear2(self.drop_ff(F.gelu(self.linear1(self.norm2(x)))))
        x = x + self.drop2(ff)
        return x


class TransformerEncoderStack(nn.Module):
    """Chồng N lớp Pre-LN Transformer độc lập với final LayerNorm."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        ffn_dim: int,
        num_layers: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                PreNormTransformerLayer(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # attention_mask: (B, L) với 1=valid, 0=pad -> additive bias (B, 1, 1, L)
        attn_bias = (1.0 - attention_mask.to(x.dtype)) * (-10000.0)
        attn_bias = attn_bias.unsqueeze(1).unsqueeze(2)
        for layer in self.layers:
            x = layer(x, attn_bias)
        return self.norm(x)


def _init_transformer_weights(module: nn.Module, num_layers: int) -> None:
    residual_scale = 0.02 / math.sqrt(2.0 * max(1, num_layers))
    for name, mod in module.named_modules():
        if isinstance(mod, nn.Linear):
            std = residual_scale if (name.endswith("out_proj") or name.endswith("linear2")) else 0.02
            nn.init.normal_(mod.weight, mean=0.0, std=std)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        elif isinstance(mod, nn.Embedding):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)
            if mod.padding_idx is not None:
                with torch.no_grad():
                    mod.weight[mod.padding_idx].zero_()
        elif isinstance(mod, nn.LayerNorm):
            nn.init.ones_(mod.weight)
            nn.init.zeros_(mod.bias)


class SafePayGatekeeper(nn.Module):
    """Factorized Embedding Dual-Branch Gatekeeper (<20M params)."""

    def __init__(self, spec: dict[str, Any], dropout: float = 0.1) -> None:
        super().__init__()
        self.vocab_size = int(spec["vocab_size"])
        self.embed_dim = int(spec["embed_dim"])
        self.hidden_dim = int(spec["hidden_dim"])
        self.num_layers = int(spec["num_layers"])
        self.num_heads = int(spec["num_heads"])
        self.ffn_dim = int(spec["ffn_dim"])
        self.max_length = int(spec["max_length"])
        self.token_type_vocab_size = int(spec.get("token_type_vocab_size", 2))
        self.tabular_input_dim = int(spec["tabular_input_dim"])
        self.tabular_hidden_dim = int(spec["tabular_hidden_dim"])
        self.tabular_output_dim = int(spec["tabular_output_dim"])
        self.fusion_dim = int(spec["fusion_dim"])
        self.num_classes = int(spec["num_classes"])
        self.dropout_rate = float(dropout)

        # Text Branch (Factorized Embedding ALBERT-style)
        self.token_embedding = nn.Embedding(self.vocab_size, self.embed_dim, padding_idx=0)
        self.embed_proj = nn.Linear(self.embed_dim, self.hidden_dim)
        self.position_embedding = nn.Embedding(self.max_length, self.hidden_dim)
        self.token_type_embedding = nn.Embedding(self.token_type_vocab_size, self.hidden_dim)
        self.embed_norm = nn.LayerNorm(self.hidden_dim)
        self.embed_dropout = nn.Dropout(self.dropout_rate)

        self.encoder = TransformerEncoderStack(
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            ffn_dim=self.ffn_dim,
            num_layers=self.num_layers,
            dropout=self.dropout_rate,
        )

        # Tabular & Behavioral Branch
        self.tabular_mlp = nn.Sequential(
            nn.Linear(self.tabular_input_dim, self.tabular_hidden_dim),
            nn.LayerNorm(self.tabular_hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.tabular_hidden_dim, self.tabular_output_dim),
        )

        # Fusion & Multi-Task Heads
        self.fusion_norm = nn.LayerNorm(self.fusion_dim)
        self.decision_head = nn.Linear(self.fusion_dim, self.num_classes)
        self.risk_head = nn.Linear(self.fusion_dim, 1)

        _init_transformer_weights(self, self.num_layers)

    def forward_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
        tabular_features: torch.Tensor,
        tab_drop_prob: float = 0.0,
        tab_keep_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Trả về (logits, risk_logit, h_text, h_tab) phục vụ train AMP & auxiliary text head."""
        batch_size, seq_len = input_ids.shape
        pos_ids = (
            torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
            .unsqueeze(0)
            .expand(batch_size, seq_len)
        )

        tok_emb = self.embed_proj(self.token_embedding(input_ids))
        x = tok_emb + self.position_embedding(pos_ids) + self.token_type_embedding(token_type_ids)
        x = self.embed_dropout(self.embed_norm(x))

        encoded = self.encoder(x, attention_mask)

        mask_f = attention_mask.unsqueeze(-1).to(encoded.dtype)
        h_text = (encoded * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-6)
        h_tab = self.tabular_mlp(tabular_features)

        if self.training and tab_keep_mask is not None:
            h_tab_fused = h_tab * tab_keep_mask.to(dtype=h_tab.dtype)
        elif self.training and tab_drop_prob > 0.0:
            keep_mask = (
                torch.rand((batch_size, 1), device=h_tab.device, dtype=h_tab.dtype) >= tab_drop_prob
            ).to(h_tab.dtype)
            h_tab_fused = h_tab * keep_mask
        else:
            h_tab_fused = h_tab

        h_fused = self.fusion_norm(torch.cat([h_text, h_tab_fused], dim=-1))
        logits = self.decision_head(h_fused)
        risk_logit = self.risk_head(h_fused)
        return logits, risk_logit, h_text, h_tab

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
        tabular_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, risk_logit, _, _ = self.forward_features(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            tabular_features=tabular_features,
            tab_drop_prob=0.0,
        )
        return logits, torch.sigmoid(risk_logit)


class TabularOnlyGatekeeper(nn.Module):
    """Mô hình Tabular-Only đối chứng cho Ablation Study (T11)."""

    def __init__(self, spec: dict[str, Any], dropout: float = 0.1) -> None:
        super().__init__()
        self.tabular_input_dim = int(spec["tabular_input_dim"])
        self.tabular_hidden_dim = int(spec["tabular_hidden_dim"])
        self.tabular_output_dim = int(spec["tabular_output_dim"])
        self.num_classes = int(spec["num_classes"])

        self.tabular_mlp = nn.Sequential(
            nn.Linear(self.tabular_input_dim, self.tabular_hidden_dim),
            nn.LayerNorm(self.tabular_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.tabular_hidden_dim, self.tabular_output_dim),
        )
        self.out_norm = nn.LayerNorm(self.tabular_output_dim)
        self.decision_head = nn.Linear(self.tabular_output_dim, self.num_classes)
        self.risk_head = nn.Linear(self.tabular_output_dim, 1)

        _init_transformer_weights(self, num_layers=1)

    def forward_logits(self, tabular_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.out_norm(self.tabular_mlp(tabular_features))
        return self.decision_head(h), self.risk_head(h)

    def forward(self, tabular_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, risk_logit = self.forward_logits(tabular_features)
        return logits, torch.sigmoid(risk_logit)
