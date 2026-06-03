"""
IntelliStock v5 — Temporal Fusion Transformer with cross-attention sentiment
fusion and optional Sector Graph Attention Layer.

Architecture:
  - Variable Selection Networks (VSN) for static and time-varying inputs
  - Gated Residual Networks (GRN)
  - LSTM encoder + Multi-Head Attention decoder (TFT style)
  - Cross-attention: price stream (queries) × sentiment stream (keys+values)
  - Learned gating: g = sigmoid(W * [H_price; H_sent])
  - Optional GATConv sector graph layer on stock-level embeddings
  - Dual output heads: regression + 3-class per horizon
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

try:
    from torch_geometric.nn import GATConv
    _HAS_GEOMETRIC = True
except ImportError:
    _HAS_GEOMETRIC = False

from utils.config import N_FEATURES_V5, SENTIMENT_FEATURE_COLS

# Indices of sentiment features within V5_FEATURE_COLS
_SENT_START = 46  # first 46 are V4 features
_SENT_END   = 54  # 8 sentiment features

TFT_CONFIG = {
    "hidden_size":        128,
    "lstm_layers":        2,
    "dropout":            0.2,
    "attention_head_size": 4,
    "max_encoder_length": 60,
    "learning_rate":      3e-4,
    "batch_size":         16,
    "gradient_clip_val":  1.0,
}


# ── Building blocks ───────────────────────────────────────────────────────────

class GRN(nn.Module):
    """Gated Residual Network (Lim et al., 2021)."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 dropout: float = 0.1, context_dim: int = 0):
        super().__init__()
        self.fc1     = nn.Linear(input_dim + context_dim, hidden_dim)
        self.fc2     = nn.Linear(hidden_dim, output_dim)
        self.gate    = nn.Linear(hidden_dim, output_dim)
        self.ln      = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)
        self.skip    = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass with optional static context."""
        if context is not None:
            x_ctx = torch.cat([x, context], dim=-1)
        else:
            x_ctx = x
        h = F.elu(self.fc1(x_ctx))
        h = self.dropout(h)
        out  = self.fc2(h)
        gate = torch.sigmoid(self.gate(h))
        return self.ln(gate * out + self.skip(x))


class VariableSelectionNetwork(nn.Module):
    """Select and weight input variables (VSN)."""

    def __init__(self, n_vars: int, d_var: int, hidden: int, dropout: float,
                 context_dim: int = 0):
        super().__init__()
        self.grns   = nn.ModuleList([GRN(d_var, hidden, hidden, dropout) for _ in range(n_vars)])
        self.softmax_grn = GRN(n_vars * d_var, hidden, n_vars, dropout, context_dim)

    def forward(self, x: torch.Tensor,
                context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: (B, T, n_vars) or (B, n_vars); returns (B, T, hidden) or (B, hidden)."""
        squeeze = x.dim() == 2
        if squeeze:
            x = x.unsqueeze(1)
        B, T, V = x.shape
        # Per-variable processing
        processed = torch.stack([self.grns[i](x[..., i : i+1].expand(-1, -1, self.grns[i].fc1.in_features))
                                  for i in range(V)], dim=-2)   # (B, T, V, H)
        # Variable weights
        flat = x.reshape(B * T, V)
        ctx  = context.unsqueeze(1).expand(-1, T, -1).reshape(B * T, -1) if context is not None else None
        weights = torch.softmax(self.softmax_grn(flat, ctx).reshape(B, T, V), dim=-1)  # (B, T, V)
        out = (weights.unsqueeze(-1) * processed).sum(dim=-2)   # (B, T, H)
        return out.squeeze(1) if squeeze else out


# ── Main model ────────────────────────────────────────────────────────────────

class IntelliStockTFT(pl.LightningModule):
    """
    IntelliStock v5 Temporal Fusion Transformer.
    Input: (B, 60, 73) feature tensor + (B, 16) static context.
    Output: regression (ret_5d, ret_22d), classification (3-class × 2 horizons).
    """

    def __init__(self, config: dict = TFT_CONFIG, n_features: int = N_FEATURES_V5,
                 n_static: int = 16, use_graph: bool = False):
        super().__init__()
        self.save_hyperparameters()
        H = config["hidden_size"]
        D = config["dropout"]
        L = config["lstm_layers"]

        # ── Input projections ─────────────────────────────────────────────────
        self.price_proj = nn.Linear(n_features - len(SENTIMENT_FEATURE_COLS), H)
        self.sent_proj  = nn.Linear(len(SENTIMENT_FEATURE_COLS), H)

        # ── Static context encoder ────────────────────────────────────────────
        self.static_grn = GRN(n_static, H, H, D)

        # ── Price stream LSTM ─────────────────────────────────────────────────
        self.price_lstm = nn.LSTM(H, H, num_layers=L, batch_first=True,
                                  dropout=D if L > 1 else 0.0, bidirectional=False)

        # ── Sentiment stream BiLSTM ───────────────────────────────────────────
        self.sent_bilstm = nn.LSTM(H, H // 2, num_layers=1, batch_first=True,
                                   bidirectional=True)

        # ── Cross-attention: price queries, sentiment keys/values ─────────────
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=H, num_heads=config["attention_head_size"],
            dropout=D, batch_first=True,
        )

        # ── Learned gating ────────────────────────────────────────────────────
        self.gate_fc = nn.Linear(2 * H, H)

        # ── Self-attention decoder ────────────────────────────────────────────
        self.self_attn = nn.MultiheadAttention(
            embed_dim=H, num_heads=config["attention_head_size"],
            dropout=D, batch_first=True,
        )
        self.attn_grn  = GRN(H, H, H, D)
        self.final_grn = GRN(H, H, H, D)

        # ── Output heads ──────────────────────────────────────────────────────
        self.reg_head_5d  = nn.Linear(H, 1)
        self.reg_head_22d = nn.Linear(H, 1)
        self.cls_head_5d  = nn.Linear(H, 3)
        self.cls_head_22d = nn.Linear(H, 3)

        # ── Graph attention (optional) ────────────────────────────────────────
        self.use_graph = use_graph and _HAS_GEOMETRIC
        if self.use_graph:
            self.gat = GATConv(H, H, heads=1, concat=False, dropout=D)

        self.ln_final = nn.LayerNorm(H)
        self.dropout  = nn.Dropout(D)
        self.lr       = config["learning_rate"]

    def _split_features(self, x: torch.Tensor) -> tuple:
        """Split (B, T, 73) into price stream and sentiment stream."""
        price = torch.cat([x[:, :, :_SENT_START], x[:, :, _SENT_END:]], dim=-1)
        sent  = x[:, :, _SENT_START:_SENT_END]
        return price, sent

    def forward(self, x: torch.Tensor,
                static: Optional[torch.Tensor] = None,
                edge_index: Optional[torch.Tensor] = None,
                edge_weight: Optional[torch.Tensor] = None) -> dict:
        """
        x:      (B, T, 73)
        static: (B, 16) — sector one-hot + market-cap + beta buckets
        """
        price_x, sent_x = self._split_features(x)

        # Static context
        h_static = self.static_grn(static) if static is not None else None

        # Project inputs
        H_price_in = self.price_proj(price_x)   # (B, T, H)
        H_sent_in  = self.sent_proj(sent_x)      # (B, T, H)

        # Price LSTM
        H_price, _ = self.price_lstm(H_price_in)  # (B, T, H)

        # Sentiment BiLSTM
        H_sent, _  = self.sent_bilstm(H_sent_in)  # (B, T, H)

        # Cross-attention: price attends to sentiment
        H_cross, _ = self.cross_attn(H_price, H_sent, H_sent)  # (B, T, H)

        # Learned gating
        g = torch.sigmoid(self.gate_fc(torch.cat([H_price, H_cross], dim=-1)))
        H_fused = g * H_cross + (1 - g) * H_price  # (B, T, H)

        # Self-attention decoder
        H_attn, _ = self.self_attn(H_fused, H_fused, H_fused)
        H_attn     = self.attn_grn(H_attn + H_fused)

        # Final GRN
        H_final = self.final_grn(H_attn)
        H_final = self.ln_final(H_final)

        # Use last time step for prediction
        h_last = H_final[:, -1, :]   # (B, H)

        # Optional graph attention across stocks
        if self.use_graph and edge_index is not None:
            h_last = h_last + self.gat(h_last, edge_index,
                                        edge_attr=edge_weight)

        return {
            "reg_5d":  self.reg_head_5d(h_last).squeeze(-1),
            "reg_22d": self.reg_head_22d(h_last).squeeze(-1),
            "cls_5d":  self.cls_head_5d(h_last),
            "cls_22d": self.cls_head_22d(h_last),
            "embedding": h_last,
        }

    # ── Loss ──────────────────────────────────────────────────────────────────

    def _focal_loss(self, logits: torch.Tensor, targets: torch.Tensor,
                    gamma: float = 2.0) -> torch.Tensor:
        """Focal loss with class weights to handle neutral-heavy imbalance."""
        # down=0 (~8%), neutral=1 (~83%), up=2 (~9%) → upweight minority classes
        weight = torch.tensor([8.0, 0.2, 8.0], device=logits.device, dtype=logits.dtype)
        ce   = F.cross_entropy(logits, targets, weight=weight, reduction="none", label_smoothing=0.05)
        p_t  = torch.exp(-ce)
        return ((1 - p_t) ** gamma * ce).mean()

    def _v5_loss(self, out: dict, reg_true_5d: torch.Tensor,
                 reg_true_22d: torch.Tensor, cls_true_5d: torch.Tensor,
                 cls_true_22d: torch.Tensor) -> torch.Tensor:
        """Focal classification loss only (reg targets are placeholder zeros)."""
        loss_cls = (self._focal_loss(out["cls_5d"],  cls_true_5d) +
                    self._focal_loss(out["cls_22d"], cls_true_22d))
        return loss_cls

    # ── Lightning methods ─────────────────────────────────────────────────────

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        """Single training step."""
        out  = self(batch["x"], batch.get("static"))
        loss = self._v5_loss(out, batch["ret_5d"], batch["ret_22d"],
                             batch["label_5d"], batch["label_22d"])
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        """Single validation step."""
        out  = self(batch["x"], batch.get("static"))
        loss = self._v5_loss(out, batch["ret_5d"], batch["ret_22d"],
                             batch["label_5d"], batch["label_22d"])
        preds_5d = out["cls_5d"].argmax(dim=-1)
        acc_5d   = (preds_5d == batch["label_5d"]).float().mean()
        self.log("val_loss",   loss,   prog_bar=True)
        self.log("val_acc_5d", acc_5d, prog_bar=True)

    def configure_optimizers(self):
        """AdamW with cosine LR schedule."""
        opt = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
        return [opt], [sched]


# ── Sector Graph Attention Layer (standalone) ─────────────────────────────────

class SectorGraphAttentionLayer(nn.Module):
    """
    One round of graph attention over stock-level embeddings.
    H_final = H + GAT(H, edge_index, edge_weight).
    """

    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        if not _HAS_GEOMETRIC:
            raise ImportError("torch_geometric is required for graph attention.")
        self.gat = GATConv(hidden_dim, hidden_dim, heads=1, concat=False,
                           dropout=dropout, edge_dim=1)
        self.ln  = nn.LayerNorm(hidden_dim)

    def forward(self, H: torch.Tensor,
                edge_index: torch.Tensor,
                edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        """H: (n_stocks, d); returns updated (n_stocks, d)."""
        ew = edge_weight.unsqueeze(-1) if edge_weight is not None else None
        return self.ln(H + self.gat(H, edge_index, edge_attr=ew))
