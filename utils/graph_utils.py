"""
IntelliStock v5 — Sector-correlation graph builder for GATConv.
Builds dynamic edge_index / edge_weight tensors from sector membership
and rolling pairwise return correlations.
"""
from __future__ import annotations

import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data, Batch

from utils.config import SECTOR_MAP

# ── Static sector edges ───────────────────────────────────────────────────────

def build_sector_edges(tickers: list[str]) -> torch.Tensor:
    """Return edge_index tensor (2, E) for all same-sector ticker pairs."""
    edges: list[list[int]] = []
    for i, t1 in enumerate(tickers):
        for j, t2 in enumerate(tickers):
            if i != j and SECTOR_MAP.get(t1) == SECTOR_MAP.get(t2):
                edges.append([i, j])
    if not edges:
        return torch.zeros((2, 0), dtype=torch.long)
    return torch.tensor(edges, dtype=torch.long).t().contiguous()




def build_correlation_edges(
    returns_df: pd.DataFrame,
    tickers: list[str],
    window: int = 60,
    threshold: float = 0.4,
    date: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build dynamic correlation-weighted edges for date `date`.
    Uses only the `window` trading days BEFORE `date` to avoid leakage.
    Returns (edge_index, edge_weight).
    """
    if date is not None:
        loc = returns_df.index.get_loc(date)
        window_returns = returns_df.iloc[max(0, loc - window) : loc]
    else:
        window_returns = returns_df.tail(window)

    available = [t for t in tickers if t in window_returns.columns]
    if len(available) < 2:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros(0)

    corr = window_returns[available].corr().values
    n = len(available)
    ticker_idx = {t: i for i, t in enumerate(tickers)}

    edges: list[list[int]] = []
    weights: list[float] = []
    for i in range(n):
        for j in range(n):
            if i != j and abs(corr[i, j]) > threshold:
                global_i = ticker_idx.get(available[i], -1)
                global_j = ticker_idx.get(available[j], -1)
                if global_i >= 0 and global_j >= 0:
                    edges.append([global_i, global_j])
                    weights.append(float(corr[i, j]))

    if not edges:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros(0)

    edge_index  = torch.tensor(edges,   dtype=torch.long).t().contiguous()
    edge_weight = torch.tensor(weights, dtype=torch.float)
    return edge_index, edge_weight


# ── Combined graph ────────────────────────────────────────────────────────────

def build_stock_graph(
    tickers: list[str],
    returns_df: pd.DataFrame | None = None,
    date: str | None = None,
    corr_threshold: float = 0.4,
) -> Data:
    """
    Build a PyG Data object combining sector + correlation edges.
    Node features are not set here (filled by the model from embeddings).
    """
    sector_ei = build_sector_edges(tickers)

    if returns_df is not None and len(tickers) > 0:
        corr_ei, corr_ew = build_correlation_edges(
            returns_df, tickers, date=date, threshold=corr_threshold
        )
        if sector_ei.shape[1] > 0 and corr_ei.shape[1] > 0:
            edge_index  = torch.cat([sector_ei, corr_ei], dim=1)
            # Sector edges get weight 1.0
            sector_ew   = torch.ones(sector_ei.shape[1])
            edge_weight = torch.cat([sector_ew, corr_ew])
        elif corr_ei.shape[1] > 0:
            edge_index, edge_weight = corr_ei, corr_ew
        else:
            edge_index  = sector_ei
            edge_weight = torch.ones(sector_ei.shape[1])
    else:
        edge_index  = sector_ei
        edge_weight = torch.ones(sector_ei.shape[1])

    return Data(
        num_nodes=len(tickers),
        edge_index=edge_index,
        edge_attr=edge_weight,
    )
