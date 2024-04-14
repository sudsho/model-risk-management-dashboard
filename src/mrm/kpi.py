"""Business KPI helpers for credit-decisioning models.

Kept separate from challenger.py so the same KPI functions can be
reused by validation reports and dashboard views.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DecileTable:
    decile: list[int]
    n: list[int]
    bad_rate: list[float]
    cum_bad_pct: list[float]
    lift: list[float]


def gains_table(y_true: np.ndarray, y_score: np.ndarray) -> DecileTable:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(y_score)
    order = np.argsort(-s)  # highest risk first
    y_ord = y[order]
    n = len(y_ord)
    bins = np.array_split(np.arange(n), 10)
    total_bad = y.sum() or 1

    decile, ns, bads, cum, lifts = [], [], [], [], []
    running = 0
    base_rate = y.mean() or 1e-9
    for i, bi in enumerate(bins, 1):
        chunk = y_ord[bi]
        bad = chunk.sum()
        running += int(bad)
        decile.append(i)
        ns.append(int(len(chunk)))
        bads.append(float(bad / max(len(chunk), 1)))
        cum.append(float(running / total_bad))
        lifts.append(float((bad / max(len(chunk), 1)) / base_rate))
    return DecileTable(decile, ns, bads, cum, lifts)


def approval_and_loss(
    y_true: np.ndarray,
    y_score: np.ndarray,
    cutoff: float,
    loss_given_default: float = 1.0,
    revenue_per_good: float = 0.10,
) -> dict:
    """A trivial P&L: approve if score < cutoff, take LGD on defaulters,
    take revenue on approved goods.
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(y_score)
    approve = s < cutoff
    n_appr = int(approve.sum())
    goods = int(((approve) & (y == 0)).sum())
    bads = int(((approve) & (y == 1)).sum())
    return {
        "cutoff": cutoff,
        "n_approved": n_appr,
        "approval_rate": float(approve.mean()),
        "revenue": float(goods * revenue_per_good),
        "expected_loss": float(bads * loss_given_default),
        "net_pnl": float(goods * revenue_per_good - bads * loss_given_default),
    }
