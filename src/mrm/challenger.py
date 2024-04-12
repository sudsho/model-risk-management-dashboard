"""Champion vs challenger comparison.

Runs both models over the same holdout and reports:
  - AUC / KS / Brier for each
  - AUC lift (challenger - champion)
  - DeLong-style bootstrap CI for the AUC difference
  - Business KPI: approval rate + expected loss at a fixed cutoff
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score


def _ks(y_true: np.ndarray, y_score: np.ndarray) -> float:
    from scipy.stats import ks_2samp
    g = y_score[y_true == 0]
    b = y_score[y_true == 1]
    if len(g) == 0 or len(b) == 0:
        return 0.0
    return float(ks_2samp(g, b).statistic)


@dataclass
class ChallengerReport:
    champion_auc: float
    challenger_auc: float
    auc_lift: float
    auc_diff_ci: tuple[float, float]
    p_value: float
    champion_ks: float
    challenger_ks: float
    champion_brier: float
    challenger_brier: float
    approval_rate_champion: float
    approval_rate_challenger: float
    expected_loss_champion: float
    expected_loss_challenger: float
    verdict: str

    def to_dict(self) -> dict:
        d = asdict(self)
        d["auc_diff_ci"] = list(self.auc_diff_ci)
        return d


def compare(
    y_true: np.ndarray,
    champion_score: np.ndarray,
    challenger_score: np.ndarray,
    cutoff: float = 0.5,
    loss_given_default: float = 1.0,
    n_bootstrap: int = 500,
    seed: int = 7,
) -> ChallengerReport:
    """Run the full champion-vs-challenger comparison."""
    return _run(
        y_true=y_true,
        champion_score=champion_score,
        challenger_score=challenger_score,
        cutoff=cutoff,
        lgd=loss_given_default,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )


def _run(
    y_true, champion_score, challenger_score, cutoff, lgd, n_bootstrap, seed
) -> ChallengerReport:
    y = np.asarray(y_true).astype(int)
    sc_a = np.asarray(champion_score)
    sc_b = np.asarray(challenger_score)

    auc_a = float(roc_auc_score(y, sc_a))
    auc_b = float(roc_auc_score(y, sc_b))

    # bootstrap CI + p-value for the AUC diff
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_bootstrap, dtype=float)
    n = len(y)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yi = y[idx]
        if len(np.unique(yi)) < 2:
            diffs[i] = 0.0
            continue
        diffs[i] = roc_auc_score(yi, sc_b[idx]) - roc_auc_score(yi, sc_a[idx])
    lo = float(np.percentile(diffs, 2.5))
    hi = float(np.percentile(diffs, 97.5))
    # two-sided p: share of bootstrap draws with sign opposite to observed
    obs = auc_b - auc_a
    p_val = float(np.mean(np.sign(diffs) != np.sign(obs))) if obs != 0 else 1.0

    # business KPI: approval means "predicted-good" i.e. score < cutoff
    approve_a = sc_a < cutoff
    approve_b = sc_b < cutoff
    ar_a = float(approve_a.mean())
    ar_b = float(approve_b.mean())
    el_a = float(y[approve_a].sum() * lgd) if approve_a.sum() > 0 else 0.0
    el_b = float(y[approve_b].sum() * lgd) if approve_b.sum() > 0 else 0.0

    verdict = "pass"
    if auc_b < auc_a - 0.01:
        verdict = "fail"  # challenger materially worse
    elif p_val > 0.10 and auc_b <= auc_a:
        verdict = "warn"

    return ChallengerReport(
        champion_auc=auc_a,
        challenger_auc=auc_b,
        auc_lift=obs,
        auc_diff_ci=(lo, hi),
        p_value=p_val,
        champion_ks=_ks(y, sc_a),
        challenger_ks=_ks(y, sc_b),
        champion_brier=float(brier_score_loss(y, sc_a)),
        challenger_brier=float(brier_score_loss(y, sc_b)),
        approval_rate_champion=ar_a,
        approval_rate_challenger=ar_b,
        expected_loss_champion=el_a,
        expected_loss_challenger=el_b,
        verdict=verdict,
    )
