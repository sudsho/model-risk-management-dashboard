"""Data loaders. Keep it boring - Pandas, no fancy caching."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

GMSC_TARGET = "SeriousDlqin2yrs"

GMSC_FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]


def load_gmsc(path: str | Path = "data/raw/gmsc/cs-training.csv") -> pd.DataFrame:
    """Load the Give-Me-Some-Credit training file.

    If the real Kaggle CSV is not present, fall back to a synthetic dataset
    with the same schema and a comparable default rate so the whole MRM
    pipeline (train, validate, challenger, drift) runs with zero downloads.
    Set MRM_SYNTHETIC=0 to force the real file and raise if it is missing.
    """
    p = Path(path)
    if not p.exists():
        import os

        if os.getenv("MRM_SYNTHETIC", "1") == "0":
            raise FileNotFoundError(
                f"{p} not found. Download the Kaggle GMSC cs-training.csv "
                "or unset MRM_SYNTHETIC to use synthetic data."
            )
        return make_synthetic_gmsc()
    df = pd.read_csv(p)
    # first column is an unnamed index in the Kaggle file
    if df.columns[0].startswith("Unnamed"):
        df = df.drop(columns=[df.columns[0]])
    return df


def make_synthetic_gmsc(n: int = 20000, seed: int = 7) -> pd.DataFrame:
    """Generate a GMSC-shaped credit dataset with a realistic ~6.7% default rate.

    Default probability is driven by a latent logit of the same risk drivers a
    real scorecard uses (utilization, delinquency counts, debt ratio, age,
    income), so a fitted model reaches AUC in the ~0.80 range, like the real
    data. Not for research claims, only to make the repo runnable offline.
    """
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(52, 14, n), 21, 95).round().astype(int)
    util = np.clip(rng.gamma(1.4, 0.25, n), 0, 5)
    debt_ratio = np.clip(rng.gamma(2.0, 0.18, n), 0, 3)
    income = np.clip(rng.lognormal(8.6, 0.6, n), 0, None).round()
    open_lines = rng.poisson(8, n)
    real_estate = rng.poisson(1, n)
    dependents = rng.poisson(0.8, n)
    late_30_59 = rng.poisson(0.25, n)
    late_60_89 = rng.poisson(0.10, n)
    late_90 = rng.poisson(0.08, n)

    # Latent risk logit: higher utilization, more delinquencies, high debt
    # ratio and younger age push default up; higher income pulls it down.
    logit = (
        -3.4
        + 0.85 * util
        + 0.55 * late_30_59
        + 0.75 * late_60_89
        + 1.05 * late_90
        + 0.45 * debt_ratio
        - 0.018 * (age - 45)
        - 0.30 * (np.log1p(income) - 8.6)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    target = (rng.uniform(size=n) < prob).astype(int)

    # Inject the missingness the real file has, so preprocessing is exercised.
    income_obs = income.astype(float)
    income_obs[rng.uniform(size=n) < 0.20] = np.nan
    dependents_obs = dependents.astype(float)
    dependents_obs[rng.uniform(size=n) < 0.026] = np.nan

    return pd.DataFrame(
        {
            "SeriousDlqin2yrs": target,
            "RevolvingUtilizationOfUnsecuredLines": util,
            "age": age,
            "NumberOfTime30-59DaysPastDueNotWorse": late_30_59,
            "DebtRatio": debt_ratio,
            "MonthlyIncome": income_obs,
            "NumberOfOpenCreditLinesAndLoans": open_lines,
            "NumberOfTimes90DaysLate": late_90,
            "NumberRealEstateLoansOrLines": real_estate,
            "NumberOfTime60-89DaysPastDueNotWorse": late_60_89,
            "NumberOfDependents": dependents_obs,
        }
    )


def preprocess_gmsc(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Median-impute known missing columns.
    for col in ("MonthlyIncome", "NumberOfDependents"):
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    # Cap outrageous DebtRatio / revolving values.
    if "DebtRatio" in df.columns:
        df["DebtRatio"] = df["DebtRatio"].clip(upper=df["DebtRatio"].quantile(0.995))
    if "RevolvingUtilizationOfUnsecuredLines" in df.columns:
        df["RevolvingUtilizationOfUnsecuredLines"] = (
            df["RevolvingUtilizationOfUnsecuredLines"].clip(0, 5)
        )
    return df


def train_holdout_split(
    df: pd.DataFrame, seed: int = 7, holdout_frac: float = 0.2
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    cut = int(len(df) * (1 - holdout_frac))
    train = df.iloc[idx[:cut]].reset_index(drop=True)
    holdout = df.iloc[idx[cut:]].reset_index(drop=True)
    return train, holdout
