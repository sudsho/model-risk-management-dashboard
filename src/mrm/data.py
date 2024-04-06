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
    df = pd.read_csv(path)
    # first column is an unnamed index in the Kaggle file
    if df.columns[0].startswith("Unnamed"):
        df = df.drop(columns=[df.columns[0]])
    return df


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
