"""XGBoost challenger to the logreg champion."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb

from src.mrm.data import GMSC_FEATURES, GMSC_TARGET


@dataclass
class ChallengerArtifact:
    booster: xgb.XGBClassifier
    features: list[str]
    threshold: float = 0.5

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.booster.predict_proba(df[self.features])[:, 1]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df) >= self.threshold).astype(int)


def fit(
    df: pd.DataFrame,
    n_estimators: int = 300,
    max_depth: int = 5,
    learning_rate: float = 0.05,
) -> ChallengerArtifact:
    X = df[GMSC_FEATURES]
    y = df[GMSC_TARGET].astype(int)
    clf = xgb.XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        n_jobs=-1,
    )
    clf.fit(X, y)
    return ChallengerArtifact(booster=clf, features=list(GMSC_FEATURES))
