"""Champion: a plain logistic-regression scorecard on GMSC.

Kept deliberately simple. The point of this repo is MRM, not squeezing
the last basis point out of AUC.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.mrm.data import GMSC_FEATURES, GMSC_TARGET


@dataclass
class ChampionArtifact:
    pipeline: Pipeline
    features: list[str]
    threshold: float = 0.5

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.features]
        return self.pipeline.predict_proba(X)[:, 1]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df) >= self.threshold).astype(int)


def build_pipeline(C: float = 1.0) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=C, max_iter=1000, solver="lbfgs")),
        ]
    )


def fit(df: pd.DataFrame, C: float = 1.0) -> ChampionArtifact:
    X = df[GMSC_FEATURES]
    y = df[GMSC_TARGET].astype(int)
    pipe = build_pipeline(C=C)
    pipe.fit(X, y)
    return ChampionArtifact(pipeline=pipe, features=list(GMSC_FEATURES))
