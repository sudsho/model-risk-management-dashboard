"""Train the champion scorecard and log to MLflow."""
from __future__ import annotations

import argparse
import os

import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

from models.credit_scorecard.model import fit as fit_champion
from src.mrm.data import GMSC_TARGET, load_gmsc, preprocess_gmsc, train_holdout_split


def ks_stat(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Kolmogorov-Smirnov separation between goods and bads."""
    from scipy.stats import ks_2samp
    good = y_score[y_true == 0]
    bad = y_score[y_true == 1]
    if len(good) == 0 or len(bad) == 0:
        return 0.0
    return float(ks_2samp(good, bad).statistic)


def main(csv_path: str, C: float, experiment: str) -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
    mlflow.set_experiment(experiment)

    df = preprocess_gmsc(load_gmsc(csv_path))
    train, holdout = train_holdout_split(df, seed=7)

    with mlflow.start_run(run_name="champion-logreg"):
        artifact = fit_champion(train, C=C)
        proba = artifact.predict_proba(holdout)
        y = holdout[GMSC_TARGET].astype(int).values

        auc = roc_auc_score(y, proba)
        ks = ks_stat(y, proba)
        brier = brier_score_loss(y, proba)

        mlflow.log_param("model", "logreg")
        mlflow.log_param("C", C)
        mlflow.log_metric("auc", auc)
        mlflow.log_metric("ks", ks)
        mlflow.log_metric("brier", brier)
        mlflow.sklearn.log_model(artifact.pipeline, artifact_path="model")

        print(f"champion  auc={auc:.4f}  ks={ks:.4f}  brier={brier:.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/raw/gmsc/cs-training.csv")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--experiment", default="credit_scorecard")
    args = p.parse_args()
    main(args.csv, args.C, args.experiment)
