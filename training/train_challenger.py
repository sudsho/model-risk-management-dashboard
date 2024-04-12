"""Train the XGBoost challenger and log to MLflow."""
from __future__ import annotations

import argparse
import os

import mlflow
import mlflow.xgboost
from sklearn.metrics import brier_score_loss, roc_auc_score

from models.xgb_challenger.model import fit as fit_challenger
from src.mrm.data import GMSC_TARGET, load_gmsc, preprocess_gmsc, train_holdout_split


def main(csv_path: str, n_estimators: int, experiment: str) -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
    mlflow.set_experiment(experiment)

    df = preprocess_gmsc(load_gmsc(csv_path))
    train, holdout = train_holdout_split(df, seed=7)

    with mlflow.start_run(run_name="challenger-xgb"):
        art = fit_challenger(train, n_estimators=n_estimators)
        proba = art.predict_proba(holdout)
        y = holdout[GMSC_TARGET].astype(int).values

        auc = roc_auc_score(y, proba)
        brier = brier_score_loss(y, proba)

        mlflow.log_param("model", "xgboost")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_metric("auc", auc)
        mlflow.log_metric("brier", brier)
        mlflow.xgboost.log_model(art.booster, artifact_path="model")

        print(f"challenger  auc={auc:.4f}  brier={brier:.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/raw/gmsc/cs-training.csv")
    p.add_argument("--n-estimators", type=int, default=300)
    p.add_argument("--experiment", default="credit_scorecard")
    args = p.parse_args()
    main(args.csv, args.n_estimators, args.experiment)
