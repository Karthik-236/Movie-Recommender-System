import argparse
from pathlib import Path
import sys

# Ensure 'src' is on sys.path when running as a script
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

from ml_project.config import ModelConfig, TrainingConfig
from ml_project.data import load_default_dataset
from ml_project.features import build_preprocess_pipeline
from ml_project.model import build_model
from ml_project.utils import ensure_dir, save_json, save_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a classifier with CV tuning")
    parser.add_argument("--model", choices=["random_forest", "logistic_regression"], default="random_forest")
    parser.add_argument("--output-dir", type=str, default="artifacts/default")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--scoring", type=str, default="roc_auc")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)

    X, y = load_default_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    preprocess = build_preprocess_pipeline(feature_names=list(X.columns))

    model_cfg = ModelConfig(model_name=args.model, random_state=args.seed)
    train_cfg = TrainingConfig(
        test_size=args.test_size,
        cv_folds=args.cv_folds,
        scoring=args.scoring,
        save_dir=str(out_dir),
        model_config=model_cfg,
        seed=args.seed,
    )

    _, tuner = build_model(
        preprocessor=preprocess,
        model_config=model_cfg,
        scoring=train_cfg.scoring,
        cv_folds=train_cfg.cv_folds,
        n_jobs=-1,
    )

    tuner.fit(X_train, y_train)

    y_pred = tuner.predict(X_test)
    y_proba = getattr(tuner, "predict_proba", None)
    roc_auc = None
    if y_proba is not None:
        proba = tuner.predict_proba(X_test)[:, 1]
        roc_auc = float(roc_auc_score(y_test, proba))

    report = classification_report(y_test, y_pred, output_dict=True)

    # Save artifacts
    save_model(tuner.best_estimator_, Path(out_dir) / "model.joblib")
    metrics = {"roc_auc": roc_auc, "classification_report": report, "best_params": tuner.best_params_}
    save_json(metrics, Path(out_dir) / "metrics.json")

    # Save a sample CSV template for predictions
    sample = X_test.head(10)
    sample.to_csv(Path(out_dir) / "example_samples.csv", index=False)

    print("Best params:", tuner.best_params_)
    print("Saved model to:", Path(out_dir) / "model.joblib")
    if roc_auc is not None:
        print("Test ROC AUC:", roc_auc)
    print("Classification report saved to metrics.json")


if __name__ == "__main__":
    main()


