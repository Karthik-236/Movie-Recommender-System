import argparse
from pathlib import Path
import sys

# Ensure 'src' is on sys.path when running as a script
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from ml_project.data import load_default_dataset
from ml_project.utils import load_model, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved model on the default test split")
    parser.add_argument("--model-path", type=str, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    model = load_model(args.model_path)

    X, y = load_default_dataset()
    y_pred = model.predict(X)

    metrics = {
        "classification_report": classification_report(y, y_pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
    }

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[:, 1]
        metrics["roc_auc_full_dataset"] = float(roc_auc_score(y, proba))

    out_path = Path(args.model_path).parent / "eval_full_dataset.json"
    save_json(metrics, out_path)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()


