import argparse
from pathlib import Path
import sys

# Ensure 'src' is on sys.path when running as a script
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd

from ml_project.utils import load_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run predictions on a CSV using a saved model")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--input-csv", type=str, required=True)
    parser.add_argument("--output-csv", type=str, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    model = load_model(args.model_path)
    df = pd.read_csv(args.input_csv)
    preds = model.predict(df)
    out = df.copy()
    out["prediction"] = preds
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_csv, index=False)
    print("Saved:", args.output_csv)


if __name__ == "__main__":
    main()


