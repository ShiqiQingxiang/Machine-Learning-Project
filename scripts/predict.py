from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src.data_pipeline import LABEL_COLUMN, clean_chunk, model_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a saved CIC-IDS2017 classifier on flow CSV data."
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--metadata",
        type=Path,
        default=PROJECT_DIR / "models" / "model_metadata.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = joblib.load(args.model)
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    model_name = (
        metadata["final_model"]
        if args.model.name == "final_model.joblib"
        else args.model.stem
    )
    threshold = float(metadata["thresholds"][model_name])

    output_parts = []
    for raw_chunk in pd.read_csv(args.input, chunksize=100_000, low_memory=False):
        chunk = clean_chunk(raw_chunk)
        probabilities = model.predict_proba(model_features(chunk))[:, 1]
        output = pd.DataFrame(
            {
                "malicious_probability": probabilities,
                "predicted_label": [
                    "MALICIOUS" if probability >= threshold else "BENIGN"
                    for probability in probabilities
                ],
            }
        )
        if LABEL_COLUMN in chunk:
            output["true_label"] = chunk[LABEL_COLUMN].to_numpy()
        output_parts.append(output)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(output_parts, ignore_index=True).to_csv(args.output, index=False)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
