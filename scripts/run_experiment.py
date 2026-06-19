from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_DIR / "data" / "raw" / "MachineLearningCVE"
sys.path.insert(0, str(PROJECT_DIR))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".mplconfig"))

from src.experiment import run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate two CIC-IDS2017 binary classifiers."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=(
            "Directory containing the eight MachineLearningCVE CSV files "
            f"(default: {DEFAULT_DATA_DIR})."
        ),
    )
    parser.add_argument(
        "--rebuild-sample",
        action="store_true",
        help="Recreate the compressed development sample.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data_dir.is_dir():
        raise FileNotFoundError(
            f"Data directory not found: {args.data_dir}\n"
            "Run `python scripts/prepare_data.py` first or provide --data-dir."
        )
    metadata = run_experiment(
        PROJECT_DIR,
        args.data_dir,
        rebuild_sample=args.rebuild_sample,
    )
    print(f"Experiment complete. Final model: {metadata['final_model']}")


if __name__ == "__main__":
    main()
