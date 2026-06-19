from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


LABEL_COLUMN = "Label"
CONSTANT_FEATURES = [
    "Bwd PSH Flags",
    "Bwd URG Flags",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
]
DUPLICATE_FEATURES = ["Fwd Header Length.1"]
DROP_FEATURES = CONSTANT_FEATURES + DUPLICATE_FEATURES
FRIDAY_MARKER = "Friday"


def discover_csv_files(data_dir: Path) -> list[Path]:
    files = sorted(data_dir.glob("*.csv"))
    if len(files) != 8:
        raise FileNotFoundError(
            f"Expected 8 CIC-IDS2017 CSV files in {data_dir}, found {len(files)}."
        )
    return files


def clean_column_names(columns: Iterable[str]) -> list[str]:
    return [str(column).strip() for column in columns]


def normalise_labels(labels: pd.Series) -> pd.Series:
    return labels.astype(str).str.strip()


def clean_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    chunk = chunk.copy()
    chunk.columns = clean_column_names(chunk.columns)
    if LABEL_COLUMN not in chunk:
        raise KeyError(f"Missing target column: {LABEL_COLUMN}")
    chunk[LABEL_COLUMN] = normalise_labels(chunk[LABEL_COLUMN])
    numeric_columns = [column for column in chunk.columns if column != LABEL_COLUMN]
    chunk[numeric_columns] = chunk[numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    chunk[numeric_columns] = chunk[numeric_columns].replace(
        [np.inf, -np.inf], np.nan
    )
    return chunk


def add_targets(chunk: pd.DataFrame, source_file: str) -> pd.DataFrame:
    chunk = chunk.copy()
    chunk["BinaryLabel"] = (chunk[LABEL_COLUMN] != "BENIGN").astype("int8")
    chunk["SourceFile"] = source_file
    return chunk


def model_features(frame: pd.DataFrame) -> pd.DataFrame:
    excluded = {LABEL_COLUMN, "BinaryLabel", "SourceFile"}
    features = frame.drop(
        columns=[column for column in frame.columns if column in excluded],
        errors="ignore",
    )
    return features.drop(columns=DROP_FEATURES, errors="ignore")


def profile_dataset(
    data_dir: Path,
    output_path: Path,
    chunksize: int = 100_000,
) -> dict:
    file_profiles: list[dict] = []
    total_labels: Counter = Counter()
    feature_min: dict[str, float] = {}
    feature_max: dict[str, float] = {}

    for csv_path in discover_csv_files(data_dir):
        labels: Counter = Counter()
        rows = 0
        missing_values = 0
        infinite_values = 0

        for raw_chunk in pd.read_csv(
            csv_path, chunksize=chunksize, low_memory=False
        ):
            raw_chunk.columns = clean_column_names(raw_chunk.columns)
            raw_chunk[LABEL_COLUMN] = normalise_labels(raw_chunk[LABEL_COLUMN])
            labels.update(raw_chunk[LABEL_COLUMN])
            total_labels.update(raw_chunk[LABEL_COLUMN])
            rows += len(raw_chunk)

            numeric = raw_chunk.drop(columns=LABEL_COLUMN).apply(
                pd.to_numeric, errors="coerce"
            )
            values = numeric.to_numpy(dtype=np.float64, copy=False)
            missing_values += int(np.isnan(values).sum())
            infinite_values += int(np.isinf(values).sum())

            finite = numeric.replace([np.inf, -np.inf], np.nan)
            for column in finite.columns:
                minimum = finite[column].min()
                maximum = finite[column].max()
                if pd.notna(minimum):
                    feature_min[column] = min(
                        feature_min.get(column, float(minimum)), float(minimum)
                    )
                    feature_max[column] = max(
                        feature_max.get(column, float(maximum)), float(maximum)
                    )

        file_profiles.append(
            {
                "file": csv_path.name,
                "rows": rows,
                "labels": dict(labels),
                "missing_values": missing_values,
                "infinite_values": infinite_values,
            }
        )

    constant_features = [
        column
        for column in feature_min
        if feature_min[column] == feature_max[column]
    ]
    total_rows = sum(item["rows"] for item in file_profiles)
    benign_rows = total_labels.get("BENIGN", 0)
    profile = {
        "files": file_profiles,
        "total_rows": total_rows,
        "total_labels": dict(total_labels),
        "binary_labels": {
            "BENIGN": benign_rows,
            "MALICIOUS": total_rows - benign_rows,
        },
        "constant_features": constant_features,
        "duplicate_features_removed": DUPLICATE_FEATURES,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile


def build_development_sample(
    data_dir: Path,
    output_path: Path,
    benign_target: int = 250_000,
    malicious_target: int = 250_000,
    random_state: int = 42,
    chunksize: int = 100_000,
) -> pd.DataFrame:
    files = [
        path
        for path in discover_csv_files(data_dir)
        if FRIDAY_MARKER.lower() not in path.name.lower()
    ]

    counts = Counter()
    for csv_path in files:
        for chunk in pd.read_csv(
            csv_path,
            usecols=lambda column: str(column).strip() == LABEL_COLUMN,
            chunksize=chunksize,
            low_memory=False,
        ):
            chunk.columns = clean_column_names(chunk.columns)
            labels = normalise_labels(chunk[LABEL_COLUMN])
            counts["benign"] += int((labels == "BENIGN").sum())
            counts["malicious"] += int((labels != "BENIGN").sum())

    targets = {
        "benign": min(benign_target, counts["benign"]),
        "malicious": min(malicious_target, counts["malicious"]),
    }
    probabilities = {
        key: min(1.0, target * 1.20 / counts[key])
        for key, target in targets.items()
    }

    rng = np.random.default_rng(random_state)
    candidates: list[pd.DataFrame] = []
    for csv_path in files:
        for raw_chunk in pd.read_csv(
            csv_path, chunksize=chunksize, low_memory=False
        ):
            chunk = add_targets(clean_chunk(raw_chunk), csv_path.name)
            benign_mask = chunk["BinaryLabel"].eq(0)
            random_values = rng.random(len(chunk))
            selected = (
                (benign_mask & (random_values < probabilities["benign"]))
                | (~benign_mask & (random_values < probabilities["malicious"]))
            )
            if selected.any():
                candidates.append(chunk.loc[selected])

    candidate_frame = pd.concat(candidates, ignore_index=True)
    sampled_parts = []
    for binary_label, key in [(0, "benign"), (1, "malicious")]:
        class_frame = candidate_frame[candidate_frame["BinaryLabel"] == binary_label]
        sampled_parts.append(
            class_frame.sample(
                n=targets[key],
                random_state=random_state + binary_label,
                replace=False,
            )
        )

    sample = (
        pd.concat(sampled_parts, ignore_index=True)
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(output_path, index=False, compression="gzip")
    return sample


def iter_friday_chunks(
    data_dir: Path,
    chunksize: int = 100_000,
):
    for csv_path in discover_csv_files(data_dir):
        if FRIDAY_MARKER.lower() not in csv_path.name.lower():
            continue
        for raw_chunk in pd.read_csv(
            csv_path, chunksize=chunksize, low_memory=False
        ):
            yield add_targets(clean_chunk(raw_chunk), csv_path.name)
