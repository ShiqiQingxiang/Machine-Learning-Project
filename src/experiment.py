from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data_pipeline import (
    LABEL_COLUMN,
    build_development_sample,
    iter_friday_chunks,
    model_features,
    profile_dataset,
)
from .evaluation import (
    calculate_metrics,
    choose_f1_threshold,
    save_confusion_matrix,
    save_feature_importance,
    save_metric_comparison,
    write_json,
)


RANDOM_STATE = 42


def make_models() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        solver="lbfgs",
                        max_iter=500,
                        tol=1e-4,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=100,
                        max_depth=20,
                        min_samples_leaf=2,
                        max_features="sqrt",
                        class_weight="balanced_subsample",
                        n_jobs=1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def load_or_build_development_sample(
    data_dir: Path,
    sample_path: Path,
    rebuild: bool = False,
) -> pd.DataFrame:
    if sample_path.exists() and not rebuild:
        return pd.read_csv(sample_path, low_memory=False)
    return build_development_sample(data_dir, sample_path)


def predict_friday(
    model: Pipeline,
    data_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    attack_labels: list[np.ndarray] = []
    for chunk in iter_friday_chunks(data_dir):
        features = model_features(chunk)
        labels.append(chunk["BinaryLabel"].to_numpy())
        attack_labels.append(chunk[LABEL_COLUMN].to_numpy())
        probabilities.append(model.predict_proba(features)[:, 1])
    return (
        np.concatenate(labels),
        np.concatenate(probabilities),
        np.concatenate(attack_labels),
    )


def attack_recall_table(
    attack_labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    predictions = (probabilities >= threshold).astype(int)
    frame = pd.DataFrame(
        {"attack_label": attack_labels, "predicted_malicious": predictions}
    )
    frame = frame[frame["attack_label"] != "BENIGN"]
    return (
        frame.groupby("attack_label", as_index=False)
        .agg(
            support=("predicted_malicious", "size"),
            recall=("predicted_malicious", "mean"),
        )
        .sort_values("support", ascending=False)
    )


def run_experiment(
    project_dir: Path,
    data_dir: Path,
    rebuild_sample: bool = False,
) -> dict:
    results_dir = project_dir / "results"
    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"
    models_dir = project_dir / "models"
    processed_dir = project_dir / "data" / "processed"
    for directory in [tables_dir, figures_dir, models_dir, processed_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    profile_path = tables_dir / "dataset_profile.json"
    if profile_path.exists():
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
    else:
        profile = profile_dataset(data_dir, profile_path)

    sample_path = processed_dir / "development_sample.csv.gz"
    development = load_or_build_development_sample(
        data_dir, sample_path, rebuild=rebuild_sample
    )
    features = model_features(development)
    target = development["BinaryLabel"].astype(int)
    feature_names = list(features.columns)

    x_train, x_temp, y_train, y_temp = train_test_split(
        features,
        target,
        test_size=0.30,
        stratify=target,
        random_state=RANDOM_STATE,
    )
    x_validation, x_test, y_validation, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=RANDOM_STATE,
    )

    split_summary = {
        "train_rows": len(x_train),
        "validation_rows": len(x_validation),
        "random_test_rows": len(x_test),
        "feature_count": len(feature_names),
        "development_class_counts": {
            str(key): int(value) for key, value in target.value_counts().items()
        },
    }
    write_json(split_summary, tables_dir / "split_summary.json")

    model_records: list[dict] = []
    attack_tables: list[pd.DataFrame] = []
    fitted_models: dict[str, Pipeline] = {}
    thresholds: dict[str, float] = {}

    for model_name, model in make_models().items():
        training_start = time.perf_counter()
        model.fit(x_train, y_train)
        training_seconds = time.perf_counter() - training_start

        validation_probabilities = model.predict_proba(x_validation)[:, 1]
        threshold = choose_f1_threshold(
            y_validation.to_numpy(), validation_probabilities
        )
        thresholds[model_name] = threshold
        validation_metrics = calculate_metrics(
            y_validation.to_numpy(), validation_probabilities, threshold
        )
        validation_metrics.update(
            {
                "model": model_name,
                "evaluation": "validation",
                "training_seconds": training_seconds,
            }
        )
        model_records.append(validation_metrics)

        random_start = time.perf_counter()
        random_probabilities = model.predict_proba(x_test)[:, 1]
        random_seconds = time.perf_counter() - random_start
        random_metrics = calculate_metrics(
            y_test.to_numpy(), random_probabilities, threshold
        )
        random_metrics.update(
            {
                "model": model_name,
                "evaluation": "random_test",
                "training_seconds": training_seconds,
                "prediction_seconds": random_seconds,
            }
        )
        model_records.append(random_metrics)
        save_confusion_matrix(
            random_metrics,
            figures_dir / f"{model_name}_random_confusion.png",
            f"{model_name.replace('_', ' ').title()} - random test",
        )

        friday_start = time.perf_counter()
        friday_y, friday_probabilities, friday_attack_labels = predict_friday(
            model, data_dir
        )
        friday_seconds = time.perf_counter() - friday_start
        friday_metrics = calculate_metrics(
            friday_y, friday_probabilities, threshold
        )
        friday_metrics.update(
            {
                "model": model_name,
                "evaluation": "friday_temporal",
                "training_seconds": training_seconds,
                "prediction_seconds": friday_seconds,
            }
        )
        model_records.append(friday_metrics)
        save_confusion_matrix(
            friday_metrics,
            figures_dir / f"{model_name}_friday_confusion.png",
            f"{model_name.replace('_', ' ').title()} - Friday temporal test",
        )

        attack_table = attack_recall_table(
            friday_attack_labels, friday_probabilities, threshold
        )
        attack_table.insert(0, "model", model_name)
        attack_tables.append(attack_table)

        model_path = models_dir / f"{model_name}.joblib"
        joblib.dump(model, model_path, compress=3)
        fitted_models[model_name] = model

    metrics_frame = pd.DataFrame(model_records)
    metrics_frame.to_csv(tables_dir / "model_metrics.csv", index=False)
    pd.concat(attack_tables, ignore_index=True).to_csv(
        tables_dir / "friday_attack_recall.csv", index=False
    )
    save_metric_comparison(
        metrics_frame, figures_dir / "model_metric_comparison.png"
    )

    forest = fitted_models["random_forest"].named_steps["classifier"]
    save_feature_importance(
        feature_names,
        forest.feature_importances_,
        figures_dir / "random_forest_feature_importance.png",
    )

    temporal_rows = metrics_frame[
        metrics_frame["evaluation"] == "friday_temporal"
    ]
    final_model_name = (
        temporal_rows.sort_values(
            ["f1", "recall", "false_positive_rate"],
            ascending=[False, False, True],
        )
        .iloc[0]["model"]
    )
    joblib.dump(
        fitted_models[final_model_name],
        models_dir / "final_model.joblib",
        compress=3,
    )
    metadata = {
        "final_model": final_model_name,
        "thresholds": thresholds,
        "features": feature_names,
        "profile": profile,
        "split_summary": split_summary,
    }
    write_json(metadata, models_dir / "model_metadata.json")
    return metadata
