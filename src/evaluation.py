from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def choose_f1_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5
    scores = 2 * precision[:-1] * recall[:-1] / (
        precision[:-1] + recall[:-1] + 1e-12
    )
    return float(thresholds[int(np.nanargmax(scores))])


def calculate_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(y_true, probabilities),
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "false_positive_rate": fp / (tn + fp) if tn + fp else 0.0,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "support": int(len(y_true)),
    }


def save_confusion_matrix(
    metrics: dict,
    output_path: Path,
    title: str,
) -> None:
    matrix = np.array(
        [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5.4, 4.4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=",d",
        cmap="Blues",
        xticklabels=["Benign", "Malicious"],
        yticklabels=["Benign", "Malicious"],
    )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_metric_comparison(metrics_frame: pd.DataFrame, output_path: Path) -> None:
    selected = metrics_frame[
        metrics_frame["evaluation"].isin(["random_test", "friday_temporal"])
    ].copy()
    plot_frame = selected.melt(
        id_vars=["model", "evaluation"],
        value_vars=["precision", "recall", "f1", "pr_auc"],
        var_name="metric",
        value_name="score",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    chart = sns.catplot(
        data=plot_frame,
        x="metric",
        y="score",
        hue="model",
        col="evaluation",
        kind="bar",
        height=4.2,
        aspect=1.05,
    )
    chart.set(ylim=(0, 1.03))
    chart.set_axis_labels("", "Score")
    chart.set_titles("{col_name}")
    chart.figure.suptitle("Model performance under random and temporal evaluation")
    chart.figure.subplots_adjust(top=0.82)
    chart.savefig(output_path, dpi=180)
    plt.close(chart.figure)


def save_feature_importance(
    feature_names: list[str],
    importances: np.ndarray,
    output_path: Path,
    top_n: int = 20,
) -> None:
    frame = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .sort_values("importance")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 6.5))
    plt.barh(frame["feature"], frame["importance"], color="#2c7fb8")
    plt.xlabel("Mean decrease in impurity")
    plt.title(f"Random Forest top {top_n} feature importances")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def write_json(data: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
