"""Model evaluation, calibration review, and subgroup diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from .train_models import run_training
from .utils import FIGURES_DIR, TABLES_DIR, get_logger, save_dataframe, save_figure


LOGGER = get_logger(__name__)


def select_business_threshold(probabilities: pd.Series) -> float:
    """Use the positive base rate as a practical review threshold."""
    return float(probabilities.mean())


def create_calibration_plot(validation_predictions: pd.DataFrame, best_model_name: str) -> None:
    """Plot validation calibration curves for all candidate models."""
    plt.figure(figsize=(7, 5))
    for model_name, subset in validation_predictions.groupby("model_name"):
        frac_positive, mean_pred = calibration_curve(
            subset["actual"],
            subset["probability"],
            n_bins=10,
            strategy="quantile",
        )
        label = model_name.replace("_", " ")
        if model_name == best_model_name:
            label = f"{label} (selected)"
        plt.plot(mean_pred, frac_positive, marker="o", label=label)

    plt.plot([0, 1], [0, 1], linestyle="--", color="black", label="perfect calibration")
    plt.title("Validation Calibration Curves")
    plt.xlabel("Mean predicted completion probability")
    plt.ylabel("Observed completion frequency")
    plt.legend()
    save_figure(FIGURES_DIR / "validation_calibration_curves.png")


def create_confusion_matrices(test_predictions: pd.DataFrame, threshold: float, label: str) -> None:
    """Create a confusion matrix at a business-relevant threshold."""
    y_true = test_predictions["actual"]
    y_pred = (test_predictions["probability"] >= threshold).astype(int)
    matrix = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=matrix)
    disp.plot(cmap="Blues", colorbar=False)
    plt.title(f"Confusion Matrix ({label}, threshold={threshold:.2f})")
    save_figure(FIGURES_DIR / f"confusion_matrix_{label}.png")


def subgroup_error_analysis(test_predictions: pd.DataFrame) -> pd.DataFrame:
    """Measure calibration quality across operationally relevant subgroups."""
    subgroup_rows: list[dict[str, Any]] = []
    subgroup_columns = [
        "sales_channel",
        "trip_type",
        "purchase_lead_bucket",
        "haul_bucket",
        "service_intensity",
    ]

    for column in subgroup_columns:
        for subgroup, subset in test_predictions.groupby(column, observed=False):
            if len(subset) < 100:
                continue
            subgroup_rows.append(
                {
                    "grouping": column,
                    "subgroup": subgroup,
                    "records": len(subset),
                    "actual_rate": subset["actual"].mean(),
                    "predicted_rate": subset["probability"].mean(),
                    "absolute_calibration_gap": abs(
                        subset["actual"].mean() - subset["probability"].mean()
                    ),
                }
            )

    return pd.DataFrame(subgroup_rows).sort_values(
        ["absolute_calibration_gap", "records"],
        ascending=[False, False],
    )


def run_evaluation(training_outputs: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run model evaluation and save diagnostics."""
    outputs = training_outputs or run_training()
    validation_predictions = outputs["validation_predictions"]
    test_predictions = outputs["test_predictions"].copy()
    best_model_name = outputs["best_model_name"]

    LOGGER.info("Generating model evaluation plots.")
    create_calibration_plot(validation_predictions, best_model_name)

    base_rate_threshold = select_business_threshold(validation_predictions["probability"])
    create_confusion_matrices(test_predictions, 0.50, "threshold_050")
    create_confusion_matrices(test_predictions, base_rate_threshold, "threshold_base_rate")

    subgroup_table = subgroup_error_analysis(test_predictions)
    save_dataframe(subgroup_table, TABLES_DIR / "subgroup_error_analysis.csv")

    calibration_summary = (
        test_predictions.assign(probability_bin=pd.qcut(test_predictions["probability"], 10, duplicates="drop"))
        .groupby("probability_bin", observed=False)
        .agg(
            records=("record_id", "count"),
            avg_probability=("probability", "mean"),
            actual_rate=("actual", "mean"),
        )
        .reset_index()
    )
    save_dataframe(calibration_summary, TABLES_DIR / "test_calibration_summary.csv")

    plt.figure(figsize=(7, 5))
    plt.plot(calibration_summary["avg_probability"], calibration_summary["actual_rate"], marker="o")
    plt.plot([0, 1], [0, 1], linestyle="--", color="black")
    plt.title("Test Calibration of Final Model")
    plt.xlabel("Average predicted completion probability")
    plt.ylabel("Observed completion rate")
    save_figure(FIGURES_DIR / "test_calibration_curve.png")

    return {
        "base_rate_threshold": base_rate_threshold,
        "subgroup_table": subgroup_table,
    }


if __name__ == "__main__":
    run_evaluation()
