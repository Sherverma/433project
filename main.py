"""Run the full British Airways decision-support workflow."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data_preprocessing import run_preprocessing
from src.evaluate_models import run_evaluation
from src.feature_engineering import run_feature_engineering
from src.overbooking_optimizer import run_overbooking_analysis
from src.sensitivity_analysis import run_sensitivity_analysis
from src.train_models import run_training
from src.utils import (
    DEFAULT_CONFIG,
    FIGURES_DIR,
    TABLES_DIR,
    ensure_directories,
    save_dataframe,
    save_figure,
    save_json,
    setup_plot_style,
)


def create_business_summary(
    model_results: dict,
    overbooking_results: dict,
    sensitivity_df: pd.DataFrame,
) -> None:
    """Create a short business-facing summary artifact."""
    recommendations = overbooking_results["recommendation_table"].copy()
    test_metrics = model_results["test_metrics"]

    summary_lines = [
        "British Airways Customer Booking Decision-Support Summary",
        "",
        "Modeling takeaway:",
        (
            f"The selected model was {model_results['best_model_name']}, with "
            f"test ROC-AUC={test_metrics['roc_auc']:.3f}, PR-AUC={test_metrics['pr_auc']:.3f}, "
            f"log loss={test_metrics['log_loss']:.3f}, and Brier score={test_metrics['brier_score']:.3f}."
        ),
        "",
        "Optimization takeaway:",
    ]

    for _, row in recommendations.iterrows():
        summary_lines.append(
            (
                f"- {row['scenario_name']}: authorize capacity plus {int(row['recommended_overbook_seats'])} seats "
                f"(denied boarding risk {row['denied_boarding_probability']:.1%}, "
                f"expected denied boardings {row['expected_denied_boardings']:.2f})."
            )
        )

    summary_lines.extend(
        [
            "",
            "Sensitivity takeaway:",
            (
                f"Across {len(sensitivity_df)} stress-test combinations, recommended overbooking ranged from "
                f"{int(sensitivity_df['recommended_overbook_seats'].min())} to "
                f"{int(sensitivity_df['recommended_overbook_seats'].max())} seats."
            ),
            "Higher bumping cost and tighter risk tolerance pushed the policy downward.",
            "Higher forecast confidence and larger capacity generally supported more aggressive overbooking.",
        ]
    )

    (TABLES_DIR / "business_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")


def create_tradeoff_plots(overbooking_results: dict) -> None:
    """Plot the economic and service-quality trade-off curves."""
    tradeoff = overbooking_results["result_table"]

    plt.figure(figsize=(8, 5))
    sns.lineplot(
        data=tradeoff,
        x="overbook_seats",
        y="expected_net_value",
        hue="scenario_name",
        marker="o",
    )
    plt.title("Expected Net Value by Overbooking Level")
    plt.xlabel("Overbook seats")
    plt.ylabel("Expected net value")
    save_figure(FIGURES_DIR / "expected_net_value_tradeoff.png")

    plt.figure(figsize=(8, 5))
    sns.lineplot(
        data=tradeoff,
        x="overbook_seats",
        y="denied_boarding_probability",
        hue="scenario_name",
        marker="o",
    )
    plt.title("Denied Boarding Probability by Overbooking Level")
    plt.xlabel("Overbook seats")
    plt.ylabel("Denied boarding probability")
    save_figure(FIGURES_DIR / "denied_boarding_risk_tradeoff.png")


def main() -> None:
    """Execute the project end to end."""
    ensure_directories()
    setup_plot_style()

    clean_df = run_preprocessing(config=DEFAULT_CONFIG)
    feature_df = run_feature_engineering(config=DEFAULT_CONFIG)
    model_results = run_training(config=DEFAULT_CONFIG)
    run_evaluation(training_outputs=model_results)

    overbooking_results = run_overbooking_analysis(
        feature_df=feature_df,
        model=model_results["model"],
        feature_columns=model_results["feature_columns"],
        config=DEFAULT_CONFIG,
    )
    create_tradeoff_plots(overbooking_results)

    sensitivity_df = run_sensitivity_analysis(
        feature_df=feature_df,
        model=model_results["model"],
        feature_columns=model_results["feature_columns"],
        scenarios=overbooking_results["scenarios"],
        config=DEFAULT_CONFIG,
    )

    create_business_summary(model_results, overbooking_results, sensitivity_df)
    save_json(DEFAULT_CONFIG, TABLES_DIR / "run_config.json")
    save_dataframe(overbooking_results["recommendation_table"], TABLES_DIR / "final_recommendations.csv")

    print("Pipeline complete.")
    print(f"Clean data saved to: {Path('data/processed/booking_clean.csv')}")
    print(f"Feature data saved to: {Path('data/processed/booking_features.csv')}")
    print(f"Figures saved to: {Path('outputs/figures')}")
    print(f"Tables saved to: {Path('outputs/tables')}")
    print(f"Model saved to: {Path('outputs/models/final_calibrated_model.joblib')}")


if __name__ == "__main__":
    main()
