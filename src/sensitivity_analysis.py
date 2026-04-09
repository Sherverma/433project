"""Sensitivity analysis for revenue-management assumptions."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .overbooking_optimizer import optimize_overbooking, sample_manifest, score_manifest
from .utils import DEFAULT_CONFIG, FIGURES_DIR, TABLES_DIR, get_logger, save_dataframe, save_figure


LOGGER = get_logger(__name__)


def run_sensitivity_analysis(
    feature_df: pd.DataFrame,
    model: Any,
    feature_columns: list[str],
    scenarios: dict[str, dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Stress-test the recommended policies against business assumptions."""
    cfg = config or DEFAULT_CONFIG
    business = cfg["business_assumptions"]

    compensation_grid = [400.0, 650.0, 900.0]
    risk_grid = [0.02, 0.05, 0.10]
    forecast_grid = [40.0, 80.0, 160.0]
    capacity_grid = [150, 180, 220]

    sensitivity_rows: list[dict[str, Any]] = []

    baseline_scenario_name = list(scenarios.keys())[0]
    manifest = sample_manifest(
        feature_df,
        required_seats=max(capacity_grid) + business["max_overbook_seats"] + 20,
        random_state=cfg["random_state"] + 7,
    )
    baseline_completion_rate = float(feature_df["booking_complete"].mean())
    scored_manifest = score_manifest(
        manifest,
        model=model,
        feature_columns=feature_columns,
        baseline_completion_rate=baseline_completion_rate,
        baseline_show_up_rate=business["baseline_show_up_rate"],
        attendance_elasticity=business["attendance_elasticity"],
        attendance_probability_floor=business["attendance_probability_floor"],
        attendance_probability_ceiling=business["attendance_probability_ceiling"],
    )

    for compensation in compensation_grid:
        for risk_tolerance in risk_grid:
            curve, recommendation = optimize_overbooking(
                scored_manifest=scored_manifest,
                capacity=business["base_capacity"],
                revenue_per_passenger=business["avg_revenue_per_boarded_passenger"],
                denied_boarding_compensation=compensation,
                soft_service_penalty=business["soft_service_penalty"],
                forecast_concentration=business["forecast_concentration"],
                max_overbook_seats=business["max_overbook_seats"],
                risk_tolerance=risk_tolerance,
                n_simulations=business["simulation_draws"],
                random_state=cfg["random_state"],
            )
            sensitivity_rows.append(
                {
                    "analysis_type": "compensation_vs_risk",
                    "scenario_name": baseline_scenario_name,
                    "denied_boarding_compensation": compensation,
                    "risk_tolerance": risk_tolerance,
                    "forecast_concentration": business["forecast_concentration"],
                    "capacity": business["base_capacity"],
                    **recommendation,
                }
            )

    for forecast_concentration in forecast_grid:
        for capacity in capacity_grid:
            curve, recommendation = optimize_overbooking(
                scored_manifest=scored_manifest,
                capacity=capacity,
                revenue_per_passenger=business["avg_revenue_per_boarded_passenger"],
                denied_boarding_compensation=business["denied_boarding_compensation"],
                soft_service_penalty=business["soft_service_penalty"],
                forecast_concentration=forecast_concentration,
                max_overbook_seats=business["max_overbook_seats"],
                risk_tolerance=business["risk_tolerance"],
                n_simulations=business["simulation_draws"],
                random_state=cfg["random_state"] + 13,
            )
            sensitivity_rows.append(
                {
                    "analysis_type": "forecast_vs_capacity",
                    "scenario_name": baseline_scenario_name,
                    "denied_boarding_compensation": business["denied_boarding_compensation"],
                    "risk_tolerance": business["risk_tolerance"],
                    "forecast_concentration": forecast_concentration,
                    "capacity": capacity,
                    **recommendation,
                }
            )

    sensitivity_df = pd.DataFrame(sensitivity_rows)
    save_dataframe(sensitivity_df, TABLES_DIR / "sensitivity_analysis_results.csv")

    heatmap_one = sensitivity_df.loc[sensitivity_df["analysis_type"] == "compensation_vs_risk"].pivot(
        index="denied_boarding_compensation",
        columns="risk_tolerance",
        values="recommended_overbook_seats",
    )
    plt.figure(figsize=(7, 4))
    sns.heatmap(heatmap_one, annot=True, fmt=".0f", cmap="YlGnBu")
    plt.title("Recommended Overbooking Seats\nCompensation Cost vs Risk Tolerance")
    plt.xlabel("Risk tolerance")
    plt.ylabel("Denied boarding compensation")
    save_figure(FIGURES_DIR / "sensitivity_compensation_vs_risk.png")

    heatmap_two = sensitivity_df.loc[sensitivity_df["analysis_type"] == "forecast_vs_capacity"].pivot(
        index="capacity",
        columns="forecast_concentration",
        values="recommended_overbook_seats",
    )
    plt.figure(figsize=(7, 4))
    sns.heatmap(heatmap_two, annot=True, fmt=".0f", cmap="magma")
    plt.title("Recommended Overbooking Seats\nForecast Confidence vs Capacity")
    plt.xlabel("Forecast concentration")
    plt.ylabel("Capacity")
    save_figure(FIGURES_DIR / "sensitivity_forecast_vs_capacity.png")

    return sensitivity_df


if __name__ == "__main__":
    raise SystemExit("Run this module through main.py so the trained model is available.")
