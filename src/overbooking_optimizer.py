"""Manifest-level simulation and overbooking optimization."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .utils import DEFAULT_CONFIG, TABLES_DIR, get_logger, save_dataframe, save_json


LOGGER = get_logger(__name__)


def _filter_segment(df: pd.DataFrame, filters: dict[str, Any]) -> pd.DataFrame:
    """Subset a dataframe using simple equality or inclusion filters."""
    subset = df.copy()
    for column, value in filters.items():
        if isinstance(value, (list, tuple, set)):
            subset = subset.loc[subset[column].isin(value)]
        else:
            subset = subset.loc[subset[column] == value]
    return subset


def build_default_segment_scenarios(feature_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Create a few reusable demo scenarios anchored in the observed data."""
    route_stats = (
        feature_df.groupby("route")["booking_complete"]
        .agg(["mean", "count"])
        .query("count >= 500")
        .sort_values(["mean", "count"], ascending=[False, False])
    )
    stable_route = route_stats.index[0] if not route_stats.empty else "AKLKUL"
    fragile_route = route_stats.sort_values(["mean", "count"], ascending=[True, False]).index[0] if not route_stats.empty else "ICNSYD"

    return {
        "network_baseline": {},
        "stable_high_volume_route": {"route": stable_route},
        "fragile_high_volume_route": {"route": fragile_route},
        "ancillary_rich_roundtrip": {
            "trip_type": "RoundTrip",
            "sales_channel": "Internet",
            "service_intensity": ["one_add_on", "multi_add_on"],
        },
    }


def sample_manifest(
    scenario_pool: pd.DataFrame,
    required_seats: int,
    random_state: int = 42,
) -> pd.DataFrame:
    """Sample booking requests until the desired seat volume is available."""
    if scenario_pool.empty:
        raise ValueError("Scenario pool is empty. Relax the segment filters.")

    rng = np.random.default_rng(random_state)
    sampled_rows: list[pd.Series] = []
    accumulated_seats = 0
    request_number = 1

    while accumulated_seats < required_seats:
        draw = scenario_pool.iloc[int(rng.integers(0, len(scenario_pool)))]
        sampled_rows.append(draw)
        accumulated_seats += int(draw["num_passengers"])
        request_number += 1

    manifest = pd.DataFrame(sampled_rows).reset_index(drop=True)
    manifest["request_sequence"] = np.arange(1, len(manifest) + 1)
    return manifest


def score_manifest(
    manifest: pd.DataFrame,
    model: Any,
    feature_columns: list[str],
    baseline_completion_rate: float,
    baseline_show_up_rate: float,
    attendance_elasticity: float,
    attendance_probability_floor: float,
    attendance_probability_ceiling: float,
) -> pd.DataFrame:
    """Attach predicted completion and translated attendance probabilities."""
    scored = manifest.copy()
    scored["completion_probability"] = model.predict_proba(scored[feature_columns])[:, 1]
    relative_risk_index = np.clip(
        scored["completion_probability"] / max(baseline_completion_rate, 1e-6),
        0.25,
        3.0,
    )
    scored["attendance_probability"] = np.clip(
        baseline_show_up_rate * np.power(relative_risk_index, attendance_elasticity),
        attendance_probability_floor,
        attendance_probability_ceiling,
    )
    scored["expected_show_up_seats"] = scored["attendance_probability"] * scored["num_passengers"]
    return scored


def authorize_bookings(manifest: pd.DataFrame, seat_authorization: int) -> pd.DataFrame:
    """Accept booking requests greedily until the authorization limit is full."""
    accepted_rows: list[pd.Series] = []
    used_seats = 0

    for _, row in manifest.sort_values("request_sequence").iterrows():
        party_size = int(row["num_passengers"])
        if used_seats + party_size <= seat_authorization:
            accepted_rows.append(row)
            used_seats += party_size

    accepted = pd.DataFrame(accepted_rows).reset_index(drop=True)
    if accepted.empty:
        raise ValueError("No bookings were accepted. Check the seat authorization logic.")
    return accepted


def simulate_authorization(
    accepted_manifest: pd.DataFrame,
    capacity: int,
    revenue_per_passenger: float,
    denied_boarding_compensation: float,
    soft_service_penalty: float,
    forecast_concentration: float,
    n_simulations: int,
    random_state: int = 42,
    probability_bias: float = 0.0,
) -> dict[str, float]:
    """Simulate show-up demand and financial outcomes for an authorization level."""
    rng = np.random.default_rng(random_state)
    party_sizes = accepted_manifest["num_passengers"].to_numpy(dtype=int)
    base_prob = np.clip(
        accepted_manifest["attendance_probability"].to_numpy(dtype=float) + probability_bias,
        0.01,
        0.99,
    )

    if forecast_concentration > 0:
        alpha = np.clip(base_prob * forecast_concentration, 0.5, None)
        beta = np.clip((1.0 - base_prob) * forecast_concentration, 0.5, None)
        latent_prob = rng.beta(alpha, beta, size=(n_simulations, len(base_prob)))
    else:
        latent_prob = np.repeat(base_prob.reshape(1, -1), repeats=n_simulations, axis=0)

    completion_flags = rng.binomial(1, latent_prob)
    show_up_seats = (completion_flags * party_sizes.reshape(1, -1)).sum(axis=1)

    boarded = np.minimum(show_up_seats, capacity)
    denied = np.maximum(show_up_seats - capacity, 0)
    empty = capacity - boarded
    gross_revenue = boarded * revenue_per_passenger
    denied_cost = denied * (denied_boarding_compensation + soft_service_penalty)
    net_value = gross_revenue - denied_cost

    return {
        "accepted_bookings": int(len(accepted_manifest)),
        "accepted_seats": int(accepted_manifest["num_passengers"].sum()),
        "expected_show_up_seats": float(show_up_seats.mean()),
        "expected_boarded_passengers": float(boarded.mean()),
        "expected_empty_seats": float(empty.mean()),
        "denied_boarding_probability": float((denied > 0).mean()),
        "expected_denied_boardings": float(denied.mean()),
        "p95_show_up_seats": float(np.quantile(show_up_seats, 0.95)),
        "expected_revenue": float(gross_revenue.mean()),
        "expected_net_value": float(net_value.mean()),
    }


def optimize_overbooking(
    scored_manifest: pd.DataFrame,
    capacity: int,
    revenue_per_passenger: float,
    denied_boarding_compensation: float,
    soft_service_penalty: float,
    forecast_concentration: float,
    max_overbook_seats: int,
    risk_tolerance: float,
    n_simulations: int,
    random_state: int = 42,
    probability_bias: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate each overbooking level and choose the best feasible policy."""
    rows: list[dict[str, Any]] = []

    for overbook_seats in range(0, max_overbook_seats + 1):
        seat_authorization = capacity + overbook_seats
        accepted = authorize_bookings(scored_manifest, seat_authorization=seat_authorization)
        metrics = simulate_authorization(
            accepted_manifest=accepted,
            capacity=capacity,
            revenue_per_passenger=revenue_per_passenger,
            denied_boarding_compensation=denied_boarding_compensation,
            soft_service_penalty=soft_service_penalty,
            forecast_concentration=forecast_concentration,
            n_simulations=n_simulations,
            random_state=random_state + overbook_seats,
            probability_bias=probability_bias,
        )
        rows.append(
            {
                "overbook_seats": overbook_seats,
                "seat_authorization": seat_authorization,
                **metrics,
            }
        )

    results = pd.DataFrame(rows).sort_values("overbook_seats")
    feasible = results.loc[results["denied_boarding_probability"] <= risk_tolerance]
    chosen_pool = feasible if not feasible.empty else results
    recommended = chosen_pool.sort_values(
        ["expected_net_value", "denied_boarding_probability", "overbook_seats"],
        ascending=[False, True, True],
    ).iloc[0]

    recommendation = {
        "recommended_overbook_seats": int(recommended["overbook_seats"]),
        "recommended_authorization_seats": int(recommended["seat_authorization"]),
        "expected_net_value": float(recommended["expected_net_value"]),
        "denied_boarding_probability": float(recommended["denied_boarding_probability"]),
        "expected_denied_boardings": float(recommended["expected_denied_boardings"]),
        "risk_tolerance_applied": risk_tolerance,
    }
    return results, recommendation


def run_overbooking_analysis(
    feature_df: pd.DataFrame,
    model: Any,
    feature_columns: list[str],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run reusable scenario-based overbooking analysis."""
    cfg = config or DEFAULT_CONFIG
    business = cfg["business_assumptions"]
    scenarios = build_default_segment_scenarios(feature_df)
    baseline_completion_rate = float(feature_df["booking_complete"].mean())
    scenario_results: list[pd.DataFrame] = []
    recommendations: list[dict[str, Any]] = []

    for scenario_name, filters in scenarios.items():
        scenario_pool = _filter_segment(feature_df, filters)
        manifest = sample_manifest(
            scenario_pool,
            required_seats=business["base_capacity"] + business["max_overbook_seats"] + 20,
            random_state=cfg["random_state"],
        )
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
        curve, recommendation = optimize_overbooking(
            scored_manifest=scored_manifest,
            capacity=business["base_capacity"],
            revenue_per_passenger=business["avg_revenue_per_boarded_passenger"],
            denied_boarding_compensation=business["denied_boarding_compensation"],
            soft_service_penalty=business["soft_service_penalty"],
            forecast_concentration=business["forecast_concentration"],
            max_overbook_seats=business["max_overbook_seats"],
            risk_tolerance=business["risk_tolerance"],
            n_simulations=business["simulation_draws"],
            random_state=cfg["random_state"],
        )

        curve.insert(0, "scenario_name", scenario_name)
        curve.insert(1, "scenario_filters", str(filters))
        scenario_results.append(curve)

        recommendation["scenario_name"] = scenario_name
        recommendation["scenario_filters"] = filters
        recommendations.append(recommendation)

        save_dataframe(scored_manifest, TABLES_DIR / f"manifest_{scenario_name}.csv")

    result_table = pd.concat(scenario_results, ignore_index=True)
    recommendation_table = pd.DataFrame(recommendations).sort_values("scenario_name")

    save_dataframe(result_table, TABLES_DIR / "overbooking_tradeoff_curves.csv")
    save_dataframe(recommendation_table, TABLES_DIR / "recommended_overbooking_policies.csv")
    save_json({"scenarios": scenarios}, TABLES_DIR / "overbooking_scenarios.json")

    return {
        "result_table": result_table,
        "recommendation_table": recommendation_table,
        "scenarios": scenarios,
    }


if __name__ == "__main__":
    raise SystemExit("Run this module through main.py so the trained model is available.")
