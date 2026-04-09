"""Feature engineering for booking completion modeling."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .utils import (
    DEFAULT_CONFIG,
    FEATURE_DATA_PATH,
    PROCESSED_DATA_PATH,
    TABLES_DIR,
    get_logger,
    save_dataframe,
    save_json,
)


LOGGER = get_logger(__name__)


def group_rare_categories(series: pd.Series, min_count: int, other_label: str) -> pd.Series:
    """Map low-frequency categories to a stable 'other' bucket."""
    counts = series.value_counts()
    keep = counts[counts >= min_count].index
    return series.where(series.isin(keep), other_label)


def engineer_features(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Create interpretable model features aligned with the business problem."""
    cfg = config or DEFAULT_CONFIG
    modeling_cfg = cfg["modeling"]
    feature_df = df.copy()

    feature_df["purchase_lead_bucket"] = pd.cut(
        feature_df["purchase_lead_capped"],
        bins=[-1, 7, 21, 60, 120, 240, np.inf],
        labels=["0-7_days", "8-21_days", "22-60_days", "61-120_days", "121-240_days", "241+_days"],
    )
    feature_df["length_of_stay_bucket"] = pd.cut(
        feature_df["length_of_stay_capped"],
        bins=[-1, 3, 7, 14, 30, 90, np.inf],
        labels=["0-3_days", "4-7_days", "8-14_days", "15-30_days", "31-90_days", "91+_days"],
    )
    feature_df["flight_hour_band"] = pd.cut(
        feature_df["flight_hour"],
        bins=[-1, 5, 11, 17, 23],
        labels=["red_eye", "morning", "afternoon", "evening"],
    )
    feature_df["haul_bucket"] = pd.cut(
        feature_df["flight_duration"],
        bins=[0, 5.75, 7.75, 10.0],
        labels=["short_haul", "medium_haul", "long_haul"],
        include_lowest=True,
    )
    feature_df["party_size_band"] = pd.cut(
        feature_df["num_passengers"],
        bins=[0, 1, 2, 4, 10],
        labels=["solo", "pair", "small_group", "large_group"],
        include_lowest=True,
    )

    feature_df["ancillary_count"] = (
        feature_df["wants_extra_baggage"]
        + feature_df["wants_preferred_seat"]
        + feature_df["wants_in_flight_meals"]
    )
    feature_df["service_intensity"] = pd.cut(
        feature_df["ancillary_count"],
        bins=[-1, 0, 1, 3],
        labels=["none", "one_add_on", "multi_add_on"],
    )
    feature_df["any_ancillary"] = (feature_df["ancillary_count"] > 0).astype(int)
    feature_df["lead_to_stay_ratio"] = feature_df["purchase_lead_capped"] / np.maximum(
        feature_df["length_of_stay_capped"], 1
    )
    feature_df["lead_weekend_interaction"] = (
        feature_df["purchase_lead_capped"] * feature_df["is_weekend_flight"]
    )
    feature_df["market_profile"] = (
        feature_df["trip_type"].astype(str)
        + "_"
        + feature_df["haul_bucket"].astype(str)
    )

    feature_df["route_grouped"] = group_rare_categories(
        feature_df["route"],
        modeling_cfg["rare_route_threshold"],
        "OTHER_ROUTE",
    )
    feature_df["origin_grouped"] = group_rare_categories(
        feature_df["booking_origin"],
        modeling_cfg["rare_origin_threshold"],
        "OTHER_ORIGIN",
    )
    feature_df["departure_grouped"] = group_rare_categories(
        feature_df["departure_airport"],
        modeling_cfg["rare_airport_threshold"],
        "OTHER_DEPARTURE",
    )
    feature_df["arrival_grouped"] = group_rare_categories(
        feature_df["arrival_airport"],
        modeling_cfg["rare_airport_threshold"],
        "OTHER_ARRIVAL",
    )

    categorical_features = [
        "sales_channel",
        "trip_type",
        "flight_day",
        "purchase_lead_bucket",
        "length_of_stay_bucket",
        "flight_hour_band",
        "haul_bucket",
        "party_size_band",
        "service_intensity",
        "market_profile",
        "route_grouped",
        "origin_grouped",
        "departure_grouped",
        "arrival_grouped",
    ]
    numeric_features = [
        "num_passengers",
        "purchase_lead_capped",
        "length_of_stay_capped",
        "flight_hour",
        "flight_duration",
        "wants_extra_baggage",
        "wants_preferred_seat",
        "wants_in_flight_meals",
        "is_weekend_flight",
        "purchase_lead_outlier",
        "length_of_stay_outlier",
        "ancillary_count",
        "any_ancillary",
        "lead_to_stay_ratio",
        "lead_weekend_interaction",
    ]

    return feature_df, numeric_features, categorical_features


def run_feature_engineering(config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Create, document, and save the modeling feature set."""
    _ = config or DEFAULT_CONFIG
    LOGGER.info("Loading cleaned dataset for feature engineering.")
    clean_df = pd.read_csv(PROCESSED_DATA_PATH)
    feature_df, numeric_features, categorical_features = engineer_features(clean_df, config=config)

    feature_metadata = {
        "target_column": "booking_complete",
        "id_column": "record_id",
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "business_design_note": (
            "Features prioritize operational interpretability. High-cardinality markets are grouped "
            "into stable buckets to keep the workflow reusable and calibration-friendly."
        ),
    }

    save_dataframe(feature_df, FEATURE_DATA_PATH)
    save_json(feature_metadata, TABLES_DIR / "feature_metadata.json")
    save_dataframe(
        pd.DataFrame(
            {
                "feature_name": numeric_features + categorical_features,
                "feature_type": ["numeric"] * len(numeric_features) + ["categorical"] * len(categorical_features),
            }
        ),
        TABLES_DIR / "feature_catalog.csv",
    )

    return feature_df


if __name__ == "__main__":
    run_feature_engineering()
