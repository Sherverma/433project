"""Data loading, cleaning, schema profiling, and business EDA."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from .utils import (
    DEFAULT_CONFIG,
    FIGURES_DIR,
    PROCESSED_DATA_PATH,
    TABLES_DIR,
    get_logger,
    load_raw_booking_data,
    save_dataframe,
    save_figure,
    save_json,
)


LOGGER = get_logger(__name__)


COLUMN_DESCRIPTIONS = {
    "num_passengers": "Party size attached to the booking request.",
    "sales_channel": "Customer booking channel.",
    "trip_type": "Trip structure requested by the passenger.",
    "purchase_lead": "Days between booking and departure.",
    "length_of_stay": "Planned days away at destination.",
    "flight_hour": "Scheduled departure hour.",
    "flight_day": "Scheduled day of departure.",
    "route": "Origin-destination airport code pair.",
    "booking_origin": "Country where the booking originated.",
    "wants_extra_baggage": "Whether the customer selected extra baggage.",
    "wants_preferred_seat": "Whether the customer selected a preferred seat.",
    "wants_in_flight_meals": "Whether the customer selected a meal add-on.",
    "flight_duration": "Scheduled flight duration in hours.",
    "booking_complete": "Observed booking completion outcome used as the label.",
}


def build_data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize the raw schema in a report-friendly format."""
    rows: list[dict[str, Any]] = []

    for column in df.columns:
        sample_values = df[column].dropna().astype(str).unique()[:5]
        rows.append(
            {
                "column": column,
                "dtype": str(df[column].dtype),
                "non_null_count": int(df[column].notna().sum()),
                "missing_pct": round(df[column].isna().mean() * 100, 3),
                "n_unique": int(df[column].nunique(dropna=True)),
                "sample_values": " | ".join(sample_values),
                "description": COLUMN_DESCRIPTIONS.get(column, ""),
            }
        )

    return pd.DataFrame(rows)


def clean_booking_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and lightly standardize the raw booking data."""
    working = df.copy()
    initial_rows = len(working)
    duplicate_rows = int(working.duplicated().sum())

    string_columns = working.select_dtypes(include="object").columns
    for column in string_columns:
        working[column] = working[column].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)

    working["booking_origin"] = working["booking_origin"].replace({"(not set)": "Unknown"})
    working["departure_airport"] = working["route"].str[:3]
    working["arrival_airport"] = working["route"].str[3:]
    working["is_weekend_flight"] = working["flight_day"].isin(["Sat", "Sun"]).astype(int)

    purchase_lead_cap = int(working["purchase_lead"].quantile(0.99))
    stay_cap = int(working["length_of_stay"].quantile(0.99))

    working["purchase_lead_capped"] = working["purchase_lead"].clip(upper=purchase_lead_cap)
    working["length_of_stay_capped"] = working["length_of_stay"].clip(upper=stay_cap)
    working["purchase_lead_outlier"] = (working["purchase_lead"] > purchase_lead_cap).astype(int)
    working["length_of_stay_outlier"] = (working["length_of_stay"] > stay_cap).astype(int)

    working = working.drop_duplicates().reset_index(drop=True)
    working["record_id"] = np.arange(1, len(working) + 1)

    cleaning_summary = {
        "initial_rows": initial_rows,
        "rows_after_deduplication": len(working),
        "dropped_duplicate_rows": duplicate_rows,
        "purchase_lead_cap_99pct": purchase_lead_cap,
        "length_of_stay_cap_99pct": stay_cap,
        "booking_complete_rate": float(working["booking_complete"].mean()),
        "encoding_note": "Raw file read with a latin1 fallback because utf-8 decoding failed.",
        "project_framing_note": (
            "The dataset contains booking completion rather than true airport no-show labels. "
            "The downstream optimizer therefore uses completion risk as the best available proxy "
            "for whether a reservation materializes into flown demand."
        ),
    }

    return working, cleaning_summary


def generate_business_eda(df: pd.DataFrame) -> None:
    """Create concise business-focused tables and plots."""
    eda = df.copy()
    eda["purchase_lead_bucket"] = pd.cut(
        eda["purchase_lead_capped"],
        bins=[-1, 7, 21, 60, 120, 240, np.inf],
        labels=["0-7", "8-21", "22-60", "61-120", "121-240", "241+"],
    )
    eda["length_of_stay_bucket"] = pd.cut(
        eda["length_of_stay_capped"],
        bins=[-1, 3, 7, 14, 30, 90, np.inf],
        labels=["0-3", "4-7", "8-14", "15-30", "31-90", "91+"],
    )
    eda["ancillary_count"] = (
        eda["wants_extra_baggage"]
        + eda["wants_preferred_seat"]
        + eda["wants_in_flight_meals"]
    )

    completion_overview = pd.DataFrame(
        {
            "metric": [
                "rows",
                "completion_rate",
                "avg_party_size",
                "avg_purchase_lead_days",
                "avg_flight_duration_hours",
            ],
            "value": [
                len(eda),
                round(eda["booking_complete"].mean(), 4),
                round(eda["num_passengers"].mean(), 2),
                round(eda["purchase_lead"].mean(), 2),
                round(eda["flight_duration"].mean(), 2),
            ],
        }
    )
    save_dataframe(completion_overview, TABLES_DIR / "eda_overview.csv")

    lead_summary = (
        eda.groupby("purchase_lead_bucket", observed=False)["booking_complete"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "completion_rate", "count": "bookings"})
    )
    save_dataframe(lead_summary, TABLES_DIR / "completion_by_purchase_lead_bucket.csv")

    route_summary = (
        eda.groupby("route")["booking_complete"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "completion_rate", "count": "bookings"})
        .sort_values("bookings", ascending=False)
    )
    save_dataframe(route_summary.head(30), TABLES_DIR / "top_route_summary.csv")

    ancillary_summary = (
        eda.groupby("ancillary_count")["booking_complete"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "completion_rate", "count": "bookings"})
    )
    save_dataframe(ancillary_summary, TABLES_DIR / "completion_by_ancillary_count.csv")

    plt.figure(figsize=(8, 4))
    sns.barplot(data=lead_summary, x="purchase_lead_bucket", y="completion_rate", color="#4477AA")
    plt.title("Booking Completion Rate by Lead-Time Bucket")
    plt.xlabel("Purchase lead (days)")
    plt.ylabel("Completion rate")
    save_figure(FIGURES_DIR / "completion_rate_by_purchase_lead_bucket.png")

    plt.figure(figsize=(8, 4))
    channel_trip = (
        eda.groupby(["sales_channel", "trip_type"])["booking_complete"]
        .mean()
        .reset_index(name="completion_rate")
    )
    sns.barplot(
        data=channel_trip,
        x="trip_type",
        y="completion_rate",
        hue="sales_channel",
        palette="Set2",
    )
    plt.title("Completion Rate by Trip Type and Booking Channel")
    plt.xlabel("Trip type")
    plt.ylabel("Completion rate")
    save_figure(FIGURES_DIR / "completion_rate_by_trip_type_and_channel.png")

    plt.figure(figsize=(8, 4))
    sns.lineplot(
        data=eda.groupby("flight_hour")["booking_complete"].mean().reset_index(),
        x="flight_hour",
        y="booking_complete",
        marker="o",
        color="#228833",
    )
    plt.title("Completion Rate by Scheduled Departure Hour")
    plt.xlabel("Departure hour")
    plt.ylabel("Completion rate")
    save_figure(FIGURES_DIR / "completion_rate_by_flight_hour.png")

    plt.figure(figsize=(10, 5))
    top_routes = route_summary.head(15).sort_values("completion_rate")
    sns.barplot(data=top_routes, x="completion_rate", y="route", color="#CC6677")
    plt.title("Completion Rate for the Top 15 Most Frequent Routes")
    plt.xlabel("Completion rate")
    plt.ylabel("Route")
    save_figure(FIGURES_DIR / "top_routes_completion_rate.png")

    plt.figure(figsize=(7, 4))
    sns.barplot(data=ancillary_summary, x="ancillary_count", y="completion_rate", color="#AA4499")
    plt.title("Completion Rate by Number of Ancillaries Purchased")
    plt.xlabel("Ancillary count")
    plt.ylabel("Completion rate")
    save_figure(FIGURES_DIR / "completion_rate_by_ancillary_count.png")


def run_preprocessing(config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Run the full preprocessing workflow and save artifacts."""
    _ = config or DEFAULT_CONFIG
    LOGGER.info("Loading raw booking data.")
    raw_df = load_raw_booking_data()

    LOGGER.info("Building schema summary and cleaning dataset.")
    data_dictionary = build_data_dictionary(raw_df)
    clean_df, cleaning_summary = clean_booking_data(raw_df)

    save_dataframe(data_dictionary, TABLES_DIR / "data_dictionary.csv")
    save_json(cleaning_summary, TABLES_DIR / "cleaning_summary.json")
    save_dataframe(clean_df, PROCESSED_DATA_PATH)

    LOGGER.info("Generating EDA outputs.")
    generate_business_eda(clean_df)

    return clean_df


if __name__ == "__main__":
    run_preprocessing()
