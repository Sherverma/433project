"""Shared helpers for the British Airways overbooking project."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "customer_booking.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "booking_clean.csv"
FEATURE_DATA_PATH = DATA_DIR / "processed" / "booking_features.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
MODELS_DIR = OUTPUTS_DIR / "models"

DEFAULT_CONFIG: dict[str, Any] = {
    "random_state": 42,
    "train_size": 0.60,
    "validation_size": 0.20,
    "test_size": 0.20,
    "modeling": {
        "n_splits_cv": 5,
        "rare_route_threshold": 120,
        "rare_origin_threshold": 120,
        "rare_airport_threshold": 150,
    },
    "business_assumptions": {
        "base_capacity": 180,
        "avg_revenue_per_boarded_passenger": 260.0,
        "denied_boarding_compensation": 650.0,
        "soft_service_penalty": 120.0,
        "baseline_show_up_rate": 0.92,
        "attendance_elasticity": 0.50,
        "attendance_probability_floor": 0.75,
        "attendance_probability_ceiling": 0.995,
        "risk_tolerance": 0.05,
        "forecast_concentration": 80.0,
        "simulation_draws": 5000,
        "max_overbook_seats": 25,
    },
}


def ensure_directories() -> None:
    """Create the project directory structure if it does not already exist."""
    for path in [
        DATA_DIR / "raw",
        DATA_DIR / "processed",
        FIGURES_DIR,
        TABLES_DIR,
        MODELS_DIR,
        PROJECT_ROOT / "notebooks",
        PROJECT_ROOT / "src",
    ]:
        path.mkdir(parents=True, exist_ok=True)


def get_logger(name: str) -> logging.Logger:
    """Create a simple console logger."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger(name)


def setup_plot_style() -> None:
    """Use a consistent plotting theme for all outputs."""
    sns.set_theme(style="whitegrid", palette="colorblind")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 160,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "figure.titlesize": 14,
        }
    )


def load_raw_booking_data(path: Path | None = None) -> pd.DataFrame:
    """Load the raw booking CSV with a robust encoding fallback."""
    csv_path = path or RAW_DATA_PATH
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Expected raw data at {csv_path}. Place customer_booking.csv in data/raw/."
        )

    for encoding in ("utf-8", "latin1"):
        try:
            return pd.read_csv(csv_path, encoding=encoding)
        except UnicodeDecodeError:
            continue

    raise UnicodeDecodeError(
        "unknown",
        b"",
        0,
        1,
        f"Could not decode {csv_path} with utf-8 or latin1.",
    )


def save_json(payload: dict[str, Any], path: Path) -> None:
    """Save a JSON artifact with indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, default=_json_default)


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON artifact."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_dataframe(frame: pd.DataFrame, path: Path, index: bool = False) -> None:
    """Save a pandas DataFrame as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=index)


def save_figure(path: Path) -> None:
    """Persist the active matplotlib figure and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def _json_default(value: Any) -> Any:
    """Fallback serializer for numpy and pandas values."""
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return str(value)
