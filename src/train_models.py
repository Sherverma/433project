"""Model training, calibration, and selection."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .feature_engineering import run_feature_engineering
from .utils import (
    DEFAULT_CONFIG,
    FEATURE_DATA_PATH,
    MODELS_DIR,
    TABLES_DIR,
    get_logger,
    load_json,
    save_dataframe,
    save_json,
)


LOGGER = get_logger(__name__)


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """Create a preprocessing block shared by all candidate models."""
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ],
    )


def get_candidate_models(random_state: int) -> dict[str, Any]:
    """Define the candidate models used in the project."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=350,
            max_depth=14,
            min_samples_leaf=4,
            random_state=random_state,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=220,
            learning_rate=0.05,
            max_depth=3,
            random_state=random_state,
        ),
    }


def metric_bundle(y_true: pd.Series, probabilities: np.ndarray) -> dict[str, float]:
    """Compute classification metrics that matter for decision support."""
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "log_loss": float(log_loss(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
    }


def run_training(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Train candidate models, calibrate the winner, and save artifacts."""
    cfg = config or DEFAULT_CONFIG
    random_state = cfg["random_state"]
    model_cfg = cfg["modeling"]

    LOGGER.info("Loading feature set.")
    if not FEATURE_DATA_PATH.exists():
        run_feature_engineering(config=cfg)

    feature_df = pd.read_csv(FEATURE_DATA_PATH)
    metadata = load_json(TABLES_DIR / "feature_metadata.json")
    numeric_features = metadata["numeric_features"]
    categorical_features = metadata["categorical_features"]
    feature_columns = numeric_features + categorical_features

    X = feature_df[feature_columns]
    y = feature_df["booking_complete"]

    LOGGER.info("Creating stratified train/validation/test split.")
    X_train, X_temp, y_train, y_temp, train_idx, temp_idx = train_test_split(
        X,
        y,
        feature_df["record_id"],
        test_size=(cfg["validation_size"] + cfg["test_size"]),
        random_state=random_state,
        stratify=y,
    )
    X_val, X_test, y_val, y_test, val_idx, test_idx = train_test_split(
        X_temp,
        y_temp,
        temp_idx,
        test_size=cfg["test_size"] / (cfg["validation_size"] + cfg["test_size"]),
        random_state=random_state,
        stratify=y_temp,
    )

    split_table = pd.concat(
        [
            pd.DataFrame({"record_id": train_idx, "split": "train"}),
            pd.DataFrame({"record_id": val_idx, "split": "validation"}),
            pd.DataFrame({"record_id": test_idx, "split": "test"}),
        ],
        ignore_index=True,
    ).sort_values("record_id")
    save_dataframe(split_table, TABLES_DIR / "data_splits.csv")

    models = get_candidate_models(random_state=random_state)
    cv = StratifiedKFold(
        n_splits=model_cfg["n_splits_cv"],
        shuffle=True,
        random_state=random_state,
    )
    scoring = {
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
        "neg_log_loss": "neg_log_loss",
        "neg_brier_score": "neg_brier_score",
    }

    cv_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    validation_predictions: list[pd.DataFrame] = []

    LOGGER.info("Training candidate models.")
    for model_name, estimator in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocess", build_preprocessor(numeric_features, categorical_features)),
                ("model", estimator),
            ]
        )

        cv_results = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
        )
        cv_rows.append(
            {
                "model_name": model_name,
                "cv_roc_auc_mean": np.mean(cv_results["test_roc_auc"]),
                "cv_pr_auc_mean": np.mean(cv_results["test_average_precision"]),
                "cv_log_loss_mean": -np.mean(cv_results["test_neg_log_loss"]),
                "cv_brier_mean": -np.mean(cv_results["test_neg_brier_score"]),
            }
        )

        pipeline.fit(X_train, y_train)
        val_prob = pipeline.predict_proba(X_val)[:, 1]
        row = {"model_name": model_name}
        row.update(metric_bundle(y_val, val_prob))
        validation_rows.append(row)

        validation_predictions.append(
            pd.DataFrame(
                {
                    "record_id": val_idx.to_numpy(),
                    "actual": y_val.to_numpy(),
                    "probability": val_prob,
                    "model_name": model_name,
                }
            )
        )

    cv_table = pd.DataFrame(cv_rows).sort_values("cv_log_loss_mean")
    validation_table = pd.DataFrame(validation_rows).sort_values(
        ["log_loss", "brier_score", "roc_auc"],
        ascending=[True, True, False],
    )
    save_dataframe(cv_table, TABLES_DIR / "model_cv_metrics.csv")
    save_dataframe(validation_table, TABLES_DIR / "model_validation_metrics.csv")
    save_dataframe(pd.concat(validation_predictions, ignore_index=True), TABLES_DIR / "validation_predictions.csv")

    best_model_name = validation_table.iloc[0]["model_name"]
    LOGGER.info("Selected %s as the final base model.", best_model_name)

    X_train_val = pd.concat([X_train, X_val], axis=0)
    y_train_val = pd.concat([y_train, y_val], axis=0)

    best_pipeline = Pipeline(
        steps=[
            ("preprocess", build_preprocessor(numeric_features, categorical_features)),
            ("model", models[best_model_name]),
        ]
    )
    calibrated_model = CalibratedClassifierCV(
        estimator=best_pipeline,
        method="isotonic",
        cv=3,
    )
    calibrated_model.fit(X_train_val, y_train_val)

    test_prob = calibrated_model.predict_proba(X_test)[:, 1]
    test_metrics = metric_bundle(y_test, test_prob)

    test_predictions = feature_df.merge(split_table, on="record_id", how="left")
    test_predictions = test_predictions.loc[test_predictions["split"] == "test"].copy()
    test_predictions["actual"] = y_test.to_numpy()
    test_predictions["probability"] = test_prob
    save_dataframe(test_predictions, TABLES_DIR / "test_predictions.csv")
    save_dataframe(pd.DataFrame([{"model_name": best_model_name, **test_metrics}]), TABLES_DIR / "final_test_metrics.csv")

    model_artifact = {
        "best_model_name": best_model_name,
        "feature_columns": feature_columns,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "test_metrics": test_metrics,
        "validation_metrics_table": validation_table.to_dict(orient="records"),
    }
    save_json(model_artifact, TABLES_DIR / "model_artifact_summary.json")
    joblib.dump(calibrated_model, MODELS_DIR / "final_calibrated_model.joblib")

    return {
        "model": calibrated_model,
        "feature_df": feature_df,
        "feature_columns": feature_columns,
        "validation_predictions": pd.concat(validation_predictions, ignore_index=True),
        "test_predictions": test_predictions,
        "split_table": split_table,
        "best_model_name": best_model_name,
        "test_metrics": test_metrics,
    }


if __name__ == "__main__":
    run_training()
