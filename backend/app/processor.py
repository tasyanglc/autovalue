"""Inference and dataset aggregation for the used-car valuation API."""

from collections.abc import Mapping
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


BACKEND_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BACKEND_DIR / "models" / "model_regresi.pkl"
DATA_PATH = BACKEND_DIR / "data" / "vehicles.csv"
REFERENCE_YEAR = datetime.now(timezone.utc).year
DATA_COLUMNS = [
    "price", "year", "VIN", "manufacturer", "model", "condition", "cylinders",
    "fuel", "odometer", "title_status", "transmission", "drive", "type",
    "paint_color", "seller_type", "image_count", "delivery_available",
    "odometer_broken", "odometer_rolled_over", "state", "lat", "long",
]
CATEGORICAL_COLUMNS = [
    "manufacturer", "model", "condition", "cylinders", "fuel", "title_status",
    "transmission", "drive", "type", "paint_color", "seller_type", "state",
]
SIMULATION_FEATURES = [
    "manufacturer", "model", "car_age", "odometer", "condition", "cylinders",
    "fuel", "title_status", "transmission", "drive", "type", "paint_color",
    "seller_type", "image_count", "delivery_available", "odometer_broken",
    "odometer_rolled_over",
]


class ModelNotAvailableError(RuntimeError):
    """Raised when the trained notebook artifact has not been deployed."""


@lru_cache(maxsize=1)
def _load_bundle() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        raise ModelNotAvailableError(
            "Model belum tersedia. Jalankan `python scripts/train_model.py` "
            "dari folder backend untuk membuat backend/models/model_regresi.pkl."
        )

    bundle = joblib.load(MODEL_PATH)
    required_keys = {"pipeline", "columns", "num_cols", "medians", "options"}
    missing = required_keys.difference(bundle)
    if missing:
        raise ModelNotAvailableError(
            f"Artefak model tidak sesuai format notebook. Kunci yang hilang: "
            f"{', '.join(sorted(missing))}."
        )
    return bundle


@lru_cache(maxsize=1)
def _load_listings() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH, usecols=DATA_COLUMNS, low_memory=False)
    for column in ["price", "year", "odometer", "image_count", "lat", "long"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in ["delivery_available", "odometer_broken", "odometer_rolled_over"]:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0).astype(int)

    for column in CATEGORICAL_COLUMNS:
        df[column] = df[column].fillna("unknown").astype(str).str.strip()

    df = df.loc[
        df["price"].between(500, 200_000)
        & df["year"].between(1990, REFERENCE_YEAR + 1)
    ].copy()
    duplicate_vin = df["VIN"].notna() & df.duplicated("VIN", keep="last")
    df = df.loc[~duplicate_vin].copy()
    df["car_age"] = (REFERENCE_YEAR - df["year"]).clip(lower=0)
    df["odometer"] = df["odometer"].where(df["odometer"].between(0, 500_000))
    df = df.drop_duplicates(
        subset=["manufacturer", "model", "car_age", "odometer", "price", "state"],
        keep="last",
    )
    return df.reset_index(drop=True)


def _default_row(bundle: dict[str, Any]) -> dict[str, Any]:
    """Build a complete row so the sklearn ColumnTransformer receives every column."""
    numeric = set(bundle["num_cols"])
    medians = bundle["medians"]
    options = bundle["options"]
    return {
        column: medians.get(column, 0)
        if column in numeric
        else (options.get(column) or ["unknown"])[0]
        for column in bundle["columns"]
    }


def get_model_info() -> dict[str, Any]:
    """Return fields and choices needed by a prediction form."""
    bundle = _load_bundle()
    return {
        "model_name": bundle.get("nama_model", "Regresi harga mobil"),
        "mae_test": bundle.get("mae"),
        "numeric_features": bundle["num_cols"],
        "categorical_options": bundle["options"],
        "required_features": bundle["columns"],
    }


def get_metadata() -> dict[str, Any]:
    """Return sorted dataset-backed options for both dashboards."""
    df = _load_listings()
    manufacturers = sorted(
        value for value in df["manufacturer"].unique().tolist() if value != "unknown"
    )
    models_by_manufacturer: dict[str, list[str]] = {}
    for manufacturer, group in df.groupby("manufacturer", sort=True):
        if manufacturer != "unknown":
            models_by_manufacturer[manufacturer] = sorted(
                value for value in group["model"].unique().tolist() if value != "unknown"
            )

    categorical_options = {
        column: sorted(value for value in df[column].unique().tolist() if value != "unknown")
        for column in CATEGORICAL_COLUMNS
        if column not in {"manufacturer", "model", "state"}
    }
    return {
        "manufacturers": manufacturers,
        "models_by_manufacturer": models_by_manufacturer,
        "categorical_options": categorical_options,
        "numeric_ranges": {
            "year": {"min": 1995, "max": REFERENCE_YEAR, "default": min(2019, REFERENCE_YEAR)},
            "odometer": {"min": 0, "max": 300_000, "default": 55_000},
        },
        "states": sorted(value for value in df["state"].unique().tolist() if value != "unknown"),
        "reference_year": REFERENCE_YEAR,
    }


def _filtered_market(
    manufacturer: str | None,
    state: str | None,
    min_year: int | None,
    max_year: int | None,
    body_type: str | None,
) -> pd.DataFrame:
    df = _load_listings()
    if manufacturer:
        df = df.loc[df["manufacturer"].str.casefold() == manufacturer.casefold()]
    if state:
        df = df.loc[df["state"].str.casefold() == state.casefold()]
    if min_year is not None:
        df = df.loc[df["year"] >= min_year]
    if max_year is not None:
        df = df.loc[df["year"] <= max_year]
    if body_type:
        df = df.loc[df["type"].str.casefold() == body_type.casefold()]
    return df


def get_market_overview(
    manufacturer: str | None = None,
    state: str | None = None,
    min_year: int | None = None,
    max_year: int | None = None,
    body_type: str | None = None,
) -> dict[str, Any]:
    """Aggregate historical market metrics and chart series for the explorer."""
    df = _filtered_market(manufacturer, state, min_year, max_year, body_type)
    clean = df.loc[df["title_status"].str.casefold() == "clean"]
    valid_odometer = df["odometer"].dropna()

    def grouped_prices(column: str) -> list[dict[str, Any]]:
        grouped = (
            df.groupby(column, dropna=False)
            .agg(listings=("price", "size"), median_price=("price", "median"))
            .reset_index()
            .sort_values("listings", ascending=False)
            .head(12)
        )
        return [
            {
                "name": str(row[column]),
                "listings": int(row["listings"]),
                "median_price": round(float(row["median_price"]), 2),
            }
            for _, row in grouped.iterrows()
        ]

    states = (
        df.groupby("state")
        .agg(
            listings=("price", "size"),
            median_price=("price", "median"),
            lat=("lat", "median"),
            long=("long", "median"),
        )
        .reset_index()
        .sort_values("median_price", ascending=False)
    )
    state_summary = [
        {
            "state": str(row["state"]),
            "listings": int(row["listings"]),
            "median_price": round(float(row["median_price"]), 2),
            "lat": float(row["lat"]) if pd.notna(row["lat"]) else None,
            "long": float(row["long"]) if pd.notna(row["long"]) else None,
        }
        for _, row in states.iterrows()
    ]
    manufacturers = (
        df.groupby("manufacturer")
        .agg(listings=("price", "size"), average_price=("price", "mean"))
        .reset_index()
        .sort_values("listings", ascending=False)
        .head(10)
    )
    top_manufacturers = [
        {
            "manufacturer": str(row["manufacturer"]),
            "listings": int(row["listings"]),
            "average_price": round(float(row["average_price"]), 2),
        }
        for _, row in manufacturers.iterrows()
    ]
    return {
        "kpis": {
            "total_clean_listings": int(len(clean)),
            "median_market_price": round(float(df["price"].median()), 2) if not df.empty else None,
            "average_odometer": round(float(valid_odometer.mean()), 0) if not valid_odometer.empty else None,
            "average_vehicle_age": round(float(df["car_age"].mean()), 1) if not df.empty else None,
        },
        "state_summary": state_summary,
        "condition_distribution": grouped_prices("condition"),
        "body_type_distribution": grouped_prices("type"),
        "top_manufacturers": top_manufacturers,
        "filters": {
            "manufacturer": manufacturer,
            "state": state,
            "min_year": min_year,
            "max_year": max_year,
            "body_type": body_type,
        },
    }


def _resolved_location(comparables: pd.DataFrame, df: pd.DataFrame) -> dict[str, Any]:
    located = comparables.dropna(subset=["lat", "long"])
    if len(located) >= 5:
        return {
            "state": str(located["state"].mode().iloc[0]),
            "lat": float(located["lat"].median()),
            "long": float(located["long"].median()),
            "basis": "matched_listings",
            "comparable_count": int(len(comparables)),
        }

    national = df.dropna(subset=["lat", "long"])
    return {
        "state": str(national["state"].mode().iloc[0]) if not national.empty else "unknown",
        "lat": float(national["lat"].median()) if not national.empty else 39.8283,
        "long": float(national["long"].median()) if not national.empty else -98.5795,
        "basis": "us_national_baseline",
        "comparable_count": int(len(comparables)),
    }


def _model_frame(features: Mapping[str, Any], bundle: dict[str, Any]) -> pd.DataFrame:
    row = _default_row(bundle)
    row.update({key: value for key, value in features.items() if value is not None})
    return pd.DataFrame([row], columns=bundle["columns"])


def _predict_frame(frame: pd.DataFrame, bundle: dict[str, Any]) -> np.ndarray:
    prediction = bundle["pipeline"].predict(frame[bundle["columns"]])
    return np.clip(np.asarray(prediction, dtype=float), 500, 200_000)


def simulate(features: dict[str, Any]) -> dict[str, Any]:
    """Run valuation, sensitivity curves, and comparable-listing analysis."""
    bundle = _load_bundle()
    df = _load_listings()
    year = int(features["year"])
    model_features = {
        **{key: features[key] for key in SIMULATION_FEATURES if key in features},
        "car_age": REFERENCE_YEAR - year,
    }

    comparables = df.loc[
        (df["manufacturer"].str.casefold() == features["manufacturer"].casefold())
        & (df["model"].str.casefold() == features["model"].casefold())
        & ((df["year"] - year).abs() <= 3)
    ].copy()
    comparables["year_distance"] = (comparables["year"] - year).abs()
    comparables["odometer_distance"] = (
        comparables["odometer"] - int(features["odometer"])
    ).abs().fillna(500_000)
    comparables = comparables.sort_values(["year_distance", "odometer_distance"]).head(100)

    location = _resolved_location(comparables, df)
    model_features.update({key: location[key] for key in ["state", "lat", "long"]})
    estimate = float(_predict_frame(_model_frame(model_features, bundle), bundle)[0])
    mae = max(float(bundle.get("mae") or estimate * 0.1), 0)
    age_curve: list[dict[str, Any]] = []
    for age in range(16):
        row_features = {**model_features, "car_age": age}
        age_curve.append({
            "age": age,
            "year": REFERENCE_YEAR - age,
            "predicted_price": round(float(_predict_frame(_model_frame(row_features, bundle), bundle)[0]), 2),
        })

    odometer_curve: list[dict[str, Any]] = []
    for odometer in range(0, 250_001, 25_000):
        row_features = {**model_features, "odometer": odometer}
        odometer_curve.append({
            "odometer": odometer,
            "predicted_price": round(float(_predict_frame(_model_frame(row_features, bundle), bundle)[0]), 2),
        })

    listings: list[dict[str, Any]] = []
    if len(comparables) >= 5:
        candidates = comparables.dropna(subset=["odometer", "lat", "long"]).copy()
        candidate_features = candidates[bundle["columns"]].copy()
        candidate_predictions = _predict_frame(candidate_features, bundle)
        candidates["predicted_price"] = candidate_predictions
        for _, row in candidates.head(10).iterrows():
            listings.append({
                "state": str(row["state"]),
                "lat": float(row["lat"]),
                "long": float(row["long"]),
                "year": int(row["year"]),
                "odometer": int(row["odometer"]),
                "condition": str(row["condition"]),
                "actual_price": round(float(row["price"]), 2),
                "predicted_price": round(float(row["predicted_price"]), 2),
            })

    return {
        "valuation": {
            "estimated_price": round(estimate, 2),
            "confidence_range": {
                "min": round(max(500, estimate - mae), 2),
                "max": round(min(200_000, estimate + mae), 2),
            },
            "location_basis": location["basis"],
            "comparable_count": location["comparable_count"],
        },
        "simulation_curves": {
            "age_depreciation": age_curve,
            "odometer_sensitivity": odometer_curve,
        },
        "market_recommendations": {
            "available": len(comparables) >= 5 and bool(listings),
            "total_matches": int(len(comparables)),
            "listings": listings,
        },
    }


def predict(features: dict[str, Any]) -> dict[str, Any]:
    """Predict a used-car price in USD using the notebook's trained pipeline."""
    bundle = _load_bundle()
    allowed = set(bundle["columns"])
    unknown = set(features).difference(allowed)
    if unknown:
        raise ValueError(f"Fitur tidak dikenali: {', '.join(sorted(unknown))}")

    value = float(_predict_frame(_model_frame(features, bundle), bundle)[0])
    return {
        "predicted_price_usd": round(value, 2),
        "model_name": bundle.get("nama_model", "Regresi harga mobil"),
        "mae_test": bundle.get("mae"),
    }
