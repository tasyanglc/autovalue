"""Latih dan ekspor model regresi v2 dan klasifikasi harga mobil dari dataset notebook.

Jalankan dari folder backend:
    python scripts/train_model.py
"""

from pathlib import Path
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = BACKEND_DIR / "data" / "vehicles.csv"
FALLBACK_DATA_PATH = Path(r"C:\Users\muham\Downloads\Datsci Learning\vehicles.csv")
REGRESSION_MODEL_PATH = BACKEND_DIR / "models" / "model_regresi_v2.pkl"
CLASSIFICATION_MODEL_PATH = BACKEND_DIR / "models" / "model_klasifikasi.pkl"


def resolve_data_path() -> Path:
    env_path = os.environ.get("VEHICLES_DATA_PATH")
    if env_path and Path(env_path).exists():
        return Path(env_path)
    if DEFAULT_DATA_PATH.exists():
        return DEFAULT_DATA_PATH
    if FALLBACK_DATA_PATH.exists():
        return FALLBACK_DATA_PATH
    raise FileNotFoundError(
        f"Dataset tidak ditemukan di {DEFAULT_DATA_PATH} maupun {FALLBACK_DATA_PATH}"
    )


def clean_base_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the shared cleaning steps from both notebooks."""
    for column in ["price", "year", "odometer", "lat", "long", "image_count"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    posting_year = pd.to_datetime(df["posting_date"], errors="coerce", utc=True).dt.year
    df["car_age"] = posting_year - df["year"]

    duplicate_vin = df["VIN"].notna() & df.duplicated("VIN", keep="last")
    df = df.loc[~duplicate_vin].copy()

    drop_columns = [
        "id", "url", "region_url", "image_url", "image_urls", "description", "VIN",
        "size", "county", "other_attributes", "monthly_payment", "updated_date",
        "address_street", "address_city", "address_state", "address_postal_code",
        "address_country", "region", "posting_date",
    ]
    df = df.drop(columns=drop_columns, errors="ignore")
    df = df.dropna(subset=["price"])
    categorical = df.select_dtypes(exclude="number").columns
    df[categorical] = df[categorical].fillna("unknown").astype(str)

    df = df.loc[df["price"].between(500, 200_000) & (df["year"] >= 1990)].copy()
    df.loc[df["odometer"] > 500_000, "odometer"] = np.nan
    df = df.drop(columns="year")
    dedupe_key = ["manufacturer", "model", "car_age", "odometer", "price", "state"]
    return df.drop_duplicates(subset=dedupe_key, keep="last").copy()


def train_regression_v2(df_base: pd.DataFrame) -> dict:
    """Train the final MLP regression v2 pipeline (with title + derived features)."""
    df = df_base.copy()
    df["mil_per_tahun"] = df["odometer"] / df["car_age"].clip(lower=1)
    df["log_odometer"] = np.log1p(df["odometer"])
    df["title"] = df["title"].str.lower()

    train_df, test_df = train_test_split(df, test_size=0.3, random_state=42)
    x_train, y_train = train_df.drop(columns="price"), train_df["price"]
    x_test, y_test = test_df.drop(columns="price"), test_df["price"]

    num_cols = x_train.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in x_train.columns if c not in num_cols and c != "title"]

    preprocess = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100), cat_cols),
        ("title", TfidfVectorizer(
            token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
            ngram_range=(1, 2),
            min_df=20,
            max_features=1000,
        ), "title"),
    ])

    pipe = Pipeline([
        ("prep", preprocess),
        ("model", MLPRegressor(
            hidden_layer_sizes=(128, 64),
            alpha=0.001,
            learning_rate_init=0.005,
            batch_size=256,
            max_iter=100,
            early_stopping=True,
            n_iter_no_change=5,
            random_state=42,
        )),
    ])
    model = TransformedTargetRegressor(
        regressor=pipe,
        transformer=make_pipeline(
            FunctionTransformer(np.log1p, inverse_func=np.expm1, check_inverse=False),
            StandardScaler(),
        ),
    )

    print("Training Regression v2 (MLP)...")
    model.fit(x_train, y_train)
    pred = np.clip(model.predict(x_test), 500, 200_000)
    mae = float(mean_absolute_error(y_test, pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    r2 = float(r2_score(y_test, pred))
    print(f"Regression v2 Test -> MAE: ${mae:,.0f}, RMSE: ${rmse:,.0f}, R2: {r2:.4f}")

    return {
        "pipeline": model,
        "nama_model": "MLP (Regresi v2)",
        "columns": x_train.columns.tolist(),
        "num_cols": num_cols,
        "medians": x_train[num_cols].median().to_dict(),
        "options": {c: x_train[c].value_counts().index.tolist() for c in cat_cols},
        "model_by_brand": x_train.groupby("manufacturer")["model"]
                                 .apply(lambda s: s.value_counts().index.tolist()).to_dict(),
        "latlong": train_df.groupby("state")[["lat", "long"]].median().to_dict("index"),
        "mae": mae,
        "metrics": {"mae_test": mae, "rmse_test": rmse, "r2_test": r2},
    }


def train_classification(df_base: pd.DataFrame) -> dict:
    """Train the final MLP classification pipeline (murah / menengah / mahal)."""
    df = df_base.drop(columns=["title"], errors="ignore").copy()
    train_df, test_df = train_test_split(df, test_size=0.3, random_state=42)
    train_df, test_df = train_df.copy(), test_df.copy()

    q1, q2 = train_df["price"].quantile([1 / 3, 2 / 3])
    labels = ["murah", "menengah", "mahal"]
    for data in [train_df, test_df]:
        data["kategori"] = pd.cut(
            data["price"],
            bins=[-np.inf, q1, q2, np.inf],
            labels=labels,
        ).astype(str)

    x_train = train_df.drop(columns=["price", "kategori"])
    x_test = test_df.drop(columns=["price", "kategori"])
    y_train, y_test = train_df["kategori"], test_df["kategori"]

    num_cols = x_train.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in x_train.columns if c not in num_cols]

    preprocess = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100), cat_cols),
    ])

    pipe = Pipeline([
        ("prep", preprocess),
        ("model", MLPClassifier(
            hidden_layer_sizes=(64,),
            alpha=0.05,
            learning_rate_init=0.001,
            batch_size=256,
            max_iter=30,
            random_state=42,
        )),
    ])

    print("Training Classification (MLP)...")
    pipe.fit(x_train, y_train)
    pred = pipe.predict(x_test)
    acc = float(accuracy_score(y_test, pred))
    f1 = float(f1_score(y_test, pred, average="macro"))
    print(f"Classification Test -> Accuracy: {acc:.4f}, F1: {f1:.4f}, q1=${q1:,.0f}, q2=${q2:,.0f}")

    return {
        "pipeline": pipe,
        "nama_model": "MLP (Klasifikasi)",
        "columns": x_train.columns.tolist(),
        "num_cols": num_cols,
        "medians": x_train[num_cols].median().to_dict(),
        "options": {c: x_train[c].value_counts().index.tolist() for c in cat_cols},
        "model_by_brand": x_train.groupby("manufacturer")["model"]
                                 .apply(lambda s: s.value_counts().index.tolist()).to_dict(),
        "latlong": train_df.groupby("state")[["lat", "long"]].median().to_dict("index"),
        "q1": float(q1),
        "q2": float(q2),
        "labels": labels,
        "accuracy_test": acc,
        "f1_test": f1,
    }


def main() -> None:
    data_path = resolve_data_path()
    print(f"Loading dataset from {data_path}...")
    df_raw = pd.read_csv(data_path, low_memory=False)
    df_base = clean_base_data(df_raw)
    print(f"Cleaned dataset shape: {df_base.shape}")

    REGRESSION_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    reg_bundle = train_regression_v2(df_base)
    joblib.dump(reg_bundle, REGRESSION_MODEL_PATH, compress=3)
    print(f"Saved {REGRESSION_MODEL_PATH}")

    cls_bundle = train_classification(df_base)
    joblib.dump(cls_bundle, CLASSIFICATION_MODEL_PATH, compress=3)
    print(f"Saved {CLASSIFICATION_MODEL_PATH}")


if __name__ == "__main__":
    main()
