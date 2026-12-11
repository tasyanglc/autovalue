"""Latih dan ekspor model harga mobil dari data yang dipakai notebook.

Jalankan dari folder backend:
    python scripts/train_model.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


BACKEND_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BACKEND_DIR / "data" / "vehicles.csv"
MODEL_PATH = BACKEND_DIR / "models" / "model_regresi.pkl"


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning steps from regresi_harga_mobil.ipynb."""
    for column in ["price", "year", "odometer", "lat", "long", "image_count"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    posting_year = pd.to_datetime(df["posting_date"], errors="coerce", utc=True).dt.year
    df["car_age"] = posting_year - df["year"]

    duplicate_vin = df["VIN"].notna() & df.duplicated("VIN", keep="last")
    df = df.loc[~duplicate_vin].copy()
    drop_columns = [
        "id", "url", "region_url", "image_url", "image_urls", "description", "title", "VIN",
        "size", "county", "other_attributes", "monthly_payment", "updated_date", "address_street",
        "address_city", "address_state", "address_postal_code", "address_country", "region",
        "posting_date",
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


def build_model(numeric_columns: list[str], categorical_columns: list[str]) -> TransformedTargetRegressor:
    preprocess = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric_columns),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100), categorical_columns),
    ])
    pipeline = Pipeline([
        ("prep", preprocess),
        ("model", MLPRegressor(
            hidden_layer_sizes=(64, 32), alpha=0.001, batch_size=256,
            max_iter=30, random_state=42,
        )),
    ])
    return TransformedTargetRegressor(
        regressor=pipeline,
        transformer=make_pipeline(
            FunctionTransformer(np.log1p, inverse_func=np.expm1, check_inverse=False),
            StandardScaler(),
        ),
    )


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA_PATH}")

    df = clean_data(pd.read_csv(DATA_PATH, low_memory=False))
    train_df, test_df = train_test_split(df, test_size=0.3, random_state=42)
    x_train, y_train = train_df.drop(columns="price"), train_df["price"]
    x_test, y_test = test_df.drop(columns="price"), test_df["price"]
    numeric_columns = x_train.select_dtypes(include="number").columns.tolist()
    categorical_columns = [column for column in x_train.columns if column not in numeric_columns]

    model = build_model(numeric_columns, categorical_columns)
    model.fit(x_train, y_train)
    prediction = np.clip(model.predict(x_test), 500, 200_000)
    mae = mean_absolute_error(y_test, prediction)
    metrics = {
        "mae_test": float(mae),
        "rmse_test": float(np.sqrt(mean_squared_error(y_test, prediction))),
        "r2_test": float(r2_score(y_test, prediction)),
    }
    bundle = {
        "pipeline": model,
        "nama_model": "MLP",
        "columns": x_train.columns.tolist(),
        "num_cols": numeric_columns,
        "medians": x_train[numeric_columns].median().to_dict(),
        "options": {column: x_train[column].value_counts().index.tolist() for column in categorical_columns},
        "model_by_brand": x_train.groupby("manufacturer")["model"].apply(
            lambda values: values.value_counts().index.tolist()
        ).to_dict(),
        "latlong": train_df.groupby("state")[["lat", "long"]].median().to_dict("index"),
        "mae": float(mae),
        "metrics": metrics,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)
    print(f"Model tersimpan: {MODEL_PATH}")
    print({key: round(value, 4) for key, value in metrics.items()})


if __name__ == "__main__":
    main()
