from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "fd.csv"
ARTIFACT_PATH = BASE_DIR / "delivery_model.joblib"

TRAFFIC_LEVELS = ["Low", "Medium", "High"]
WEATHER_OPTIONS = ["Clear", "Foggy", "Rainy", "Snowy", "Windy"]
TIME_OF_DAY_OPTIONS = ["Morning", "Afternoon", "Evening", "Night"]
VEHICLE_TYPES = ["Bike", "Scooter", "Car"]

RAW_FEATURE_COLUMNS = [
    "Distance_km",
    "Weather",
    "Traffic_Level",
    "Time_of_Day",
    "Vehicle_Type",
    "Preparation_Time_min",
    "Courier_Experience_yrs",
]
FEATURE_COLUMNS = [
    *RAW_FEATURE_COLUMNS,
    "Distance_Squared",
    "Distance_prep",
]
TARGET_COLUMN = "Delivery_Time_min"


@dataclass
class ModelBundle:
    """Trained pipeline, evaluation data, and summary metadata."""

    pipeline: Pipeline
    metrics: dict[str, float]
    X_test: pd.DataFrame
    y_test: pd.Series
    y_pred: np.ndarray
    baseline_minutes: float
    feature_names: list[str]
    coefficients: np.ndarray


def load_and_clean_data(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load fd.csv and apply the exact preprocessing from main.ipynb."""
    df = pd.read_csv(csv_path)

    for col in ("Weather", "Traffic_Level", "Time_of_Day"):
        df[col] = df[col].fillna(df[col].mode()[0])
    df["Courier_Experience_yrs"] = df["Courier_Experience_yrs"].fillna(
        df["Courier_Experience_yrs"].mean()
    )

    if "Order_ID" in df.columns:
        df = df.drop(columns=["Order_ID"])

    df["Distance_Squared"] = df["Distance_km"] ** 2
    df["Distance_prep"] = df["Distance_km"] * df["Preparation_Time_min"]
    return df


def build_training_pipeline() -> Pipeline:
    """Construct the ColumnTransformer + StandardScaler + LinearRegression pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "oe",
                OrdinalEncoder(categories=[TRAFFIC_LEVELS]),
                ["Traffic_Level"],
            ),
            (
                "ohe",
                OneHotEncoder(drop="first", sparse_output=False),
                ["Weather", "Time_of_Day", "Vehicle_Type"],
            ),
        ],
        remainder="passthrough",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]
    )


def train_model_bundle(csv_path: Path = DATA_PATH) -> ModelBundle:
    """Train the model following main.ipynb (50/50 split, random_state=2)."""
    df = load_and_clean_data(csv_path)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.5, random_state=2
    )

    pipeline = build_training_pipeline()
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    metrics = {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(mean_squared_error(y_test, y_pred) ** 0.5),
        "r2": float(r2_score(y_test, y_pred)),
        "train_rows": float(len(X_train)),
        "test_rows": float(len(X_test)),
    }

    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    regressor: LinearRegression = pipeline.named_steps["regressor"]
    feature_names = list(preprocessor.get_feature_names_out())

    return ModelBundle(
        pipeline=pipeline,
        metrics=metrics,
        X_test=X_test.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        y_pred=y_pred,
        baseline_minutes=float(regressor.intercept_),
        feature_names=feature_names,
        coefficients=regressor.coef_,
    )


def save_model_bundle(bundle: ModelBundle, artifact_path: Path = ARTIFACT_PATH) -> Path:
    """Persist the trained model bundle to disk."""
    joblib.dump(bundle, artifact_path)
    return artifact_path


def load_or_train_model_bundle(
    artifact_path: Path = ARTIFACT_PATH,
    csv_path: Path = DATA_PATH,
) -> ModelBundle:
    """Load serialized model artifacts if present, otherwise train and save them."""
    if artifact_path.exists():
        loaded: Any = joblib.load(artifact_path)
        if isinstance(loaded, ModelBundle):
            return loaded
    bundle = train_model_bundle(csv_path)
    save_model_bundle(bundle, artifact_path)
    return bundle


def build_feature_frame(
    distance_km: float,
    weather: str,
    traffic_level: str,
    time_of_day: str,
    vehicle_type: str,
    preparation_time_min: int,
    courier_experience_yrs: float,
) -> pd.DataFrame:
    """Create a single-row model input DataFrame with engineered features."""
    return pd.DataFrame(
        [
            {
                "Distance_km": float(distance_km),
                "Weather": weather,
                "Traffic_Level": traffic_level,
                "Time_of_Day": time_of_day,
                "Vehicle_Type": vehicle_type,
                "Preparation_Time_min": int(preparation_time_min),
                "Courier_Experience_yrs": float(courier_experience_yrs),
                "Distance_Squared": float(distance_km) ** 2,
                "Distance_prep": float(distance_km) * int(preparation_time_min),
            }
        ]
    )[FEATURE_COLUMNS]


def predict_delivery_time(
    bundle: ModelBundle,
    distance_km: float,
    weather: str,
    traffic_level: str,
    time_of_day: str,
    vehicle_type: str,
    preparation_time_min: int,
    courier_experience_yrs: float,
) -> tuple[float, pd.DataFrame]:
    """Predict delivery time in minutes and return engineered input row."""
    input_df = build_feature_frame(
        distance_km=distance_km,
        weather=weather,
        traffic_level=traffic_level,
        time_of_day=time_of_day,
        vehicle_type=vehicle_type,
        preparation_time_min=preparation_time_min,
        courier_experience_yrs=courier_experience_yrs,
    )
    prediction = float(bundle.pipeline.predict(input_df)[0])
    return prediction, input_df


def predict_batch(bundle: ModelBundle, raw_df: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns, engineer features, and return batch predictions."""
    missing_cols = [col for col in RAW_FEATURE_COLUMNS if col not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {', '.join(missing_cols)}")

    feat_df = raw_df[RAW_FEATURE_COLUMNS].copy()
    for col in ("Weather", "Traffic_Level", "Time_of_Day", "Vehicle_Type"):
        if feat_df[col].isna().any():
            raise ValueError(f"Column '{col}' contains missing values.")
    for col in ("Distance_km", "Preparation_Time_min", "Courier_Experience_yrs"):
        feat_df[col] = pd.to_numeric(feat_df[col], errors="raise")
        if feat_df[col].isna().any():
            raise ValueError(f"Column '{col}' contains missing or non-numeric values.")

    feat_df["Distance_Squared"] = feat_df["Distance_km"] ** 2
    feat_df["Distance_prep"] = feat_df["Distance_km"] * feat_df["Preparation_Time_min"]

    preds = bundle.pipeline.predict(feat_df[FEATURE_COLUMNS])
    result_df = raw_df.copy()
    result_df["Predicted_Delivery_Time_min"] = np.round(np.maximum(1.0, preds), 2)
    return result_df


def compute_factor_contributions(
    bundle: ModelBundle, input_df: pd.DataFrame
) -> pd.DataFrame:
    """Break down the prediction relative to the model baseline (intercept)."""
    preprocessor = bundle.pipeline.named_steps["preprocessor"]
    scaler = bundle.pipeline.named_steps["scaler"]
    regressor = bundle.pipeline.named_steps["regressor"]

    encoded = preprocessor.transform(input_df)
    scaled = scaler.transform(encoded)[0]
    raw_contribs = scaled * regressor.coef_

    grouped: dict[str, float] = {
        "Distance (km)": 0.0,
        "Distance² (non-linear)": 0.0,
        "Preparation time": 0.0,
        "Distance × prep interaction": 0.0,
        "Traffic level": 0.0,
        "Weather": 0.0,
        "Time of day": 0.0,
        "Vehicle type": 0.0,
        "Courier experience": 0.0,
    }

    for name, value in zip(bundle.feature_names, raw_contribs, strict=True):
        val = float(value)
        if name == "oe__Traffic_Level":
            grouped["Traffic level"] += val
        elif name.startswith("ohe__Weather_"):
            grouped["Weather"] += val
        elif name.startswith("ohe__Time_of_Day_"):
            grouped["Time of day"] += val
        elif name.startswith("ohe__Vehicle_Type_"):
            grouped["Vehicle type"] += val
        elif name == "remainder__Distance_km":
            grouped["Distance (km)"] += val
        elif name == "remainder__Distance_Squared":
            grouped["Distance² (non-linear)"] += val
        elif name == "remainder__Preparation_Time_min":
            grouped["Preparation time"] += val
        elif name == "remainder__Courier_Experience_yrs":
            grouped["Courier experience"] += val
        elif name == "remainder__Distance_prep":
            grouped["Distance × prep interaction"] += val

    rows = [
        {"Factor": factor, "Impact (min)": impact}
        for factor, impact in grouped.items()
    ]
    contrib_df = pd.DataFrame(rows)
    contrib_df["AbsImpact"] = contrib_df["Impact (min)"].abs()
    contrib_df = contrib_df.sort_values("AbsImpact", ascending=False).drop(
        columns=["AbsImpact"]
    )
    return contrib_df.reset_index(drop=True)
