"""Model training, evaluation, and prediction helpers for food delivery time estimation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = Path(__file__).resolve().parent / "fd.csv"

NUMERIC_FEATURES = ["Distance_km", "Preparation_Time_min", "Courier_Experience_yrs"]
CATEGORICAL_FEATURES = ["Weather", "Traffic_Level"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "Delivery_Time_min"

WEATHER_OPTIONS = ["Clear", "Windy", "Rainy", "Foggy", "Snowy"]
TRAFFIC_OPTIONS = ["Low", "Medium", "High"]

# Explicitly fix reference categories so baseline is Clear weather & Low traffic
_OHE_CATEGORIES = [
    ["Clear", "Windy", "Rainy", "Foggy", "Snowy"],
    ["Low", "Medium", "High"],
]


@dataclass(frozen=True)
class ModelBundle:
    """Trained linear regression pipeline and evaluation diagnostics."""

    pipeline: Pipeline
    clean_outliers: bool
    r2: float
    cv_r2: float
    mae: float
    rmse: float
    n_total: int
    n_used: int
    n_outliers_removed: int
    n_train: int
    n_test: int
    eval_df: pd.DataFrame
    coef_df: pd.DataFrame


def build_pipeline() -> Pipeline:
    """Create the preprocessing and linear regression pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        (
                            "ohe",
                            OneHotEncoder(
                                categories=_OHE_CATEGORIES,
                                drop="first",
                                sparse_output=False,
                                handle_unknown="ignore",
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", LinearRegression())])


def load_dataset(csv_path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load the food delivery dataset from disk."""
    return pd.read_csv(csv_path)


def _mad_inlier_mask(residuals: pd.Series | np.ndarray, z_thresh: float = 3.5) -> np.ndarray:
    """Identify inliers using Median Absolute Deviation on regression residuals."""
    res_arr = np.asarray(residuals, dtype=float)
    med = float(np.median(res_arr))
    mad = float(np.median(np.abs(res_arr - med))) * 1.4826
    if mad == 0:
        return np.ones(len(res_arr), dtype=bool)
    return np.abs(res_arr - med) <= z_thresh * mad


def _format_coef_name(raw_name: str) -> str:
    """Convert ColumnTransformer output name into a readable label."""
    if raw_name.startswith("num__"):
        mapping = {
            "num__Distance_km": "Distance (per km)",
            "num__Preparation_Time_min": "Preparation time (per min)",
            "num__Courier_Experience_yrs": "Courier experience (per yr)",
        }
        return mapping.get(raw_name, raw_name.removeprefix("num__"))
    if raw_name.startswith("cat__Weather_"):
        return f"Weather: {raw_name.removeprefix('cat__Weather_')} (vs Clear)"
    if raw_name.startswith("cat__Traffic_Level_"):
        return f"Traffic: {raw_name.removeprefix('cat__Traffic_Level_')} (vs Low)"
    return raw_name


def train_and_evaluate(
    df: pd.DataFrame,
    clean_outliers: bool = True,
    test_size: float = 0.2,
    random_state: int = 2,
) -> ModelBundle:
    """Train the linear regression model and compute holdout and CV metrics."""
    n_total = len(df)
    X_all = df[FEATURES].copy()
    y_all = df[TARGET].copy()

    if clean_outliers:
        probe = build_pipeline()
        probe.fit(X_all, y_all)
        inlier_mask = _mad_inlier_mask(y_all - probe.predict(X_all), z_thresh=3.5)
        X_model = X_all.loc[inlier_mask].reset_index(drop=True)
        y_model = y_all.loc[inlier_mask].reset_index(drop=True)
        n_outliers_removed = int((~inlier_mask).sum())
    else:
        X_model = X_all.reset_index(drop=True)
        y_model = y_all.reset_index(drop=True)
        n_outliers_removed = 0

    X_train, X_test, y_train, y_test = train_test_split(
        X_model, y_model, test_size=test_size, random_state=random_state
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    pipe = build_pipeline()

    if clean_outliers:
        cv_r2 = float(cross_val_score(pipe, X_model, y_model, cv=cv, scoring="r2").mean())
        pipe.fit(X_train, y_train)
    else:
        # Train-only MAD outlier filtering per fold and on the training split
        fold_scores: list[float] = []
        for tr_idx, te_idx in cv.split(X_model):
            fold_pipe = build_pipeline()
            X_tr_f, X_te_f = X_model.iloc[tr_idx], X_model.iloc[te_idx]
            y_tr_f, y_te_f = y_model.iloc[tr_idx], y_model.iloc[te_idx]
            fold_pipe.fit(X_tr_f, y_tr_f)
            tr_mask = _mad_inlier_mask(y_tr_f - fold_pipe.predict(X_tr_f), z_thresh=3.5)
            fold_pipe.fit(X_tr_f.loc[tr_mask], y_tr_f.loc[tr_mask])
            fold_scores.append(r2_score(y_te_f, fold_pipe.predict(X_te_f)))
        cv_r2 = float(np.mean(fold_scores))

        pipe.fit(X_train, y_train)
        train_mask = _mad_inlier_mask(y_train - pipe.predict(X_train), z_thresh=3.5)
        pipe.fit(X_train.loc[train_mask], y_train.loc[train_mask])

    y_pred = pipe.predict(X_test)
    r2 = float(r2_score(y_test, y_pred))
    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(mean_squared_error(y_test, y_pred) ** 0.5)

    eval_df = X_test.copy()
    eval_df["Actual_min"] = y_test.values
    eval_df["Predicted_min"] = np.round(y_pred, 2)
    eval_df["Residual_min"] = np.round(y_test.values - y_pred, 2)

    lr: LinearRegression = pipe.named_steps["model"]
    pre: ColumnTransformer = pipe.named_steps["preprocessor"]
    feat_names = [_format_coef_name(n) for n in pre.get_feature_names_out()]
    coef_df = pd.DataFrame(
        {
            "Feature": ["Base intercept (Clear, Low traffic)"] + feat_names,
            "Effect (min)": np.round(np.concatenate([[lr.intercept_], lr.coef_]), 3),
        }
    )

    return ModelBundle(
        pipeline=pipe,
        clean_outliers=clean_outliers,
        r2=r2,
        cv_r2=cv_r2,
        mae=mae,
        rmse=rmse,
        n_total=n_total,
        n_used=len(X_model),
        n_outliers_removed=n_outliers_removed,
        n_train=len(X_train),
        n_test=len(X_test),
        eval_df=eval_df,
        coef_df=coef_df,
    )


def predict_delivery_time(
    bundle: ModelBundle,
    distance_km: float,
    preparation_time_min: int,
    courier_experience_yrs: float,
    weather: str,
    traffic_level: str,
) -> tuple[float, pd.DataFrame]:
    """Predict delivery time in minutes and return an additive factor breakdown."""
    row = pd.DataFrame(
        [
            {
                "Distance_km": float(distance_km),
                "Preparation_Time_min": int(preparation_time_min),
                "Courier_Experience_yrs": float(courier_experience_yrs),
                "Weather": weather,
                "Traffic_Level": traffic_level,
            }
        ]
    )
    pred = float(bundle.pipeline.predict(row)[0])

    pre: ColumnTransformer = bundle.pipeline.named_steps["preprocessor"]
    lr: LinearRegression = bundle.pipeline.named_steps["model"]
    encoded = pre.transform(row)[0]
    raw_names = list(pre.get_feature_names_out())
    contribs = dict(zip(raw_names, encoded * lr.coef_))

    weather_contrib = sum(v for k, v in contribs.items() if k.startswith("cat__Weather_"))
    traffic_contrib = sum(v for k, v in contribs.items() if k.startswith("cat__Traffic_Level_"))

    breakdown = pd.DataFrame(
        [
            {"Factor": "Base offset", "Minutes": float(lr.intercept_)},
            {"Factor": f"Distance ({distance_km:.1f} km)", "Minutes": float(contribs["num__Distance_km"])},
            {
                "Factor": f"Prep time ({preparation_time_min} min)",
                "Minutes": float(contribs["num__Preparation_Time_min"]),
            },
            {"Factor": f"Weather ({weather})", "Minutes": float(weather_contrib)},
            {"Factor": f"Traffic ({traffic_level})", "Minutes": float(traffic_contrib)},
            {
                "Factor": f"Experience ({courier_experience_yrs:.1f} yrs)",
                "Minutes": float(contribs["num__Courier_Experience_yrs"]),
            },
        ]
    )
    breakdown["Minutes"] = breakdown["Minutes"].round(2)
    return pred, breakdown
