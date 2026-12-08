from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from model_utils import (
    DATA_PATH,
    RAW_FEATURE_COLUMNS,
    TIME_OF_DAY_OPTIONS,
    TRAFFIC_LEVELS,
    VEHICLE_TYPES,
    WEATHER_OPTIONS,
    ModelBundle,
    compute_factor_contributions,
    load_and_clean_data,
    load_or_train_model_bundle,
    predict_batch,
    predict_delivery_time,
)

st.set_page_config(
    page_title="Food delivery ETA predictor",
    page_icon=":material/delivery_dining:",
    layout="wide",
)

DEFAULTS = {
    "distance_km": 8.0,
    "prep_time_min": 15,
    "courier_exp_yrs": 4.5,
    "weather": "Clear",
    "traffic_level": "Medium",
    "time_of_day": "Evening",
    "vehicle_type": "Scooter",
}

VIEW_OPTIONS = {
    "predict": ":material/schedule: Predict ETA",
    "insights": ":material/analytics: Model insights",
    "batch": ":material/table_view: Dataset & batch predict",
}

MODE_OPTIONS = {
    "custom": ":material/tune: Custom order",
    "sample": ":material/dataset: Test sample",
}


def init_session_state() -> None:
    """Initialize widget defaults once per session."""
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if "input_mode" not in st.session_state:
        st.session_state["input_mode"] = "custom"
    if "sample_idx" not in st.session_state:
        st.session_state["sample_idx"] = 0


def reset_custom_defaults() -> None:
    """Restore custom order inputs to baseline defaults."""
    for key, value in DEFAULTS.items():
        st.session_state[key] = value


def load_sample_into_custom(sample_row: pd.Series) -> None:
    """Populate custom order widgets from a test dataset row."""
    st.session_state["distance_km"] = float(sample_row["Distance_km"])
    st.session_state["prep_time_min"] = int(sample_row["Preparation_Time_min"])
    st.session_state["courier_exp_yrs"] = float(round(sample_row["Courier_Experience_yrs"], 1))
    st.session_state["weather"] = str(sample_row["Weather"])
    st.session_state["traffic_level"] = str(sample_row["Traffic_Level"])
    st.session_state["time_of_day"] = str(sample_row["Time_of_Day"])
    st.session_state["vehicle_type"] = str(sample_row["Vehicle_Type"])
    st.session_state["input_mode"] = "custom"


@st.cache_resource
def get_bundle() -> ModelBundle:
    return load_or_train_model_bundle()


@st.cache_data
def get_cleaned_dataset() -> pd.DataFrame:
    return load_and_clean_data(DATA_PATH)


def build_contribution_chart(contrib_df: pd.DataFrame) -> alt.Chart:
    """Horizontal diverging bar chart of per-factor impacts in minutes."""
    chart_df = contrib_df.copy()
    chart_df["Direction"] = np.where(
        chart_df["Impact (min)"] >= 0, "Adds time", "Saves time"
    )
    chart = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadius=4)
        .encode(
            x=alt.X("Impact (min):Q", title="Impact vs baseline (minutes)"),
            y=alt.Y(
                "Factor:N",
                sort=alt.EncodingSortField(field="Impact (min)", order="descending"),
                title=None,
            ),
            color=alt.Color(
                "Direction:N",
                scale=alt.Scale(
                    domain=["Adds time", "Saves time"],
                    range=["#EA580C", "#059669"],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("Factor:N", title="Factor"),
                alt.Tooltip("Impact (min):Q", title="Impact (min)", format="+.2f"),
            ],
        )
        .properties(height=270)
    )
    zero_rule = alt.Chart(pd.DataFrame([{"x": 0}])).mark_rule(color="#64748B").encode(x="x:Q")
    return (chart + zero_rule).configure_axis(grid=True)


def build_distance_curve_chart(
    bundle: ModelBundle,
    current_distance: float,
    current_eta: float,
    weather: str,
    traffic_level: str,
    time_of_day: str,
    vehicle_type: str,
    prep_time_min: int,
    courier_exp_yrs: float,
) -> alt.LayerChart:
    """Line chart showing predicted ETA across distances under current conditions."""
    distances = np.linspace(0.5, 20.0, 40)
    curve_df = pd.DataFrame(
        {
            "Distance_km": distances,
            "Weather": weather,
            "Traffic_Level": traffic_level,
            "Time_of_Day": time_of_day,
            "Vehicle_Type": vehicle_type,
            "Preparation_Time_min": prep_time_min,
            "Courier_Experience_yrs": courier_exp_yrs,
            "Distance_Squared": distances**2,
            "Distance_prep": distances * prep_time_min,
        }
    )
    curve_df["Predicted_ETA"] = bundle.pipeline.predict(curve_df)

    line = (
        alt.Chart(curve_df)
        .mark_line(strokeWidth=2.5, color="#EA580C")
        .encode(
            x=alt.X("Distance_km:Q", title="Distance (km)"),
            y=alt.Y("Predicted_ETA:Q", title="Predicted delivery time (min)"),
            tooltip=[
                alt.Tooltip("Distance_km:Q", title="Distance (km)", format=".1f"),
                alt.Tooltip("Predicted_ETA:Q", title="Predicted ETA (min)", format=".1f"),
            ],
        )
    )

    point_df = pd.DataFrame(
        [{"Distance_km": current_distance, "Predicted_ETA": current_eta}]
    )
    point = (
        alt.Chart(point_df)
        .mark_point(size=120, filled=True, color="#2563EB")
        .encode(
            x="Distance_km:Q",
            y="Predicted_ETA:Q",
            tooltip=[
                alt.Tooltip("Distance_km:Q", title="Selected distance (km)", format=".2f"),
                alt.Tooltip("Predicted_ETA:Q", title="Selected ETA (min)", format=".1f"),
            ],
        )
    )
    return (line + point).properties(height=250)


def build_actual_vs_pred_chart(bundle: ModelBundle) -> alt.LayerChart:
    """Scatter plot of test-set actual vs predicted delivery times."""
    eval_df = bundle.X_test.copy()
    eval_df["Actual_min"] = bundle.y_test
    eval_df["Predicted_min"] = bundle.y_pred
    eval_df["Residual_min"] = eval_df["Actual_min"] - eval_df["Predicted_min"]

    min_val = float(min(eval_df["Actual_min"].min(), eval_df["Predicted_min"].min()))
    max_val = float(max(eval_df["Actual_min"].max(), eval_df["Predicted_min"].max()))
    diag_df = pd.DataFrame({"x": [min_val, max_val], "y": [min_val, max_val]})

    scatter = (
        alt.Chart(eval_df)
        .mark_circle(size=45, opacity=0.65)
        .encode(
            x=alt.X("Actual_min:Q", title="Actual delivery time (min)"),
            y=alt.Y("Predicted_min:Q", title="Predicted delivery time (min)"),
            color=alt.Color("Traffic_Level:N", title="Traffic level"),
            tooltip=[
                alt.Tooltip("Actual_min:Q", title="Actual (min)", format=".1f"),
                alt.Tooltip("Predicted_min:Q", title="Predicted (min)", format=".1f"),
                alt.Tooltip("Residual_min:Q", title="Error (min)", format="+.1f"),
                alt.Tooltip("Distance_km:Q", title="Distance (km)", format=".2f"),
                alt.Tooltip("Weather:N", title="Weather"),
                alt.Tooltip("Traffic_Level:N", title="Traffic"),
            ],
        )
    )
    ideal = (
        alt.Chart(diag_df)
        .mark_line(strokeDash=[5, 4], color="#64748B", strokeWidth=1.5)
        .encode(x="x:Q", y="y:Q")
    )
    return (scatter + ideal).properties(height=340)


def build_coefficients_chart(bundle: ModelBundle) -> alt.Chart:
    """Bar chart of standardized LinearRegression coefficients."""
    clean_names = [
        name.replace("oe__", "")
        .replace("ohe__", "")
        .replace("remainder__", "")
        .replace("_", " ")
        for name in bundle.feature_names
    ]
    coef_df = pd.DataFrame(
        {
            "Feature": clean_names,
            "Coefficient": bundle.coefficients,
            "Sign": np.where(bundle.coefficients >= 0, "Increases ETA", "Decreases ETA"),
        }
    )
    return (
        alt.Chart(coef_df)
        .mark_bar(cornerRadius=4)
        .encode(
            x=alt.X("Coefficient:Q", title="Standardized weight"),
            y=alt.Y(
                "Feature:N",
                sort=alt.EncodingSortField(field="Coefficient", order="descending"),
                title=None,
            ),
            color=alt.Color(
                "Sign:N",
                scale=alt.Scale(
                    domain=["Increases ETA", "Decreases ETA"],
                    range=["#EA580C", "#059669"],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("Feature:N", title="Feature"),
                alt.Tooltip("Coefficient:Q", title="Weight", format="+.3f"),
            ],
        )
        .properties(height=340)
    )


init_session_state()
bundle = get_bundle()

with st.sidebar:
    st.subheader("Food delivery ETA", icon=":material/delivery_dining:")
    st.caption(
        "Interactive prediction interface powered by the Linear Regression pipeline "
        "from `main.ipynb`."
    )

    input_mode = st.segmented_control(
        "Input mode",
        options=list(MODE_OPTIONS.keys()),
        format_func=lambda opt: MODE_OPTIONS[opt],
        key="input_mode",
        width="stretch",
    )
    if input_mode is None:
        input_mode = "custom"

    if input_mode == "sample":
        max_idx = len(bundle.X_test) - 1
        st.number_input(
            f"Test order index (0–{max_idx})",
            min_value=0,
            max_value=max_idx,
            step=1,
            key="sample_idx",
        )
        if st.button(
            "Random test order",
            icon=":material/shuffle:",
            width="stretch",
            key="random_sample_btn",
        ):
            st.session_state["sample_idx"] = int(np.random.default_rng().integers(0, max_idx + 1))
            st.rerun()

    st.divider()
    st.caption("Model evaluation (500 test orders)")
    st.metric("R² score", f"{bundle.metrics['r2']:.3f}")
    st.metric("Test MAE", f"{bundle.metrics['mae']:.2f} min")


st.title("Food delivery time predictor")
st.caption(
    "Estimate order delivery duration using distance, preparation time, traffic, weather, "
    "time of day, vehicle type, and courier experience."
)

active_view = st.segmented_control(
    "Workspace view",
    options=list(VIEW_OPTIONS.keys()),
    default="predict",
    format_func=lambda opt: VIEW_OPTIONS[opt],
    label_visibility="collapsed",
    key="active_view",
)
if active_view is None:
    active_view = "predict"

if active_view == "predict":
    left_col, right_col = st.columns([1.0, 1.25], gap="large")

    with left_col:
        with st.container(border=True):
            if input_mode == "custom":
                header_row = st.container(
                    horizontal=True,
                    horizontal_alignment="distribute",
                    vertical_alignment="center",
                )
                with header_row:
                    st.subheader("Order parameters", anchor=False)
                    st.button(
                        "Reset",
                        icon=":material/restart_alt:",
                        on_click=reset_custom_defaults,
                        key="reset_btn",
                    )

                distance_km = st.slider(
                    "Delivery distance (km)",
                    min_value=0.5,
                    max_value=25.0,
                    step=0.1,
                    format="%.1f km",
                    key="distance_km",
                )
                prep_time_min = st.slider(
                    "Preparation time (min)",
                    min_value=5,
                    max_value=35,
                    step=1,
                    format="%d min",
                    key="prep_time_min",
                )
                courier_exp_yrs = st.slider(
                    "Courier experience (years)",
                    min_value=0.0,
                    max_value=10.0,
                    step=0.5,
                    format="%.1f yrs",
                    key="courier_exp_yrs",
                )

                traffic_level = st.segmented_control(
                    "Traffic level",
                    options=TRAFFIC_LEVELS,
                    key="traffic_level",
                    width="stretch",
                )
                if traffic_level is None:
                    traffic_level = DEFAULTS["traffic_level"]

                vehicle_type = st.segmented_control(
                    "Vehicle type",
                    options=VEHICLE_TYPES,
                    key="vehicle_type",
                    width="stretch",
                )
                if vehicle_type is None:
                    vehicle_type = DEFAULTS["vehicle_type"]

                weather = st.segmented_control(
                    "Weather condition",
                    options=WEATHER_OPTIONS,
                    key="weather",
                    width="stretch",
                )
                if weather is None:
                    weather = DEFAULTS["weather"]

                time_of_day = st.segmented_control(
                    "Time of day",
                    options=TIME_OF_DAY_OPTIONS,
                    key="time_of_day",
                    width="stretch",
                )
                if time_of_day is None:
                    time_of_day = DEFAULTS["time_of_day"]

                actual_time: float | None = None
            else:
                sample_idx = int(st.session_state["sample_idx"])
                sample_row = bundle.X_test.iloc[sample_idx]
                actual_time = float(bundle.y_test.iloc[sample_idx])

                distance_km = float(sample_row["Distance_km"])
                prep_time_min = int(sample_row["Preparation_Time_min"])
                courier_exp_yrs = float(sample_row["Courier_Experience_yrs"])
                traffic_level = str(sample_row["Traffic_Level"])
                vehicle_type = str(sample_row["Vehicle_Type"])
                weather = str(sample_row["Weather"])
                time_of_day = str(sample_row["Time_of_Day"])

                st.subheader(f"Test sample #{sample_idx}", anchor=False)
                sample_summary = pd.DataFrame(
                    [
                        {"Feature": "Distance (km)", "Value": f"{distance_km:.2f} km"},
                        {"Feature": "Preparation time", "Value": f"{prep_time_min} min"},
                        {"Feature": "Courier experience", "Value": f"{courier_exp_yrs:.1f} yrs"},
                        {"Feature": "Traffic level", "Value": traffic_level},
                        {"Feature": "Weather", "Value": weather},
                        {"Feature": "Time of day", "Value": time_of_day},
                        {"Feature": "Vehicle type", "Value": vehicle_type},
                    ]
                )
                st.dataframe(
                    sample_summary,
                    hide_index=True,
                    alt="Selected test sample input parameters",
                )
                st.button(
                    "Edit in custom mode",
                    icon=":material/edit:",
                    on_click=load_sample_into_custom,
                    args=(sample_row,),
                    width="stretch",
                    key="copy_sample_btn",
                )

        with st.container(border=True):
            st.markdown("**Engineered features passed to model**")
            eng_col1, eng_col2 = st.columns(2)
            eng_col1.metric(
                "Distance²",
                f"{distance_km ** 2:.1f}",
                help="Quadratic distance feature engineered in main.ipynb",
                border=True,
                height="stretch",
            )
            eng_col2.metric(
                "Distance × prep",
                f"{distance_km * prep_time_min:.1f}",
                help="Interaction term between distance and preparation time",
                border=True,
                height="stretch",
            )

    predicted_eta, input_df = predict_delivery_time(
        bundle=bundle,
        distance_km=distance_km,
        weather=weather,
        traffic_level=traffic_level,
        time_of_day=time_of_day,
        vehicle_type=vehicle_type,
        preparation_time_min=prep_time_min,
        courier_experience_yrs=courier_exp_yrs,
    )
    clamped_eta = max(1.0, predicted_eta)
    mae = bundle.metrics["mae"]
    low_bound = max(1.0, clamped_eta - mae)
    high_bound = clamped_eta + mae

    with right_col:
        with st.container(border=True):
            st.subheader("Estimated delivery duration", anchor=False)
            if predicted_eta < 1.0:
                st.warning(
                    f"Raw linear model output was {predicted_eta:.1f} min; displayed ETA is clamped to 1.0 min.",
                    title="Out-of-range linear extrapolation",
                )

            k1, k2, k3 = st.columns(3)
            delta_vs_base = clamped_eta - bundle.baseline_minutes
            k1.metric(
                "Predicted ETA",
                f"{clamped_eta:.1f} min",
                delta=f"{delta_vs_base:+.1f} min vs avg",
                delta_color="inverse",
                border=True,
                height="stretch",
            )
            k2.metric(
                "Expected window (±MAE)",
                f"{low_bound:.0f}–{high_bound:.0f} min",
                delta=f"±{mae:.1f} min",
                delta_color="off",
                border=True,
                height="stretch",
            )
            if actual_time is not None:
                err = clamped_eta - actual_time
                k3.metric(
                    "Actual delivery time",
                    f"{actual_time:.0f} min",
                    delta=f"{err:+.1f} min error",
                    delta_color="off",
                    border=True,
                    height="stretch",
                )
            else:
                transit_est = max(0.0, clamped_eta - prep_time_min)
                k3.metric(
                    "Est. transit time",
                    f"{transit_est:.1f} min",
                    delta=f"{prep_time_min} min prep",
                    delta_color="off",
                    border=True,
                    height="stretch",
                )

        with st.container(border=True):
            st.subheader("Why this ETA?", anchor=False)
            st.caption(
                f"Exact feature contributions relative to the model baseline ({bundle.baseline_minutes:.1f} min)."
            )
            contrib_df = compute_factor_contributions(bundle, input_df)
            st.altair_chart(
                build_contribution_chart(contrib_df),
                alt="Horizontal bar chart of factor contributions to predicted delivery time",
            )

        with st.container(border=True):
            st.subheader("Distance sensitivity", anchor=False)
            st.caption("How predicted ETA changes across 0.5–20 km under your selected conditions.")
            st.altair_chart(
                build_distance_curve_chart(
                    bundle=bundle,
                    current_distance=distance_km,
                    current_eta=clamped_eta,
                    weather=weather,
                    traffic_level=traffic_level,
                    time_of_day=time_of_day,
                    vehicle_type=vehicle_type,
                    prep_time_min=prep_time_min,
                    courier_exp_yrs=courier_exp_yrs,
                ),
                alt="Line chart of predicted delivery time versus distance with current order highlighted",
            )

elif active_view == "insights":
    with st.grid(4):
        st.metric("Test MAE", f"{bundle.metrics['mae']:.2f} min", border=True, height="stretch")
        st.metric("Test RMSE", f"{bundle.metrics['rmse']:.2f} min", border=True, height="stretch")
        st.metric("R² score", f"{bundle.metrics['r2']:.4f}", border=True, height="stretch")
        st.metric(
            "Train / test split",
            f"{int(bundle.metrics['train_rows'])} / {int(bundle.metrics['test_rows'])}",
            border=True,
            height="stretch",
        )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.subheader("Actual vs predicted (test set)", anchor=False)
            st.caption("Dashed line marks perfect prediction (actual = predicted).")
            st.altair_chart(
                build_actual_vs_pred_chart(bundle),
                alt="Scatter plot of actual versus predicted delivery times across 500 test orders",
            )
    with c2:
        with st.container(border=True):
            st.subheader("Standardized model weights", anchor=False)
            st.caption("LinearRegression coefficients fitted on StandardScaler features.")
            st.altair_chart(
                build_coefficients_chart(bundle),
                alt="Bar chart of standardized linear regression feature weights",
            )

else:
    dataset_df = get_cleaned_dataset()

    with st.container(border=True):
        st.subheader("Batch prediction from CSV", anchor=False)
        st.caption(
            f"Upload a CSV containing {', '.join(RAW_FEATURE_COLUMNS)}."
        )
        uploaded = st.file_uploader(
            "Upload orders CSV",
            type=["csv"],
            key="batch_uploader",
        )
        if uploaded is not None:
            try:
                batch_raw = pd.read_csv(uploaded)
                result_df = predict_batch(bundle, batch_raw)
                st.success(
                    f"Generated predictions for {len(result_df)} orders.",
                    title="Batch inference complete",
                )
                st.dataframe(
                    result_df,
                    hide_index=True,
                    alt="Batch food delivery time predictions",
                )
                st.download_button(
                    "Download predictions CSV",
                    data=result_df.to_csv(index=False).encode("utf-8"),
                    file_name="delivery_predictions.csv",
                    mime="text/csv",
                    width="stretch",
                    icon=":material/download:",
                )
            except ValueError as exc:
                st.error(str(exc), title="Invalid CSV data")
            except Exception as exc:
                st.error(f"Could not process uploaded file: {exc}", title="Batch prediction error")

    with st.container(border=True):
        st.subheader("Training & evaluation dataset (`fd.csv`)", anchor=False)
        st.caption(
            "1,000 orders after notebook imputation (mode for categorical columns, mean for courier experience)."
        )
        filter_col1, filter_col2 = st.columns(2)
        with filter_col1:
            weather_filter = st.pills(
                "Filter by weather",
                options=WEATHER_OPTIONS,
                selection_mode="multi",
                key="data_weather_filter",
            )
        with filter_col2:
            traffic_filter = st.pills(
                "Filter by traffic level",
                options=TRAFFIC_LEVELS,
                selection_mode="multi",
                key="data_traffic_filter",
            )

        filtered = dataset_df
        if weather_filter:
            filtered = filtered[filtered["Weather"].isin(weather_filter)]
        if traffic_filter:
            filtered = filtered[filtered["Traffic_Level"].isin(traffic_filter)]

        st.dataframe(
            filtered,
            hide_index=True,
            alt="Cleaned food delivery orders dataset",
        )
