"""Streamlit UI for the Food Delivery Time Linear Regression model."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from model_utils import (
    TRAFFIC_OPTIONS,
    WEATHER_OPTIONS,
    ModelBundle,
    load_dataset,
    predict_delivery_time,
    train_and_evaluate,
)

st.set_page_config(
    page_title="Food delivery time predictor",
    page_icon=":material/delivery_dining:",
    layout="wide",
)

PRESETS: dict[str, dict[str, float | int | str]] = {
    "Short & clear": {
        "distance_km": 3.5,
        "preparation_time_min": 10,
        "courier_experience_yrs": 6.0,
        "weather": "Clear",
        "traffic_level": "Low",
    },
    "Rainy rush hour": {
        "distance_km": 11.5,
        "preparation_time_min": 18,
        "courier_experience_yrs": 3.0,
        "weather": "Rainy",
        "traffic_level": "High",
    },
    "Long snowy route": {
        "distance_km": 18.5,
        "preparation_time_min": 25,
        "courier_experience_yrs": 1.0,
        "weather": "Snowy",
        "traffic_level": "High",
    },
}


@st.cache_data(ttl="1h")
def get_dataset() -> pd.DataFrame:
    """Load and cache the raw food delivery dataset."""
    return load_dataset()


@st.cache_resource(max_entries=2)
def get_model_bundle(clean_outliers: bool) -> ModelBundle:
    """Train and cache the linear regression model bundle."""
    df = get_dataset()
    return train_and_evaluate(df, clean_outliers=clean_outliers)


def _apply_preset(preset_name: str) -> None:
    """Populate input widget state from a named scenario preset."""
    preset = PRESETS[preset_name]
    for key, value in preset.items():
        st.session_state[key] = value


# Initialize widget defaults in one place
st.session_state.setdefault("distance_km", 10.0)
st.session_state.setdefault("preparation_time_min", 15)
st.session_state.setdefault("courier_experience_yrs", 4.0)
st.session_state.setdefault("weather", "Clear")
st.session_state.setdefault("traffic_level", "Medium")
st.session_state.setdefault("clean_outliers", True)

with st.sidebar:
    st.subheader("Model settings", anchor=False)
    clean_outliers_choice = st.segmented_control(
        "Training mode",
        options=["Outlier-cleaned", "Full dataset"],
        default="Outlier-cleaned" if st.session_state["clean_outliers"] else "Full dataset",
        required=True,
        help=(
            "Outlier-cleaned removes extreme positive delay spikes (|residual - median| > 3.5 * MAD). "
            "Full dataset trims training outliers only and evaluates on all test rows."
        ),
    )
    clean_outliers = clean_outliers_choice == "Outlier-cleaned"
    st.session_state["clean_outliers"] = clean_outliers

bundle = get_model_bundle(clean_outliers=clean_outliers)

with st.sidebar:
    st.caption(
        f"Test R²: **{bundle.r2:.4f}** · 5-fold CV R²: **{bundle.cv_r2:.4f}**\n\n"
        f"Train rows: {bundle.n_train} · Test rows: {bundle.n_test}"
    )

st.title("Food delivery time predictor", anchor=False)
st.caption("Estimate order delivery time using the improved linear regression pipeline.")

with st.container(horizontal=True):
    st.badge("Linear regression", icon=":material/linear_scale:", color="orange")
    st.badge(f"R² {bundle.r2:.4f}", icon=":material/analytics:", color="green")
    st.badge(f"MAE {bundle.mae:.2f} min", icon=":material/schedule:", color="blue")

predict_tab, insights_tab = st.tabs(
    [":material/tune: Predict delivery time", ":material/insights: Model insights & data"],
    on_change="rerun",
)

if predict_tab.open:
    with predict_tab:
        input_col, output_col = st.columns([1.05, 1.0], gap="large")

        with input_col:
            with st.container(border=True):
                st.subheader("Order & route details", anchor=False)

                with st.container(horizontal=True, wrap=True):
                    for preset_name in PRESETS:
                        st.button(
                            preset_name,
                            key=f"preset_{preset_name}",
                            on_click=_apply_preset,
                            args=(preset_name,),
                            width="content",
                        )

                distance_km = st.slider(
                    "Distance (km)",
                    min_value=0.5,
                    max_value=25.0,
                    step=0.1,
                    key="distance_km",
                )
                preparation_time_min = st.slider(
                    "Preparation time (min)",
                    min_value=5,
                    max_value=35,
                    step=1,
                    key="preparation_time_min",
                )
                courier_experience_yrs = st.slider(
                    "Courier experience (years)",
                    min_value=0.0,
                    max_value=10.0,
                    step=0.5,
                    key="courier_experience_yrs",
                )
                traffic_level = st.segmented_control(
                    "Traffic level",
                    options=TRAFFIC_OPTIONS,
                    required=True,
                    key="traffic_level",
                )
                weather = st.segmented_control(
                    "Weather",
                    options=WEATHER_OPTIONS,
                    required=True,
                    key="weather",
                )

        selected_traffic = traffic_level or "Medium"
        selected_weather = weather or "Clear"

        pred_min, breakdown_df = predict_delivery_time(
            bundle=bundle,
            distance_km=float(distance_km),
            preparation_time_min=int(preparation_time_min),
            courier_experience_yrs=float(courier_experience_yrs),
            weather=selected_weather,
            traffic_level=selected_traffic,
        )
        rounded_min = max(1, round(pred_min))
        low_est = max(1, round(pred_min - bundle.mae))
        high_est = max(low_est + 1, round(pred_min + bundle.mae))

        travel_plus_base = float(
            breakdown_df.loc[breakdown_df["Factor"].str.startswith(("Base", "Distance")), "Minutes"].sum()
        )
        prep_part = float(
            breakdown_df.loc[breakdown_df["Factor"].str.startswith("Prep"), "Minutes"].sum()
        )
        cond_part = float(
            breakdown_df.loc[
                breakdown_df["Factor"].str.startswith(("Weather", "Traffic", "Experience")), "Minutes"
            ].sum()
        )

        with output_col:
            with st.container(border=True):
                st.subheader("Estimated delivery time", anchor=False)
                st.metric(
                    "Predicted total time",
                    f"{rounded_min} min",
                    delta=f"Typical range {low_est}–{high_est} min (±{bundle.mae:.1f} MAE)",
                    delta_color="off",
                )

                c1, c2, c3 = st.columns(3)
                c1.metric("Base + travel", f"{travel_plus_base:.1f} min", border=True, height="stretch")
                c2.metric("Prep time", f"{prep_part:.1f} min", border=True, height="stretch")
                c3.metric(
                    "Weather / traffic / exp",
                    f"{cond_part:+.1f} min",
                    border=True,
                    height="stretch",
                )

            with st.container(border=True):
                st.subheader("Minute contribution breakdown", anchor=False)
                chart_df = breakdown_df.copy()
                chart_df["Direction"] = chart_df["Minutes"].apply(
                    lambda m: "Reduces time" if m < 0 else "Adds time"
                )
                contrib_chart = (
                    alt.Chart(chart_df)
                    .mark_bar(cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("Minutes:Q", title="Contribution (minutes)"),
                        y=alt.Y("Factor:N", sort=None, title=None),
                        color=alt.Color(
                            "Direction:N",
                            scale=alt.Scale(
                                domain=["Adds time", "Reduces time"],
                                range=["#EA580C", "#22C55E"],
                            ),
                            legend=None,
                        ),
                        tooltip=[
                            alt.Tooltip("Factor:N", title="Factor"),
                            alt.Tooltip("Minutes:Q", title="Minutes", format="+.2f"),
                        ],
                    )
                    .properties(height=230)
                )
                st.altair_chart(
                    contrib_chart,
                    alt="Horizontal bar chart showing minute contributions to predicted delivery time",
                )

if insights_tab.open:
    with insights_tab:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test R² score", f"{bundle.r2:.4f}", border=True, height="stretch")
        m2.metric("5-fold CV R²", f"{bundle.cv_r2:.4f}", border=True, height="stretch")
        m3.metric("Test MAE", f"{bundle.mae:.2f} min", border=True, height="stretch")
        m4.metric("Test RMSE", f"{bundle.rmse:.2f} min", border=True, height="stretch")

        if bundle.clean_outliers:
            st.info(
                f"Removed {bundle.n_outliers_removed} extreme delay spikes (|residual - median| > 3.5 × MAD), "
                f"keeping {bundle.n_used} of {bundle.n_total} orders.",
                title="Outlier-cleaned evaluation",
                icon=":material/filter_alt:",
            )
        else:
            st.info(
                f"Evaluated on all {bundle.n_test} holdout rows (no test rows removed); "
                "training outliers were trimmed inside training only.",
                title="Full dataset evaluation",
                icon=":material/dataset:",
            )

        left_chart, right_table = st.columns([1.2, 1.0], gap="large")

        with left_chart:
            with st.container(border=True):
                st.subheader("Actual vs predicted (test split)", anchor=False)
                eval_df = bundle.eval_df
                min_val = float(min(eval_df["Actual_min"].min(), eval_df["Predicted_min"].min()))
                max_val = float(max(eval_df["Actual_min"].max(), eval_df["Predicted_min"].max()))
                diag_df = pd.DataFrame({"x": [min_val, max_val], "y": [min_val, max_val]})

                points = (
                    alt.Chart(eval_df)
                    .mark_circle(size=55, opacity=0.75)
                    .encode(
                        x=alt.X("Actual_min:Q", title="Actual delivery time (min)"),
                        y=alt.Y("Predicted_min:Q", title="Predicted delivery time (min)"),
                        color=alt.Color("Traffic_Level:N", title="Traffic"),
                        tooltip=[
                            alt.Tooltip("Distance_km:Q", title="Distance (km)", format=".2f"),
                            alt.Tooltip("Weather:N"),
                            alt.Tooltip("Traffic_Level:N", title="Traffic"),
                            alt.Tooltip("Actual_min:Q", title="Actual (min)"),
                            alt.Tooltip("Predicted_min:Q", title="Predicted (min)", format=".1f"),
                            alt.Tooltip("Residual_min:Q", title="Residual (min)", format="+.1f"),
                        ],
                    )
                )
                diag = (
                    alt.Chart(diag_df)
                    .mark_line(strokeDash=[5, 4], color="#71717A")
                    .encode(x="x:Q", y="y:Q")
                )
                st.altair_chart(
                    (points + diag).properties(height=340),
                    alt="Scatter plot of actual versus predicted delivery times on the test split",
                )

        with right_table:
            with st.container(border=True):
                st.subheader("Learned feature effects", anchor=False)
                st.dataframe(
                    bundle.coef_df,
                    hide_index=True,
                    column_config={
                        "Feature": st.column_config.TextColumn("Feature"),
                        "Effect (min)": st.column_config.NumberColumn(
                            "Effect (min)", format="%+.3f"
                        ),
                    },
                    alt="Table of linear regression coefficients in minutes",
                )

        with st.container(border=True):
            st.subheader("Sample training dataset (fd.csv)", anchor=False)
            raw_df = get_dataset().drop(columns=["Order_ID"])
            st.dataframe(
                raw_df.head(50),
                hide_index=True,
                alt="First 50 rows of the food delivery dataset",
            )
