
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from src.features import (
    prepare_history,
    build_forecast_features,
    align_features,
    risk_level
)

st.set_page_config(
    page_title="Bangladesh Electricity Forecast",
    page_icon="⚡",
    layout="wide"
)


@st.cache_resource
def load_artifacts():

    demand_model = joblib.load(
        'artifacts/demand_model.pkl'
    )

    load_model = joblib.load(
        'artifacts/load_model.pkl'
    )

    dhaka_model = joblib.load(
        'artifacts/dhaka_model.pkl'
    )

    with open(
        'artifacts/feature_columns.json'
    ) as f:

        columns = json.load(f)

    with open(
        'artifacts/dhaka_features.json'
    ) as f:

        dhaka_columns = json.load(f)

    return (
        demand_model,
        load_model,
        dhaka_model,
        columns,
        dhaka_columns
    )


(
    demand_model,
    load_model,
    dhaka_model,
    columns,
    dhaka_columns
) = load_artifacts()


st.title("⚡ Bangladesh Electricity Forecasting")

st.markdown(
    "National Electricity Demand and "
    "Dhaka Load Shedding Forecast"
)

st.sidebar.header("Forecast Settings")

history = pd.read_csv(
    'data/electricity_history.csv'
)

uploaded = st.sidebar.file_uploader(
    "Upload updated electricity data",
    type=['csv']
)

if uploaded is not None:

    updated = pd.read_csv(uploaded)

    history = pd.concat(
        [history, updated],
        ignore_index=True
    )

try:

    history = prepare_history(history)

except Exception as e:

    st.error(str(e))
    st.stop()


latest_date = history.index.max()

tomorrow = (
    datetime.now(
        ZoneInfo("Asia/Dhaka")
    ).date()
    + timedelta(days=1)
)

st.sidebar.write(
    "Latest available data:",
    latest_date.date()
)

mode = st.sidebar.radio(
    "Forecast Mode",
    [
        "Tomorrow's Forecast",
        "Historical Demonstration"
    ]
)

if mode == "Tomorrow's Forecast":

    date = pd.Timestamp(tomorrow)

else:

    date = pd.Timestamp(
        st.sidebar.date_input(
            "Target Date",
            value=latest_date.date(),
            min_value=(
                history.index.min()
                + pd.Timedelta(days=30)
            ).date(),
            max_value=(
                latest_date
                + pd.Timedelta(days=1)
            ).date()
        )
    )

st.subheader(
    f"Forecast Date: {date.date()}"
)

holiday_categories = sorted(
    history['Holiday_cat']
    .dropna()
    .astype(str)
    .unique()
)

holiday_categories = list(
    dict.fromkeys(
        ['Unknown'] + holiday_categories
    )
)

holiday = st.sidebar.selectbox(
    "Holiday Category",
    holiday_categories
)

try:

    X = build_forecast_features(
        history,
        date,
        holiday
    )

except Exception as e:

    st.warning(str(e))

    st.info(
        "Upload recent operational records "
        "or select a historical demonstration date."
    )

    st.stop()


st.sidebar.subheader("Historical Inputs")

scenario_mode = st.sidebar.checkbox(
    "Enable scenario testing",
    value=False
)

if scenario_mode:

    st.warning(
        "Scenario mode changes historical inputs "
        "while keeping other rolling features fixed. "
        "Results are sensitivity tests."
    )

    temperature = st.sidebar.number_input(
        "Previous-day Temperature (°C)",
        min_value=1.0,
        max_value=55.0,
        value=float(
            X['temperature_lag_1d'].iloc[0]
        )
    )

    constraint_names = [
        'Gas/LF Limitation',
        'Coal Limitation',
        'Kaptai Limitation',
        'Plant Maintenance'
    ]

    constraints = []

    for i, name in enumerate(constraint_names):

        col = f'constraint_{i+1}_lag_1d'

        default = X[col].iloc[0]

        if pd.isna(default):
            default = 0

        value = st.sidebar.number_input(
            f"{name} (MW)",
            min_value=0.0,
            value=max(0.0, float(default))
        )

        X[col] = value

        constraints.append(value)

    X['temperature_lag_1d'] = temperature

    X['total_constraint_mw'] = sum(
        constraints
    )

    X['cooling_degree_28'] = max(
        0, temperature - 28
    )

    X['cooling_degree_30'] = max(
        0, temperature - 30
    )

    for lag in [1, 7, 14]:

        col = f'demand_lag_{lag}d'

        X[col] = st.sidebar.number_input(
            f"Demand {lag} Day(s) Ago (MW)",
            min_value=0.0,
            value=max(
                0.0,
                float(X[col].iloc[0])
            )
        )


if st.button(
    "Generate Electricity Forecast",
    type="primary"
):

    X_national = align_features(
        X,
        columns
    )

    X_dhaka = align_features(
        X,
        dhaka_columns
    )

    demand = max(
        0.0,
        demand_model.predict(X_national)[0]
    )

    national_load = max(
        0.0,
        load_model.predict(X_national)[0]
    )

    dhaka_load = max(
        0.0,
        dhaka_model.predict(X_dhaka)[0]
    )

    st.subheader("National Forecast")

    col1, col2 = st.columns(2)

    col1.metric(
        "Evening Peak Demand",
        f"{demand:,.2f} MW"
    )

    col2.metric(
        "National Load Shedding",
        f"{national_load:,.2f} MW"
    )

    st.divider()

    st.subheader("Dhaka Load Shedding Forecast")

    st.metric(
        "Predicted Dhaka Load Shedding",
        f"{dhaka_load:,.2f} MW"
    )

    risk = risk_level(
        dhaka_load,
        region='dhaka'
    )

    if risk == 'High':

        st.error(
            "HIGH LOAD SHEDDING RISK"
        )

    elif risk == 'Moderate':

        st.warning(
            "MODERATE LOAD SHEDDING RISK"
        )

    else:

        st.success(
            "LOW LOAD SHEDDING RISK"
        )

    if dhaka_load >= 10:

        st.warning(
            "Significant load shedding expected."
        )

    else:

        st.info(
            "Significant load shedding not expected."
        )

    st.subheader("Last 30 Days Load Shedding")

    recent = history.loc[
        history.index < date
    ].tail(30)

    st.line_chart(
        recent[
            [
                'Dhaka_load',
                'total_load_shedding'
            ]
        ]
    )

    st.subheader("Historical Electricity Demand")

    st.line_chart(
        recent[
            'Max. Demand at eve. peak (Generation end)'
        ]
    )

    st.caption(
        "This is a machine learning estimate "
        "for the Dhaka grid zone, not an official "
        "area-specific power outage schedule."
    )

    st.caption(
        "Risk thresholds are project-defined."
    )


with st.expander("Model Evaluation Results"):

    evaluation = pd.read_csv(
        'artifacts/model_evaluation.csv',
        index_col=0
    )

    st.dataframe(evaluation)
