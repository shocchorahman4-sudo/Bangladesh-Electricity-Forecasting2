
import numpy as np
import pandas as pd

DEMAND = 'Max. Demand at eve. peak (Generation end)'

GENERATION = 'Evening-peak Generation (Generation end)'

TEMPERATURE = 'Maximum Temperature in Dhaka was'

CONSTRAINTS = [
    'Gas/LF limitation',
    'Coal supply Limitation',
    'Low water level in Kaptai lake',
    'Plants under shut down/ maintenance'
]


def prepare_history(history):

    history = history.copy()

    history.columns = history.columns.str.strip()

    if 'Date' in history.columns:

        history['Date'] = pd.to_datetime(
            history['Date'],
            errors='coerce'
        )

        history = history.dropna(
            subset=['Date']
        ).set_index('Date')

    history.index = pd.to_datetime(
        history.index
    ).normalize()

    history = history[
        ~history.index.duplicated(keep='last')
    ]

    history = history.sort_index().asfreq('D')

    load_cols = [
        col for col in history.columns
        if col.endswith('_load')
    ]

    if len(load_cols) != 9:
        raise ValueError(
            "Nine regional load columns are required."
        )

    required = [
        DEMAND,
        GENERATION,
        TEMPERATURE,
        'Dhaka_load'
    ] + CONSTRAINTS

    missing = set(required) - set(history.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    for col in set(required + load_cols):

        history[col] = pd.to_numeric(
            history[col],
            errors='coerce'
        )

    history['total_load_shedding'] = (
        history[load_cols].sum(
            axis=1,
            min_count=9
        )
    )

    return history


def build_forecast_features(
    history,
    date,
    holiday='Unknown'
):

    history = prepare_history(history)

    date = pd.Timestamp(date).normalize()

    history = history.loc[
        history.index < date
    ]

    expected_dates = pd.date_range(
        date - pd.Timedelta(days=30),
        date - pd.Timedelta(days=1),
        freq='D'
    )

    if not expected_dates.isin(history.index).all():

        raise ValueError(
            "The latest 30 days of historical "
            "data are required."
        )

    # Fill only short temperature gaps using earlier observations.
    # Keep demand, generation and load records strict; never invent outages.
    history = history.copy()
    history[TEMPERATURE] = history[TEMPERATURE].replace(0, np.nan).ffill(limit=2)

    recent = history.loc[expected_dates]

    required_recent = [
        DEMAND,
        GENERATION,
        TEMPERATURE,
        'Dhaka_load',
        'total_load_shedding'
    ]

    if recent[required_recent].isna().any().any():

        raise ValueError(
            "Recent historical observations "
            "contain missing values."
        )

    if (recent[[GENERATION, TEMPERATURE]] == 0).any().any():

        raise ValueError(
            "Invalid zero temperature or generation."
        )

    features = {}

    sources = {
        'demand': DEMAND,
        'generation': GENERATION,
        'temperature': TEMPERATURE,
        'load': 'total_load_shedding',
        'dhaka_load': 'Dhaka_load'
    }

    for name, col in sources.items():

        series = history[col]

        for lag in [1, 7, 14, 30]:

            lag_date = date - pd.Timedelta(
                days=lag
            )

            features[f'{name}_lag_{lag}d'] = (
                series.loc[lag_date]
            )

        for window in [7, 14, 30]:

            past = series.tail(window)

            features[f'{name}_mean_{window}d'] = (
                past.mean()
            )

            if name != 'dhaka_load':

                features[f'{name}_std_{window}d'] = (
                    past.std()
                )

    features['year'] = date.year
    features['month'] = date.month
    features['day_of_week'] = date.dayofweek

    features['month_sin'] = np.sin(
        2 * np.pi * date.month / 12
    )

    features['month_cos'] = np.cos(
        2 * np.pi * date.month / 12
    )

    days = 366 if date.is_leap_year else 365

    features['day_sin'] = np.sin(
        2 * np.pi * (date.dayofyear - 1) / days
    )

    features['day_cos'] = np.cos(
        2 * np.pi * (date.dayofyear - 1) / days
    )

    features['is_weekend'] = int(
        date.dayofweek in [4, 5]
    )

    constraints = []

    for i, col in enumerate(CONSTRAINTS):

        value = (
            history[col]
            .ffill(limit=7)
            .iloc[-1]
        )

        features[f'constraint_{i+1}_lag_1d'] = value

        constraints.append(value)

    features['total_constraint_mw'] = sum(
        constraints
    )

    temperature = features['temperature_lag_1d']

    features['cooling_degree_28'] = max(
        0, temperature - 28
    )

    features['cooling_degree_30'] = max(
        0, temperature - 30
    )

    features['Holiday_cat'] = str(holiday)

    return pd.DataFrame(
        [features],
        index=[date]
    )


def align_features(X, columns):

    missing = set(columns) - set(X.columns)

    if missing:
        raise ValueError(
            f"Missing model features: {missing}"
        )

    return X.loc[:, columns]


def risk_level(load, region='national'):

    moderate, high = (
        (10, 50)
        if region == 'dhaka'
        else (100, 500)
    )

    if load >= high:
        return 'High'

    elif load >= moderate:
        return 'Moderate'

    return 'Low'
