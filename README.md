# Bangladesh Electricity Forecasting

A Machine Learning project for forecasting national electricity demand, national load shedding, and Dhaka load shedding using historical electricity data.

## Project Objectives

- Predict national evening peak electricity demand.
- Forecast national load shedding.
- Predict load shedding in Dhaka.
- Evaluate machine learning model performance.
- Provide an interactive forecasting dashboard.

## Features

- Time-series feature engineering
- Lag features and rolling statistics
- Calendar and holiday features
- Historical forecast demonstration
- Next-day electricity forecasting
- Scenario testing
- Model evaluation results

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Streamlit
- Joblib

## Project Structure

- app.py: Streamlit application
- requirements.txt: Python dependencies
- src/: Feature engineering functions
- artifacts/: Trained models and evaluation results
- data/: Historical electricity dataset

## Installation

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

## Limitations

Next-day forecasting requires recent historical electricity data. Historical demonstration mode is available when updated data is unavailable.

Predictions are model estimates, not official electricity supply schedules.

## Author

Shoccho Rahman
