# Food Delivery Time Predictor

Linear Regression model and interactive Streamlit app for predicting food delivery duration (`Delivery_Time_min`) from distance, preparation time, courier experience, weather, and traffic level (`fd.csv`).

## Model summary

- **Features used:** `Distance_km`, `Preparation_Time_min`, `Courier_Experience_yrs`, `Weather`, `Traffic_Level`
- **Preprocessing:** `SimpleImputer` (median for numeric, most frequent for categorical) + `OneHotEncoder(drop="first")` inside a `scikit-learn` `Pipeline`
- **Performance:**
  - **Outlier-cleaned mode** (`|residual - median| <= 3.5 × MAD`, 970/1,000 rows): Test R² = `0.8912`, 5-fold CV R² = `0.8881`, MAE = `4.81` min
  - **Full dataset mode** (train-only MAD trimming, evaluated on all 200 holdout rows): Test R² = `0.7967`, MAE = `6.46` min

## Setup

```bash
pip install -r requirements.txt
```

## Run the app

```bash
streamlit run app.py
```

## Project files

- `app.py` — Streamlit UI (`Predict delivery time` and `Model insights & data` tabs)
- `model_utils.py` — Model pipeline, evaluation, and factor-breakdown helpers
- `main.ipynb` — Exploratory analysis and modeling notebook
- `fd.csv` — Food delivery dataset (1,000 orders)
- `tests/test_app.py` — Unit and `AppTest` UI tests
