# Task 8: Energy Consumption Time Series Forecasting

**Intern:** Huzaifa Himad
**Intern ID:** DHC 2724
**Organization:** DevelopersHub Corporation — Data Science & Analytics Internship (Advanced Task Set)

## Task Objective
Forecast short-term household energy usage using historical time-based patterns,
comparing ARIMA, Prophet, and XGBoost.

## Dataset
UCI Individual Household Electric Power Consumption Dataset — ~2.07 million
minute-level readings (Dec 2006 – Nov 2010, single household, Sceaux, France).
~1.25% missing values, filled via time-based interpolation. Provided here as
`household_power_consumption.csv` (converted from the UCI source's original
semicolon-delimited `.txt` format to a standard comma-delimited CSV).

## Approach
1. Parsed `Date` + `Time` into a proper datetime index.
2. Interpolated missing readings, then **resampled from minute-level to hourly
   mean** — necessary to make ARIMA/Prophet/XGBoost training tractable on 2M+
   rows and to surface the dominant hour-of-day consumption pattern.
3. Engineered time-based features: `hour`, `dayofweek`, `is_weekend`, `month`,
   `lag_1`, `lag_24`, `rolling_mean_24`.
4. Held out the **last 7 days (168 hours)** as the test set.
5. Trained and compared three forecasting approaches:
   - **ARIMA(2,1,2)** — classical statistical baseline
   - **Prophet** (daily + weekly seasonality)
   - **XGBoost** — feature-based regression using engineered lag/time features
6. Evaluated with MAE and RMSE; plotted actual vs. forecasted usage.

## Results (7-day held-out test window)

| Model | MAE (kW) | RMSE (kW) |
|---|---|---|
| **XGBoost** | **0.363** | **0.550** |
| Prophet | 0.512 | 0.756 |
| ARIMA | 0.695 | 0.856 |

XGBoost outperformed both ARIMA and Prophet, consistent with the fact that
household energy usage is driven strongly by explicit, learnable time features
(hour of day, weekday/weekend) — signal that a feature-based model can exploit
directly, while ARIMA only sees the raw autocorrelation structure.

## Skills Demonstrated
- Time series forecasting (ARIMA, Prophet, XGBoost)
- Feature engineering for temporal data (lags, rolling stats, calendar features)
- Model comparison and evaluation (MAE, RMSE)
- Large-dataset handling (resampling 2M+ rows for tractable modeling)
- Temporal data visualization

## Files
- `Task8_Energy_Forecasting.ipynb` — full executed notebook
- `app.py` — interactive Streamlit dashboard (historical explorer + live forecasting)
- `eda_timeseries.png`, `model_comparison.png`, `actual_vs_forecast.png`

> Note: the full dataset `household_power_consumption.csv` is large (>100MB)
> and was removed from the repository to allow pushes to GitHub (files larger
> than 100MB are rejected). The repo instead includes a helper script
>`download_dataset.py` which downloads and prepares the dataset locally
from the UCI Machine Learning Repository. Run `python download_dataset.py`
from the project root to fetch and prepare `household_power_consumption.csv`.

## How to Run

**Notebook:**
```bash
pip install pandas numpy statsmodels prophet xgboost scikit-learn matplotlib seaborn
jupyter nbconvert --to notebook --execute Task8_Energy_Forecasting.ipynb --ExecutePreprocessor.timeout=1800
```
Note: full execution processes ~2M rows and trains 3 models — allow several
minutes to run.

**Interactive dashboard:**
```bash
pip install streamlit pandas xgboost scikit-learn plotly
streamlit run app.py
```
Three tabs: a historical usage explorer with a date-range slider, a static
model comparison view (the notebook's ARIMA/Prophet/XGBoost results), and a
live tab where you can pick a forecast horizon and get a real, freshly
trained XGBoost forecast against the most recent held-out hours.

## Download datasets

Large dataset files are hosted externally to keep this repository small.
Use the links below to download the datasets referenced in this project:

- Household power consumption (CSV, full dataset):
   https://drive.google.com/file/d/1pZthsX_v_rzBulSrTVsYBqph9Iz8RxbZ/view?usp=sharing
- Alternative/processed dataset (CSV):
   https://drive.google.com/file/d/1TPfRG7leUnPJXmKgw3bsL4iK3cyvzPJ5/view?usp=sharing

After downloading, place the `household_power_consumption.csv` file in the
project root (next to `app.py`). Then you can run the notebook or the
Streamlit app locally. If you prefer, run `python download_dataset.py` to
fetch and prepare the dataset automatically.
