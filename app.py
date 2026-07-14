"""
Task 8: Energy Consumption Forecasting — Interactive Dashboard
Intern: Huzaifa Himad | Intern ID: DHC 2724
DevelopersHub Corporation — Data Science & Analytics Internship

Run with: streamlit run app.py
"""

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(page_title="Energy Forecasting Dashboard", layout="wide")


@st.cache_data
def load_hourly():
    raw = pd.read_csv("household_power_consumption.csv", na_values="?", low_memory=False)
    raw["datetime"] = pd.to_datetime(raw["Date"] + " " + raw["Time"], format="%d/%m/%Y %H:%M:%S")
    raw = raw.set_index("datetime").sort_index()
    raw["Global_active_power"] = raw["Global_active_power"].interpolate(method="time")
    hourly = raw["Global_active_power"].resample("h").mean().to_frame().dropna()
    hourly["hour"] = hourly.index.hour
    hourly["dayofweek"] = hourly.index.dayofweek
    hourly["is_weekend"] = (hourly["dayofweek"] >= 5).astype(int)
    hourly["month"] = hourly.index.month
    hourly["lag_1"] = hourly["Global_active_power"].shift(1)
    hourly["lag_24"] = hourly["Global_active_power"].shift(24)
    hourly["rolling_mean_24"] = hourly["Global_active_power"].rolling(24).mean()
    return hourly.dropna()


hourly = load_hourly()

st.title("⚡ Household Energy Consumption Dashboard")
st.caption("Huzaifa Himad | Intern ID: DHC 2724 | DevelopersHub Corporation")

tab1, tab2, tab3 = st.tabs(["📈 Historical Explorer", "🤖 Model Comparison", "🔮 Live Forecast"])

# ----------------------------- Tab 1 -----------------------------
with tab1:
    min_date, max_date = hourly.index.min().date(), hourly.index.max().date()
    date_range = st.slider("Date Range", min_value=min_date, max_value=max_date,
                            value=(min_date, min_date + pd.Timedelta(days=30)))
    mask = (hourly.index.date >= date_range[0]) & (hourly.index.date <= date_range[1])
    subset = hourly.loc[mask]

    col1, col2, col3 = st.columns(3)
    col1.metric("Avg. Power (kW)", f"{subset['Global_active_power'].mean():.2f}")
    col2.metric("Peak Power (kW)", f"{subset['Global_active_power'].max():.2f}")
    col3.metric("Hours Shown", f"{len(subset):,}")

    fig = px.line(subset, x=subset.index, y="Global_active_power", title="Hourly Global Active Power")
    st.plotly_chart(fig, use_container_width=True)

    hourly_pattern = hourly.groupby("hour")["Global_active_power"].mean().reset_index()
    fig2 = px.bar(hourly_pattern, x="hour", y="Global_active_power", title="Average Consumption by Hour of Day")
    st.plotly_chart(fig2, use_container_width=True)

# ----------------------------- Tab 2 -----------------------------
with tab2:
    st.write("Results from the full model comparison in the analysis notebook "
             "(7-day held-out test window, trained on the complete hourly series):")
    results = pd.DataFrame({
        "Model": ["XGBoost", "Prophet", "ARIMA"],
        "MAE": [0.3626, 0.5117, 0.6952],
        "RMSE": [0.5502, 0.7564, 0.8561],
    })
    st.dataframe(results, use_container_width=True)
    fig3 = px.bar(results.melt(id_vars="Model", var_name="Metric", value_name="Error (kW)"),
                  x="Model", y="Error (kW)", color="Metric", barmode="group",
                  title="Forecast Error by Model")
    st.plotly_chart(fig3, use_container_width=True)
    st.info("XGBoost wins because household energy usage is driven strongly by "
            "explicit time features (hour-of-day, weekday/weekend) that a "
            "feature-based model can exploit directly.")

# ----------------------------- Tab 3 -----------------------------
with tab3:
    st.write("Live XGBoost forecast — choose how many recent hours to hold out and forecast.")
    horizon = st.slider("Forecast horizon (hours)", 24, 24 * 14, 24 * 7, step=24)

    train = hourly.iloc[:-horizon]
    test = hourly.iloc[-horizon:]
    feature_cols = ["hour", "dayofweek", "is_weekend", "month", "lag_1", "lag_24", "rolling_mean_24"]

    model = XGBRegressor(n_estimators=200, max_depth=5, learning_rate=0.08, random_state=42)
    model.fit(train[feature_cols], train["Global_active_power"])
    pred = model.predict(test[feature_cols])

    mae = mean_absolute_error(test["Global_active_power"], pred)
    rmse = np.sqrt(mean_squared_error(test["Global_active_power"], pred))

    c1, c2 = st.columns(2)
    c1.metric("MAE (kW)", f"{mae:.3f}")
    c2.metric("RMSE (kW)", f"{rmse:.3f}")

    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(x=test.index, y=test["Global_active_power"], name="Actual", line=dict(color="black")))
    fig4.add_trace(go.Scatter(x=test.index, y=pred, name="XGBoost Forecast", line=dict(color="orange")))
    fig4.update_layout(title=f"Actual vs. Forecast — Last {horizon} Hours", yaxis_title="kW")
    st.plotly_chart(fig4, use_container_width=True)
