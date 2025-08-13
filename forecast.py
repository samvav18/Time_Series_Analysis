import streamlit as st
import pandas as pd
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.models import load_model
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# Load Data
df = pd.read_csv(r"E:\Time_Series_Analysis\Data_sets\wp_log_peyton_manning.csv")
df['ds'] = pd.to_datetime(df['ds'])
df.set_index('ds', inplace=True)

# Load Models
with open(r"E:\Time_Series_Analysis\ML_Model\arima_model.pkl", "rb") as f:
    arima_model = pickle.load(f)

lstm_model = load_model(r"E:\Time_Series_Analysis\ML_Model\lstm_model.h5")

# Normalize Data for LSTM
scaler = MinMaxScaler(feature_range=(0, 1))
df_scaled = scaler.fit_transform(df)
df_scaled = pd.DataFrame(df_scaled, index=df.index, columns=['y'])

# Function to create sequences for LSTM
def create_sequences(data, seq_length):
    sequences = []
    for i in range(len(data) - seq_length):
        sequences.append(data[i : i + seq_length])
    return np.array(sequences)

# Streamlit UI
st.set_page_config(page_title="Time Series Forecasting", layout="wide")

st.title("Time Series Forecasting: ARIMA vs LSTM")

# Sidebar - Model Selection
model_choice = st.sidebar.radio("Choose Model", ["ARIMA", "LSTM", "Compare Both"])
forecast_steps = st.sidebar.slider("Select Forecast Steps", 1, 60, 30)

# Forecast using ARIMA
if model_choice in ["ARIMA", "Compare Both"]:
    arima_forecast = arima_model.forecast(steps=forecast_steps)

# Forecast using LSTM
if model_choice in ["LSTM", "Compare Both"]:
    sequence_length = 30
    last_sequence = df_scaled[-sequence_length:].values.reshape((1, sequence_length, 1))

    lstm_forecast = []
    for _ in range(forecast_steps):
        pred = lstm_model.predict(last_sequence)[0, 0]
        lstm_forecast.append(pred)
        last_sequence = np.append(last_sequence[:, 1:, :], [[[pred]]], axis=1)

    lstm_forecast = scaler.inverse_transform(np.array(lstm_forecast).reshape(-1, 1))

# Evaluate Models
test_size = int(len(df) * 0.2)
test = df[-test_size:]

rmse_arima = None
rmse_lstm = None

if model_choice in ["ARIMA", "Compare Both"]:
    mse_arima = mean_squared_error(test['y'][:forecast_steps], arima_forecast[:test_size])
    rmse_arima = np.sqrt(mse_arima)

if model_choice in ["LSTM", "Compare Both"]:
    mse_lstm = mean_squared_error(test['y'][:forecast_steps], lstm_forecast[:test_size])
    rmse_lstm = np.sqrt(mse_lstm)

# Plot Results
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(df.index[-100:], df['y'][-100:], label="Actual Data", color="blue")

future_dates = pd.date_range(df.index[-1], periods=forecast_steps + 1, freq='D')[1:]

if model_choice in ["ARIMA", "Compare Both"]:
    ax.plot(future_dates, arima_forecast, label="ARIMA Forecast", color="green", linestyle="--")

if model_choice in ["LSTM", "Compare Both"]:
    ax.plot(future_dates, lstm_forecast, label="LSTM Forecast", color="red", linestyle="--")

ax.legend()
ax.grid(True)
ax.set_title(f"{model_choice} Model Forecast")
st.pyplot(fig)

# Show Model Performance
st.sidebar.subheader(" Model Performance")
if rmse_arima:
    st.sidebar.write(f"**ARIMA RMSE:** {rmse_arima:.4f}")
if rmse_lstm:
    st.sidebar.write(f"**LSTM RMSE:** {rmse_lstm:.4f}")

# Highlight Best Model
if model_choice == "Compare Both":
    if rmse_arima and rmse_lstm:
        best_model = "ARIMA" if rmse_arima < rmse_lstm else "LSTM"
        st.sidebar.success(f" **Best Model:** {best_model}")