import pandas as pd

import numpy as np

import matplotlib.pyplot as plt

import os


from statsmodels.tsa.seasonal import seasonal_decompose

from statsmodels.tsa.arima.model import ARIMA

from sklearn.metrics import mean_squared_error


# -----------------------------

# Create outputs folder

# -----------------------------

os.makedirs("outputs", exist_ok=True)


# -----------------------------

# Load dataset

# -----------------------------

df = pd.read_csv("airline_passengers_100.csv", 

                 parse_dates=['Month'], 

                 index_col='Month')


# -----------------------------

# Decomposition

# -----------------------------

decomposition = seasonal_decompose(df['Passengers'], model='multiplicative')


fig = decomposition.plot()

fig.set_size_inches(10, 6)

plt.savefig("outputs/decomposition.png")

plt.close()


# -----------------------------

# Moving Averages

# -----------------------------

df['MA_6'] = df['Passengers'].rolling(6).mean()

df['MA_12'] = df['Passengers'].rolling(12).mean()


plt.figure(figsize=(10,5))

plt.plot(df['Passengers'], label='Actual')

plt.plot(df['MA_6'], label='MA 6')

plt.plot(df['MA_12'], label='MA 12')

plt.legend()

plt.title("Moving Average")

plt.savefig("outputs/moving_average.png")

plt.close()


# -----------------------------

# ARIMA Forecasting (FIXED)

# -----------------------------

train = df['Passengers'].iloc[:-12]

test = df['Passengers'].iloc[-12:]


model = ARIMA(train, order=(2,1,1), seasonal_order=(1,1,1,12))

result = model.fit()


forecast = result.forecast(steps=12)


# Evaluate model

rmse = np.sqrt(mean_squared_error(test, forecast))

print("RMSE:", rmse)


# Plot forecast

plt.figure(figsize=(10,5))

plt.plot(train.index, train, label='Train')

plt.plot(test.index, test, label='Actual')

plt.plot(test.index, forecast, label='Forecast')

plt.legend()

plt.title("ARIMA Forecast")

plt.savefig("outputs/forecast.png")

plt.close()


print("✅ All plots saved in 'outputs' folder!")