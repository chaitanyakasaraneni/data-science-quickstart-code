"""
Chapter 15: Time Series Analysis
Section 15.3 - Forecasting Models: ARIMA, SARIMA, and Prophet

Demonstrates time series forecasting:
- ARIMA model for trend-based data
- SARIMA model for seasonal data
- Seasonal naive baseline (repeat the last training year)
- Model diagnostics and evaluation
- Forecast visualization
"""

import os
import warnings

import matplotlib
matplotlib.use("Agg")  # save figures to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning, EstimationWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.metrics import mean_absolute_error, mean_squared_error


DATA_PATH = "data/chapter-15/monthly_sales.csv"
TEST_MONTHS = 12  # train on the first 60 months, forecast the final 12


def load_sales_data():
    """Load 72 months of sales (thousand units), January 2019 to December 2024."""
    df = pd.read_csv(DATA_PATH, parse_dates=["date"], index_col="date")
    # Tell statsmodels that the dates are month starts
    return df["sales"].asfreq("MS")


def fit_quietly(model, **fit_options):
    """Fit a statsmodels model without its start-parameter warnings."""
    with warnings.catch_warnings():
        # Harmless: these only concern the optimizer's search, not the data
        warnings.simplefilter("ignore", EstimationWarning)
        warnings.simplefilter("ignore", ConvergenceWarning)
        return model.fit(**fit_options)


def decomposition_demo(ts):
    """Decompose time series into trend, seasonal, and residual components."""
    print("=" * 60)
    print("STEP 1: Time Series Decomposition")
    print("=" * 60)

    result = seasonal_decompose(ts, model="additive", period=12)

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    result.observed.plot(ax=axes[0], color="#2B579A", linewidth=1.5)
    axes[0].set_title("Observed", fontweight="bold")
    axes[0].set_ylabel("Sales")

    result.trend.plot(ax=axes[1], color="#2E8B57", linewidth=1.5)
    axes[1].set_title("Trend", fontweight="bold")
    axes[1].set_ylabel("Sales")

    result.seasonal.plot(ax=axes[2], color="#FF8C00", linewidth=1.5)
    axes[2].set_title("Seasonal", fontweight="bold")
    axes[2].set_ylabel("Sales")

    result.resid.plot(ax=axes[3], color="#C00000", linewidth=1.5)
    axes[3].set_title("Residual", fontweight="bold")
    axes[3].set_ylabel("Sales")

    plt.suptitle("Seasonal Decomposition of Monthly Sales", fontsize=14, fontweight="bold")
    plt.tight_layout()
    os.makedirs("sample-outputs/chapter-15", exist_ok=True)
    plt.savefig("sample-outputs/chapter-15/decomposition.png", dpi=150, bbox_inches="tight")
    print("\nFigure saved: sample-outputs/chapter-15/decomposition.png")
    print(f"\n  Observations: {len(ts)} months")
    print(f"  Date range: {ts.index[0].strftime('%Y-%m')} to {ts.index[-1].strftime('%Y-%m')}")
    print(f"  Mean sales: {ts.mean():.1f}")
    print(f"  Clear upward trend with 12-month seasonal cycle")


def arima_forecast(ts):
    """Fit an ARIMA model and generate forecasts."""
    print("\n\n" + "=" * 60)
    print("STEP 2: ARIMA Forecasting")
    print("=" * 60)

    # Train/test split: last 12 months as test
    train = ts[:-TEST_MONTHS]
    test = ts[-TEST_MONTHS:]

    print(f"\n  Train period: {train.index[0].strftime('%Y-%m')} to {train.index[-1].strftime('%Y-%m')} ({len(train)} months)")
    print(f"  Test period:  {test.index[0].strftime('%Y-%m')} to {test.index[-1].strftime('%Y-%m')} ({len(test)} months)")

    # Fit ARIMA(1,1,1): simple differencing model
    model = ARIMA(train, order=(1, 1, 1))
    fitted = fit_quietly(model)

    print(f"\n  ARIMA(1,1,1) Summary:")
    print(f"    AIC: {fitted.aic:.2f}")
    print(f"    BIC: {fitted.bic:.2f}")

    # Forecast
    forecast = fitted.forecast(steps=TEST_MONTHS)

    # Evaluate
    mae = mean_absolute_error(test, forecast)
    rmse = np.sqrt(mean_squared_error(test, forecast))
    mape = np.mean(np.abs((test - forecast) / test)) * 100

    print(f"\n  ARIMA Forecast Evaluation:")
    print(f"    MAE:  {mae:.2f}")
    print(f"    RMSE: {rmse:.2f}")
    print(f"    MAPE: {mape:.1f}%")

    return train, test, forecast, mae


def sarima_forecast(ts):
    """Fit a SARIMA model that captures seasonality."""
    print("\n\n" + "=" * 60)
    print("STEP 3: SARIMA Forecasting (with Seasonality)")
    print("=" * 60)

    train = ts[:-TEST_MONTHS]
    test = ts[-TEST_MONTHS:]

    # Fit SARIMA(1,1,1)(0,1,1,12)
    model = SARIMAX(train, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12))
    fitted = fit_quietly(model, disp=False)

    print(f"\n  SARIMA(1,1,1)(0,1,1,12) Summary:")
    print(f"    AIC: {fitted.aic:.2f}")
    print(f"    BIC: {fitted.bic:.2f}")

    # Forecast
    forecast = fitted.forecast(steps=TEST_MONTHS)

    # Evaluate
    mae = mean_absolute_error(test, forecast)
    rmse = np.sqrt(mean_squared_error(test, forecast))
    mape = np.mean(np.abs((test - forecast) / test)) * 100

    print(f"\n  SARIMA Forecast Evaluation:")
    print(f"    MAE:  {mae:.2f}")
    print(f"    RMSE: {rmse:.2f}")
    print(f"    MAPE: {mape:.1f}%")

    return forecast, mae, mape


def seasonal_naive_forecast(train, test):
    """Baseline: repeat the last training year."""
    print("\n\n" + "=" * 60)
    print("STEP 4: Seasonal Naive Baseline")
    print("=" * 60)

    forecast = pd.Series(train[-12:].values, index=test.index)
    mae = mean_absolute_error(test, forecast)
    print(f"\n  Seasonal naive MAE: {mae:.2f}")

    return forecast, mae


def visualize_forecasts(train, test, arima_forecast_vals, sarima_forecast_vals,
                        naive_forecast_vals):
    """Compare the ARIMA, SARIMA and seasonal naive forecasts visually."""
    print("\n\n" + "=" * 60)
    print("STEP 5: Forecast Comparison Visualization")
    print("=" * 60)

    fig, axes = plt.subplots(2, 1, figsize=(12, 9))

    # Panel 1: ARIMA
    axes[0].plot(train.index, train, "-", color="#2B579A", linewidth=1.5, label="Training Data")
    axes[0].plot(test.index, test, "o-", color="#2E8B57", linewidth=2, markersize=6, label="Actual (Test)")
    axes[0].plot(test.index, arima_forecast_vals, "s--", color="#C00000", linewidth=2, markersize=6, label="ARIMA Forecast")
    axes[0].set_title("ARIMA(1,1,1) Forecast", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Sales (thousand units)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].axvline(x=test.index[0], color="gray", linestyle=":", alpha=0.5)
    axes[0].text(test.index[0], axes[0].get_ylim()[1] * 0.95, " ← Forecast Start",
                fontsize=9, color="gray")

    # Panel 2: SARIMA
    axes[1].plot(train.index, train, "-", color="#2B579A", linewidth=1.5, label="Training Data")
    axes[1].plot(test.index, test, "o-", color="#2E8B57", linewidth=2, markersize=6, label="Actual (Test)")
    axes[1].plot(test.index, sarima_forecast_vals, "s--", color="#FF8C00", linewidth=2, markersize=6, label="SARIMA Forecast")
    axes[1].plot(test.index, naive_forecast_vals, ":", color="gray", linewidth=2, label="Seasonal Naive")
    axes[1].set_title("SARIMA(1,1,1)(0,1,1,12) Forecast vs Seasonal Naive", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Sales (thousand units)")
    axes[1].set_xlabel("Date")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].axvline(x=test.index[0], color="gray", linestyle=":", alpha=0.5)

    plt.suptitle("Time Series Forecasting: ARIMA vs SARIMA", fontsize=14, fontweight="bold")
    plt.tight_layout()
    os.makedirs("sample-outputs/chapter-15", exist_ok=True)
    plt.savefig("sample-outputs/chapter-15/forecast_comparison.png", dpi=150, bbox_inches="tight")
    print("\nFigure saved: sample-outputs/chapter-15/forecast_comparison.png")


if __name__ == "__main__":
    # Load data
    ts = load_sales_data()

    # Step 1: Decompose
    decomposition_demo(ts)

    # Step 2: ARIMA
    train, test, arima_fc, arima_mae = arima_forecast(ts)

    # Step 3: SARIMA
    sarima_fc, sarima_mae, sarima_mape = sarima_forecast(ts)

    # Step 4: Seasonal naive baseline
    naive_fc, naive_mae = seasonal_naive_forecast(train, test)

    # Step 5: Compare visually
    visualize_forecasts(train, test, arima_fc, sarima_fc, naive_fc)

    # Final comparison
    print("\n\n" + "=" * 60)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 60)
    print(f"\n  {'Model':<25} {'MAE':>8}")
    print("  " + "-" * 35)
    print(f"  {'Seasonal naive':<25} {naive_mae:>8.2f}")
    print(f"  {'ARIMA(1,1,1)':<25} {arima_mae:>8.2f}")
    print(f"  {'SARIMA(1,1,1)(0,1,1,12)':<25} {sarima_mae:>8.2f}")

    # Check the results against the numbers reported in the chapter
    checks = [
        ("SARIMA MAE (thousand units)", sarima_mae, 2.8),
        ("SARIMA MAPE (percent)", sarima_mape, 1.6),
        ("Seasonal naive MAE", naive_mae, 13.9),
    ]
    print("\n  Check against the book:")
    for name, value, book_value in checks:
        status = "matches" if round(value, 1) == book_value else "DOES NOT MATCH"
        print(f"    {name:<28} {value:>5.1f}  (book: {book_value}) {status}")
