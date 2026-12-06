"""Baseline and multi-window numerical error metrics (MAE and RMSE)."""
import math
from .data import Observation


def naive_forecast(history: list[Observation]) -> float:
    """Persistence baseline: forecast the last observed value."""
    if not history:
        raise ValueError("History cannot be empty")
    return history[-1].value


def absolute_error(actual: float, forecast: float) -> float:
    if not all(math.isfinite(x) for x in (actual, forecast)):
        raise ValueError("Actual and forecast must be finite")
    return abs(actual - forecast)


def _validate_series(actuals: list[float], forecasts: list[float]) -> None:
    if not actuals or not forecasts:
        raise ValueError("Actuals and forecasts must be non-empty")
    if len(actuals) != len(forecasts):
        raise ValueError("Actuals and forecasts must have equal length")
    if not all(math.isfinite(x) for x in (*actuals, *forecasts)):
        raise ValueError("All actual and forecast values must be finite")


def mean_absolute_error(actuals: list[float], forecasts: list[float]) -> float:
    """Compute Mean Absolute Error (MAE) in original series units across comparable windows."""
    _validate_series(actuals, forecasts)
    return sum(abs(a - f) for a, f in zip(actuals, forecasts)) / len(actuals)


def root_mean_squared_error(actuals: list[float], forecasts: list[float]) -> float:
    """Compute Root Mean Squared Error (RMSE), which penalizes large forecast errors more heavily."""
    _validate_series(actuals, forecasts)
    mse = sum((a - f) ** 2 for a, f in zip(actuals, forecasts)) / len(actuals)
    return math.sqrt(mse)
