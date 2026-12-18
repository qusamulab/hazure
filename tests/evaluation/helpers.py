"""Hourly sample data for evaluation metrics."""

from __future__ import annotations

import pandas as pd

HOUR = 3_600_000_000_000


def labels(flags: list[float], start: str = "2024-01-01") -> pd.Series:
    """An hourly pandas label series."""
    index = pd.date_range(start, periods=len(flags), freq="h", name="time")
    return pd.Series(flags, index=index, name="x")


def hourly(values: list[float], start: str = "2024-01-01") -> pd.Series:
    """An hourly pandas series of continuous scores, on the ``labels`` axis."""
    return labels(values, start)


def two_column(
    left: list[float], right: list[float], names: tuple[str, str] = ("a", "b")
) -> pd.DataFrame:
    """A two-column hourly label frame."""
    index = pd.date_range("2024-01-01", periods=len(left), freq="h", name="time")
    return pd.DataFrame({names[0]: left, names[1]: right}, index=index)
