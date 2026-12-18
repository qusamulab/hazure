"""Small synthetic series and assertions shared by transformer tests."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from hazure import TimeSeries

if TYPE_CHECKING:
    from hazure import Transformer

#: A repeating profile that sums to zero, so it survives centring untouched.
PROFILE = np.array([0.0, 1.0, 0.0, -1.0])


def daily(values: Any, start: str = "2024-01-01") -> TimeSeries:
    """Build a univariate daily series from a sequence of numbers."""
    matrix = np.asarray(values, dtype=float)
    time = np.datetime64(start) + np.arange(matrix.shape[0]) * np.timedelta64(1, "D")
    return TimeSeries.from_arrays(time, matrix)


def daily_frame(columns: dict[str, Any], start: str = "2024-01-01") -> TimeSeries:
    """Build a multi-column daily series from named sequences."""
    matrix = np.column_stack([np.asarray(v, dtype=float) for v in columns.values()])
    time = np.datetime64(start) + np.arange(matrix.shape[0]) * np.timedelta64(1, "D")
    return TimeSeries.from_arrays(time, matrix, list(columns))


def flat(ts: TimeSeries) -> np.ndarray:
    """Return a single-column result as a 1-D array."""
    return np.asarray(ts.values[:, 0])


def applied(transformer: Transformer, ts: TimeSeries) -> TimeSeries:
    """Fit on a series and transform it, staying inside the TimeSeries world."""
    return transformer.fit(ts).run(ts)


def rank_one_frame() -> TimeSeries:
    """A frame whose points lie exactly on a line in two dimensions."""
    base = np.arange(5.0)
    return daily_frame({"a": base, "b": 2.0 * base + 1.0})
