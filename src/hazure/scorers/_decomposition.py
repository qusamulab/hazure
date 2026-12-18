"""Shared validation and lazy statsmodels adapter for STL and MSTL."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from hazure._core.missing import fill_gaps

if TYPE_CHECKING:
    from hazure._core import TimeSeries


def regular_frequency(ts: TimeSeries, name: str) -> int:
    """Require a fixed sampling interval before interpreting a period as rows."""
    if ts.freq is None:
        msg = (
            f"{name} needs a regular time axis, because a period counted in "
            "observations only lines up with a cycle when observations are evenly "
            "spaced; this series has an irregular or unknown sampling interval. "
            "Resample it first."
        )
        raise ValueError(msg)
    return ts.freq


def residual_score(
    ts: TimeSeries, model: Literal["STL", "MSTL"], options: dict[str, Any]
) -> TimeSeries:
    """Decompose a series and return the magnitude of the remainder.

    Parameters
    ----------
    ts
        Univariate input.
    model
        ``"STL"`` or ``"MSTL"``, the ``statsmodels`` class to use.
    options
        Keyword arguments for that class.

    Returns
    -------
    TimeSeries
        Absolute residuals, NaN where the input was missing.

    Raises
    ------
    ImportError
        ``statsmodels`` is not installed.
    """
    column = ts.values[:, 0]
    missing = np.isnan(column)
    if bool(missing.all()) or ts.n_rows == 0:
        # Nothing to decompose, and no residual to report.
        return ts.wrap(np.full(ts.n_rows, np.nan))

    decompose = _statsmodels_class(model)
    dense = fill_gaps(column, missing)
    residual = np.abs(np.asarray(decompose(dense, **options).fit().resid, dtype=float))
    residual[missing] = np.nan
    return ts.wrap(residual)


def _statsmodels_class(model: Literal["STL", "MSTL"]) -> Any:
    """Import a ``statsmodels`` decomposition class lazily.

    Parameters
    ----------
    model
        ``"STL"`` or ``"MSTL"``.

    Returns
    -------
    Any
        The class.

    Raises
    ------
    ImportError
        ``statsmodels`` is not installed.
    """
    try:
        from statsmodels.tsa.seasonal import MSTL, STL
    except ImportError as exc:  # pragma: no cover - exercised by the extras job
        msg = (
            f"{model} decomposition needs statsmodels. Install it with "
            f"`pip install hazure[stats]`."
        )
        raise ImportError(msg) from exc
    return STL if model == "STL" else MSTL
