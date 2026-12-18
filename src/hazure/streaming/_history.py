"""Retention rules and checks for reproducing batch results from a buffer."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING, Any

import numpy as np

from hazure._core import TimeSeries, parse_duration

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from hazure._core import Component, Window


def validate_history(history: Any) -> Window:
    """Validate a buffer length and normalise it to something storable.

    Parameters
    ----------
    history
        The value passed to :class:`Stream`.

    Returns
    -------
    int or str or datetime.timedelta
        A numpy count becomes an int. A numpy duration becomes a duration
        string so that a JSON round trip keeps the unit.

    Raises
    ------
    TypeError
        It is neither an integer nor a duration.
    ValueError
        It is an integer below 2, or a duration that is not positive.
    """
    if isinstance(history, bool):
        msg = "Stream history must be a count of samples or a duration, not a bool."
        raise TypeError(msg)
    # numpy timedelta64 is also an np.integer. Check durations first.
    if isinstance(history, str | timedelta | np.timedelta64):
        span = parse_duration(history)
        if span <= 0:
            raise ValueError(f"Duration {history!r} must be positive.")
        return f"{span}ns" if isinstance(history, np.timedelta64) else history
    if isinstance(history, int | np.integer):
        if history < 2:
            msg = (
                f"Stream history={history} keeps too little to compute anything "
                f"from; a buffer needs at least 2 observations, and in practice "
                f"at least as many as the component looks back over."
            )
            raise ValueError(msg)
        return int(history)
    msg = (
        f"Stream history={history!r} is neither a count of samples nor a "
        f"duration. Pass an int, or a string such as '7d' or '90min'."
    )
    raise TypeError(msg)


def retained(history: Window, time: NDArray[np.int64]) -> slice:
    """Return the slice of ``time`` that ``history`` covers."""
    if isinstance(history, int):
        start = max(time.shape[0] - history, 0)
    else:
        span = parse_duration(history)
        if time.shape[0] == 0:
            return slice(0, 0)
        # Inclusive of the oldest observation still within the span, so a
        # duration equal to k steps retains k + 1 samples.
        start = int(np.searchsorted(time, int(time[-1]) - span, side="left"))
    return slice(start, time.shape[0])


def verify_history(
    component: Component, history: Window, full: TimeSeries
) -> tuple[str, ...]:
    """Verify that streaming would reproduce the batch answer, and say why not.

    Parameters
    ----------
    component
        The fitted component to check.
    history
        Stream buffer length.
    full
        Everything :meth:`prime` was given, already narrowed to the
        component's columns.

    Raises
    ------
    ValueError
        The buffer is too short for what the component looks back over, or the
        component reads *forward* and cannot be streamed at all.

    Notes
    -----
    Two separate failures, and probing only the newest observation would find
    one of them. Comparing the last row catches a buffer that does not reach far
    enough back. It cannot catch a component that reads forward — a centred
    window, or the right-hand window of a
    :class:`~hazure.transformers.DoubleRollingAggregate` — because at the newest
    observation there is no future in *either* series, so both answers are
    equally blind and equally NaN, and they agree.

    So interior rows are probed too. For those the batch pass can see what came
    after and a stream could not, which is exactly the discrepancy a
    forward-looking component produces. The last row is checked first, because
    a buffer that is too short fails every probe and the shortest explanation is
    the right one.
    """
    result = component.run(full)
    batch = result.values
    probes = _probe_positions(full.n_rows)
    for position in probes:
        streamed = component.run(_up_to(full, position, history)).values[-1]
        if np.allclose(batch[position], streamed, equal_nan=True):
            continue
        raise ValueError(
            _explain(component, history, full, batch[position], streamed)
            if position == full.n_rows - 1
            else _explain_forward(component, position, batch[position], streamed)
        )
    return result.columns


def _up_to(full: TimeSeries, position: int, history: Window) -> TimeSeries:
    """Return the buffer as it would stand with ``position`` the newest row."""
    time, values = full.time[: position + 1], full.values[: position + 1]
    keep = retained(history, time)
    return TimeSeries.from_arrays(time[keep], values[keep], full.columns)


def _explain(
    component: Component,
    history: Window,
    full: TimeSeries,
    expected: NDArray[np.float64],
    got: NDArray[np.float64],
) -> str:
    """Describe a buffer that does not reach far enough back."""
    count = full.time[retained(history, full.time)].size
    return (
        f"Stream(history={history!r}) is too short for "
        f"{component!r}: it retains {count} of "
        f"the {full.n_rows} observations primed, and over that buffer the last "
        f"observation comes out as {_render(got)} rather than the "
        f"{_render(expected)} the full history gives it. The component looks "
        f"further back than the buffer reaches, so every live answer would be "
        f"computed from a window that was never full. Raise history until this "
        f"passes."
    )


def _explain_forward(
    component: Component,
    position: int,
    expected: NDArray[np.float64],
    got: NDArray[np.float64],
) -> str:
    """Describe a component that reads forward and so cannot be streamed."""
    return (
        f"{component!r} cannot be streamed: it reads "
        f"observations that come *after* the one it is judging. Row {position} "
        f"of the primed history comes out as {_render(expected)} when the whole "
        f"series is available and {_render(got)} using only observations "
        f"through that row. Raising history will not help; a centred window, or "
        f"the right-hand window of a double rolling aggregate, needs the future. "
        f"Use a component that looks only backwards, or accept the delay by "
        f"holding each observation back until its window has filled."
    )


#: How many interior rows :meth:`Stream.prime` probes on top of the newest one.
#: Each probe costs one run over the buffer, so this is cheap; what it buys is
#: coverage of how far *forward* a component reaches, which the newest row cannot
#: reveal.
_PROBES = 4


def _probe_positions(n_rows: int) -> list[int]:
    """Choose the rows :meth:`Stream.prime` compares batch against streamed.

    Parameters
    ----------
    n_rows
        How many observations were primed.

    Returns
    -------
    list of int
        Positions to probe, newest first. Empty when the primed history is too
        short for any probe to mean anything.

    Notes
    -----
    The newest row comes first, so a buffer that is simply too short is diagnosed
    as that rather than as a component reading forward — it fails every probe, and
    the newest one carries the more useful explanation.

    When the buffer holds the entire history, every prefix contains all past
    observations for its final row. Such prefixes can still reveal a dependency
    on future observations.
    """
    if n_rows < 2:
        return []
    positions = [n_rows - 1]
    for step in range(1, _PROBES + 1):
        # Keep at least three timestamps so regular frequency can be inferred.
        position = int(n_rows * (1.0 - 0.1 * step)) - 1
        if 2 <= position < n_rows - 1 and position not in positions:
            positions.append(position)
    return positions


def _render(row: NDArray[np.float64]) -> str:
    """Render one output row for an error message."""
    if row.shape[0] == 1:
        return f"{float(row[0]):.6g}"
    return "[" + ", ".join(f"{float(value):.6g}" for value in row) + "]"
