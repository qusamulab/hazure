"""Drive a fitted component over a bounded buffer of recent observations."""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from hazure._core import Component, Persistent, TimeSeries
from hazure.streaming._history import retained, validate_history, verify_history
from hazure.streaming._input import observation, resolve_columns

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from datetime import timedelta

    from numpy.typing import NDArray


class Stream(Persistent):
    """A fitted component, fed one observation at a time.

    Parameters
    ----------
    component
        Any fitted :class:`~hazure.Component` — a detector, a scorer, a
        transformer, a :class:`~hazure.Pipeline` or a :class:`~hazure.Graph`. It
        is used, never refitted; fitting it is a separate decision made on data
        you chose.
    history
        How much of the past to keep. An ``int`` retains that many of the most
        recent observations. A duration — ``"7d"``, ``"90min"``, a
        :class:`~datetime.timedelta` — retains every observation within that
        distance of the newest one, which is what an irregular series wants,
        since a count of samples there is not a length of time.

    Attributes
    ----------
    n_seen : int
        Observations pushed in so far, counting those that arrived through
        :meth:`prime`.
    columns : tuple of str or None
        Column names being tracked, or None before the first observation.

    Raises
    ------
    TypeError
        ``component`` is not a :class:`~hazure.Component`, or ``history`` is
        neither an integer nor a duration.
    ValueError
        ``history`` is an integer below 2, or a duration that is not positive.

    See Also
    --------
    prime : Fill the buffer from history before the first live observation.
    hazure.thresholds.PotThreshold.update : A fence that moves as scores arrive, for the
        cases where holding it fixed is not what you want.

    Notes
    -----
    Each observation costs one run of the component over the whole buffer, so a
    buffer of *h* rows makes the per-observation cost *O(h)* rather than the
    *O(1)* an incremental reformulation of each algorithm could reach. That is a
    deliberate trade. The series this is for arrive at human timescales — a sample
    a minute, a sample every ten seconds — and at those rates the cost is
    irrelevant next to the interval between samples, while the guarantee it buys
    is not: there is exactly one implementation of every algorithm, so the online
    and batch answers cannot drift apart.

    A stream carries its buffer, so :meth:`~hazure.Component.to_dict` stores a
    running monitor whole — the fitted component and the recent past it was
    judging against — and :meth:`~hazure.Component.from_dict` resumes it where it
    left off. ``history`` has to be an ``int`` or a string for that, since a
    :class:`~datetime.timedelta` has no JSON representation.

    Sizing ``history`` is the one thing that needs care, and it is not simply the
    window a detector was configured with. A detector built on
    :class:`~hazure.transformers.DoubleRollingAggregate` looks back over two
    windows; :func:`~hazure.detectors.seasonal` needs at least a period, and
    reads better with several; a :class:`~hazure.Pipeline` needs the sum of what
    its steps consume, because each step's output starts later than its input
    did. Rather than reason about it, hand :meth:`prime` more history than you
    think you need and let it tell you.

    Examples
    --------
    Fit on a fortnight, then stream the next day past it. The detector is fitted
    once and never sees the live data as training material:

    >>> import numpy as np
    >>> import pandas as pd
    >>> from hazure import detectors
    >>> index = pd.date_range("2024-03-01", periods=24 * 14, freq="h", name="time")
    >>> rng = np.random.default_rng(0)
    >>> history = pd.Series(100 + rng.normal(0, 2, len(index)), index=index, name="rps")
    >>> detector = detectors.spike(window=24).fit(history)
    >>> stream = Stream(detector, history=48).prime(history)

    A sample in line with the fortnight is unremarkable, and one four times the
    normal level is not:

    >>> stream.update("2024-03-15T00:00", 101.0)
    0.0
    >>> stream.update("2024-03-15T01:00", 400.0)
    1.0

    Streaming a batch answers the same question repeatedly, which is how a
    streaming setup gets backtested before it is deployed:

    >>> later = pd.Series(
    ...     100 + rng.normal(0, 2, 12),
    ...     index=pd.date_range("2024-03-15T02:00", periods=12, freq="h", name="time"),
    ...     name="rps",
    ... )
    >>> labels = stream.update_many(later)
    >>> float(labels.sum())
    0.0
    >>> stream.n_seen
    350
    """

    _time: NDArray[np.int64]
    _values: NDArray[np.float64]
    _columns: tuple[str, ...] | None = None
    _output_columns: tuple[str, ...] | None = None
    _seen: int = 0

    #: The buffer is state, not cache: a stored stream resumes where it left off.
    _persisted: ClassVar[tuple[str, ...]] = (
        "_time",
        "_values",
        "_columns",
        "_output_columns",
        "_seen",
    )

    def __init__(self, component: Component, history: int | str | timedelta) -> None:
        _check_component(component)
        self.component = component
        self.history = validate_history(history)
        self._time = np.empty(0, dtype=np.int64)
        self._values = np.empty((0, 0), dtype=np.float64)

    # -- state --------------------------------------------------------------

    @property
    def n_seen(self) -> int:
        """Observations pushed in so far, including those from :meth:`prime`."""
        return self._seen

    @property
    def columns(self) -> tuple[str, ...] | None:
        """Column names being tracked, or None before the first observation."""
        return self._columns

    @property
    def buffer(self) -> TimeSeries:
        """The retained past, as the component sees it.

        Returns
        -------
        TimeSeries
            The buffered observations. This is the internal representation rather
            than a reconstruction of whatever backend the data arrived in, since
            the buffer is assembled from many separate observations and has no
            single origin to return to.
        """
        columns = self._columns or ("value",)
        values = self._values if self._time.size else np.empty((0, len(columns)))
        return TimeSeries.from_arrays(self._time, values, columns)

    # -- filling ------------------------------------------------------------

    def prime(self, data: Any, *, check: bool = True) -> Stream:
        """Fill the buffer from history, and check that it is long enough.

        Without this the first observations are judged against an almost empty
        buffer, and a component that needs a window to look back over has no
        choice but to answer ``NaN`` until one has accumulated — for a detector
        with a daily period, that is a day of blindness immediately after
        deployment.

        Parameters
        ----------
        data
            Historical observations, anything :meth:`hazure.TimeSeries.from_any`
            accepts. Only the part ``history`` covers is retained; passing more
            than that is not wasteful, it is what makes the check below possible.
        check
            Verify that the retained buffer is long enough for the component, by
            comparing the answer it gives for the final observation against the
            answer the full ``data`` gives for that same observation. Turn it off
            only when the cost of one extra pass over ``data`` matters.

        Returns
        -------
        Stream
            This stream, for chaining.

        Raises
        ------
        RuntimeError
            The component has not been fitted.
        ValueError
            The buffer is too short for what the component looks back over, or the
            component reads forward and so cannot be streamed at any buffer
            length. Also raised if ``data`` carries columns the component was not
            fitted on.

        Notes
        -----
        The check compares the newest observation and a handful of interior ones,
        because the two ways streaming can fail show up in different places. A
        buffer that does not reach far enough back is visible at the newest
        observation. A component that reads *forward* is not — at the newest
        observation there is no future in either the batch pass or the buffer, so
        both are equally blind and agree. Interior rows are where the batch pass
        can see what came after and a stream could not.

        It is exact rather than statistical, and still not a proof: a buffer one
        sample short of a rolling window can agree on a quiet stretch of history
        by luck. Prime on a stretch that contains something interesting where you
        can.

        Examples
        --------
        A buffer far too short for a 24-sample window says so, rather than
        quietly reporting a window's worth of ``NaN``:

        >>> import numpy as np
        >>> import pandas as pd
        >>> from hazure import detectors
        >>> index = pd.date_range("2024-01-01", periods=200, freq="h", name="time")
        >>> rng = np.random.default_rng(0)
        >>> values = pd.Series(rng.normal(size=200), index=index, name="x")
        >>> detector = detectors.spike(window=24).fit(values)
        >>> Stream(detector, history=5).prime(values)
        Traceback (most recent call last):
            ...
        ValueError: Stream(history=5) is too short for Detector(...): ...
        """
        ts = TimeSeries.from_any(data)
        ordered = ts.select(resolve_columns(self.component, ts.columns))

        keep = retained(self.history, ordered.time)
        names = verify_history(self.component, self.history, ordered) if check else None
        # Own just the retained rows. A contiguous slice can still keep all
        # of the training data alive through its numpy base array.
        self._time = ordered.time[keep].copy()
        self._values = ordered.values[keep].copy()
        self._columns, self._output_columns = ordered.columns, names
        self._seen = ordered.n_rows
        return self

    # -- streaming ----------------------------------------------------------

    def update(
        self,
        time: Any,
        values: float | Mapping[str, float] | Sequence[float] | NDArray[np.float64],
    ) -> float | dict[str, float]:
        """Push one observation and return the component's verdict on it.

        Parameters
        ----------
        time
            Its timestamp: a :class:`~datetime.datetime`, a
            :class:`numpy.datetime64`, a pandas ``Timestamp``, an ISO 8601 string,
            or an int of UTC nanoseconds. Must be later than the newest
            observation already buffered.
        values
            The observation. A single number for a one-column component, or a
            mapping from column name to number, or a sequence in the order the
            component was fitted on.

        Returns
        -------
        float or dict of float
            The component's output for this observation — a label for a detector,
            a score for a scorer — as one number, or one per output column when
            the component emits several. ``NaN`` where the component could not
            place the observation, most often because the buffer has not filled.

        Raises
        ------
        RuntimeError
            The component has not been fitted.
        TypeError
            ``time`` is not a timestamp, or ``values`` is not a number, mapping or
            sequence.
        ValueError
            ``time`` is not after the newest buffered observation, or ``values``
            does not match the columns being tracked.

        See Also
        --------
        update_many : The same, over a batch of observations.

        Notes
        -----
        The observation goes into the buffer *before* it is judged, which is what
        makes the answer identical to the batch one: every detector here decides
        about a point using that point, and a spike is only a spike relative to
        the neighbours it sits among. Nothing after it is used, because nothing
        after it exists yet — which is also why a detector whose batch answer
        depends on the future, as a centred window does, will not agree with
        itself here. :meth:`prime` catches that.
        """
        sample = observation(self.component, self._columns, time, values)
        result: TimeSeries = self._consume(sample)
        last = result.values[0]
        if result.n_columns == 1:
            return float(last[0])
        return {name: float(last[i]) for i, name in enumerate(result.columns)}

    def update_many(self, data: Any) -> Any:
        """Push a batch of observations in order, returning one verdict each.

        Every row is judged as if it had just arrived, so this is not the same as
        running the component over ``data`` directly: a row is placed against the
        buffer as it stood at that moment and never against what came after it.
        That makes this the way to backtest a streaming setup — the numbers it
        produces are the numbers the monitor would have produced.

        Parameters
        ----------
        data
            Observations in time order, anything
            :meth:`hazure.TimeSeries.from_any` accepts.

        Returns
        -------
        Any
            One verdict per row of ``data``, in the same flavour as ``data``.

        Raises
        ------
        RuntimeError
            The component has not been fitted.
        ValueError
            The batch is not entirely after the newest buffered observation, or it
            carries columns the component was not fitted on.

        See Also
        --------
        update : The same, one observation at a time.
        """
        ts = TimeSeries.from_any(data)
        columns = self._columns or resolve_columns(self.component, ts.columns)
        ordered = ts.select(columns)
        if not ordered.n_rows:
            names = self._output_columns
            if names is None and self.component.fitted:
                # A cold stream or an older snapshot has no recorded verdict.
                # Some components need observations to determine their schema.
                context = self.buffer if self._time.size else ordered
                with suppress(ValueError, IndexError):
                    names = self.component.run(context).columns
            width = len(names) if names is not None else 1
            empty = ts.wrap(np.empty((0, width)), names).to_native()
            self._columns = columns
            return empty
        return self._consume(ordered)

    def _consume(self, data: TimeSeries) -> Any:
        """Commit a non-empty chunk once its verdicts are ready in the input backend."""
        offset = self._time.size
        # Join the chunk once and expose only the prefix available at each
        # observation. Validate the boundary and new timestamps before any run.
        times = np.concatenate((self._time, data.time))
        _check_order(times[max(offset - 1, 0) :])
        values = np.vstack((self._values, data.values)) if offset else data.values
        names: tuple[str, ...] | None = None
        verdicts: list[NDArray[np.float64]] = []
        for stop in range(offset + 1, times.size + 1):
            keep = retained(self.history, times[:stop])
            buffer = TimeSeries.from_arrays(times[keep], values[keep], data.columns)
            result = self.component.run(buffer)
            names = result.columns
            verdicts.append(result.values[-1].copy())

        output = data.wrap(np.stack(verdicts), names).to_native()
        keep = retained(self.history, times)
        self._time, self._values = times[keep].copy(), values[keep].copy()
        self._columns, self._output_columns = data.columns, names
        self._seen += data.n_rows
        return output

    def __repr__(self) -> str:
        return (
            f"Stream({self.component!r}, history={self.history!r}, "
            f"buffered={self._time.shape[0]}, n_seen={self._seen})"
        )


def _check_component(component: Any) -> None:
    """Reject anything that has no series to stream.

    Parameters
    ----------
    component
        The value passed to :class:`Stream`.

    Raises
    ------
    TypeError
        It is not a :class:`~hazure.Component`.
    """
    if not isinstance(component, Component):
        msg = (
            f"Stream needs a hazure Component to drive, got {type(component).__name__}."
        )
        raise TypeError(msg)


def _check_order(times: NDArray[np.int64]) -> None:
    """Reject the first duplicate or backwards step, including the batch boundary."""
    invalid = np.flatnonzero(times[1:] <= times[:-1])
    if invalid.size:
        i = invalid[0]
        msg = (
            f"Stream.update() went backwards: {_render_stamp(int(times[i + 1]))} "
            f"is not after the newest buffered observation "
            f"{_render_stamp(int(times[i]))}. A stream has to be fed in "
            f"time order; buffer out-of-order arrivals and pass them with "
            f"update_many() once they are sorted."
        )
        raise ValueError(msg)


def _render_stamp(nanoseconds: int) -> str:
    """Render one timestamp for an error message."""
    return str(np.datetime64(nanoseconds, "ns"))
