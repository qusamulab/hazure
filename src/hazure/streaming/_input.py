"""Column selection and single-observation input for a live stream."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from hazure._core import TimeSeries
from hazure._core.time import _timestamp_to_ns

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from hazure._core import Component


def observation(
    component: Component,
    columns: tuple[str, ...] | None,
    time: Any,
    values: float | Mapping[str, float] | Sequence[float] | NDArray[np.float64],
) -> TimeSeries:
    """Read a single observation in the stream's column order."""
    stamp = _timestamp_to_ns(time)
    if isinstance(values, Mapping):
        mapping = {str(name): float(item) for name, item in values.items()}
        columns = columns or resolve_columns(component, tuple(mapping))
        missing = [name for name in columns if name not in mapping]
        if missing:
            msg = (
                f"Stream.update() is missing {missing}; this component tracks "
                f"{list(columns)}."
            )
            raise ValueError(msg)
        row = np.asarray([[mapping[name] for name in columns]], dtype=np.float64)
    else:
        scalar = isinstance(values, float | int | np.number) and not isinstance(
            values, bool
        )
        try:
            row = np.asarray(values, dtype=np.float64).reshape(1, -1)
        except (TypeError, ValueError) as error:
            msg = (
                f"Stream.update() cannot read {values!r} as an observation. Pass "
                f"a number, a mapping from column name to value, or a sequence."
            )
            raise TypeError(msg) from error

        # Prefer fitted names only when the width agrees. TimeSeries supplies
        # the usual placeholder names for anonymous observations.
        learned = component.feature_names
        if columns is None and learned is not None and len(learned) == row.shape[1]:
            columns = learned
        if columns is not None and row.shape[1] != len(columns):
            if scalar:
                msg = (
                    f"Stream.update() was given one number, but this component "
                    f"tracks {list(columns)}. Pass a mapping from column "
                    f"name to value."
                )
            else:
                msg = (
                    f"Stream.update() was given {row.shape[1]} values, but this "
                    f"component tracks {len(columns)}: {list(columns)}."
                )
            raise ValueError(msg)
    return TimeSeries.from_arrays(np.asarray([stamp]), row, columns)


def resolve_columns(component: Component, offered: tuple[str, ...]) -> tuple[str, ...]:
    """Decide which columns a stream tracks, and in which order.

    Parameters
    ----------
    component
        The component being streamed.
    offered
        Column names on an incoming mapping or batch.

    Returns
    -------
    tuple of str
        The columns to buffer, ordered as the component was fitted.

    Raises
    ------
    ValueError
        The component was fitted on columns the caller has not offered.
    """
    learned = component.feature_names
    if learned is None:
        return offered
    missing = [name for name in learned if name not in offered]
    if missing:
        msg = (
            f"{component!r} was fitted on {list(learned)}, and "
            f"{missing} is not among the {list(offered)} being streamed. Feed the "
            f"stream the same columns the component was fitted on."
        )
        raise ValueError(msg)
    return learned
