"""Running a per-series component over every column of a frame.

Most algorithms judge one series at a time. Handed a frame, such a component
trains one independent copy of itself per column, so that each column learns its
own notion of normal, and at run time sends every column to the copy that
learned it. Nothing here knows what the component computes; it only routes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from hazure._core.component import Component
    from hazure._core.series import TimeSeries

__all__ = ["column_inputs", "fit_columns", "join_all", "join_columns", "resolve_input"]


def fit_columns(template: Component, ts: TimeSeries) -> dict[str, Component]:
    """Train one fresh copy of ``template`` on each column of ``ts``.

    Parameters
    ----------
    template
        The component to copy. It is cloned, never fitted itself.
    ts
        Training data with one or more columns.

    Returns
    -------
    dict
        Column names mapped to the copy fitted on that column.
    """
    models = {name: template.clone() for name in ts.columns}
    for name, model in models.items():
        model.fit(ts.select(name))
    return models


def column_inputs(
    template: Component, ts: TimeSeries
) -> Iterator[tuple[str, Component, TimeSeries]]:
    """Pair each input column with its fitted copy or the stateless template."""
    models = template._column_models
    for name in ts.columns:
        model = template if models is None else models[name]
        yield name, model, ts.select(name)


def join_columns(results: Iterable[tuple[str, TimeSeries]]) -> TimeSeries:
    """Join column outputs, qualifying names when a component widens a column."""
    parts = []
    for name, result in results:
        if result.columns != (name,):
            result = result.wrap(
                result.values, [f"{name}_{column}" for column in result.columns]
            )
        parts.append(result)
    return join_all(parts)


def resolve_input(component: Component, ts: TimeSeries) -> tuple[Component, TimeSeries]:
    """Resolve the fitted component and input for the offered columns.

    Parameters
    ----------
    component
        A fitted component.
    ts
        The input about to be run.

    Returns
    -------
    Component, TimeSeries
        The column's fitted copy for a single-column subset, or the component
        itself. Multivariate input is reordered to the training layout.

    Raises
    ------
    ValueError
        A column has no trained copy, or a multivariate component is missing a
        column it was trained on.
    """
    learned = component.feature_names
    if learned is None:
        return component, ts
    models = component._column_models
    name = type(component).__name__

    if models is not None:
        missing = [c for c in ts.columns if c not in models]
        if missing:
            msg = (
                f"{name} was fitted on {list(learned)} and has nothing trained "
                f"for {missing}."
            )
            raise ValueError(msg)
        if ts.is_univariate:
            return models[ts.columns[0]], ts
        return component, ts

    if component.is_multivariate:
        missing = [c for c in learned if c not in ts.columns]
        if missing:
            msg = (
                f"{name} was fitted on {list(learned)} but the input is missing "
                f"{missing}."
            )
            raise ValueError(msg)
        # Reorder to the training layout; extra columns are dropped, since the
        # model has no coefficients for them.
        return component, ts.select(learned)
    return component, ts


def join_all(parts: Iterable[TimeSeries]) -> TimeSeries:
    """Join series into one, aligning on the time axis."""
    iterator = iter(parts)
    first = next(iterator, None)
    if first is None:  # pragma: no cover - callers always pass at least one
        raise ValueError("Nothing to combine.")
    return first.join(*iterator)
