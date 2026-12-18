"""Generalised Pareto tail fitting and quantile inversion for POT."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from numpy.typing import NDArray


#: Points sampled per stretch of the scan for roots of the likelihood equation.
#: A sign change is bisected to convergence once found, so this only has to be
#: fine enough not to step over one — not fine enough to locate it.
_SCAN_POINTS = 12

#: Relative width at which bisection stops. The root is a nuisance parameter —
#: what it feeds is a shape and scale that then get compared by likelihood — so
#: there is nothing to gain from resolving it beyond this.
_TOLERANCE = 1e-10


def _fence(start: float, shape: float, scale: float, conditional: float) -> float:
    """Invert the fitted tail to find the score exceeded with a given probability.

    Parameters
    ----------
    start
        Where the tail was taken to begin.
    shape
        Generalised Pareto shape.
    scale
        Generalised Pareto scale, positive.
    conditional
        Target probability, already rescaled to be conditional on having cleared
        ``start``. Must be in ``(0, 1)``.

    Returns
    -------
    float
        The cut-off.
    """
    if shape == 0.0:
        return start - scale * math.log(conditional)
    return start + (scale / shape) * (math.pow(conditional, -shape) - 1.0)


def _fit_gpd(peaks: NDArray[np.float64]) -> tuple[float, float]:
    """Maximum-likelihood shape and scale of a generalised Pareto, by Grimshaw.

    Parameters
    ----------
    peaks
        Strictly positive excesses over the tail start.

    Returns
    -------
    tuple of float
        ``(shape, scale)``. The scale is always positive; a shape of exactly zero
        means the exponential limit fitted better than any root did.

    Notes
    -----
    Writing ``mean_i`` for an average over the excesses, the substitution
    ``theta = gamma / sigma`` gives the profile maximum a closed form,
    ``gamma(theta) = mean_i log(1 + theta * Y_i)``, so the two-parameter fit
    collapses to finding the ``theta`` where::

        mean_i 1 / (1 + theta * Y_i)
            * (1 + mean_i log(1 + theta * Y_i)) = 1

    ``theta = 0`` solves that for every sample, and is the exponential case — so it
    is evaluated directly rather than searched for, and the search covers the two
    sides of it separately.
    """
    largest = float(peaks.max())
    mean = float(peaks.mean())

    # The exponential limit, which is both a real candidate and the fallback if
    # no root survives: its scale is always positive and its likelihood finite.
    best_shape, best_scale = 0.0, mean
    best = _log_likelihood(peaks, 0.0, mean)

    for theta in _stationary_points(peaks, largest, mean):
        shape = float(np.mean(np.log1p(theta * peaks)))
        scale = shape / theta
        if not (scale > 0.0 and math.isfinite(scale) and math.isfinite(shape)):
            continue
        likelihood = _log_likelihood(peaks, shape, scale)
        if likelihood > best:
            best_shape, best_scale, best = shape, scale, likelihood

    return best_shape, best_scale


def _stationary_points(
    peaks: NDArray[np.float64], largest: float, mean: float
) -> Iterator[float]:
    """Yield the non-zero roots of Grimshaw's likelihood equation.

    Parameters
    ----------
    peaks
        Strictly positive excesses.
    largest, mean
        Their maximum and mean, already computed by the caller.

    Yields
    ------
    float
        One root per sign change found on the scan.

    Notes
    -----
    The two sides of zero need scanning very differently, because the equation
    behaves very differently on them.

    Below zero the domain stops at ``-1 / max(peaks)``, where the log term
    diverges, and that edge is close to where the estimate ends up whenever the
    likelihood is maximised on the boundary — a light tail whose fitted endpoint
    coincides with the largest excess observed. So the negative grid is placed as
    a fraction of the distance to that edge and packed towards both ends of it,
    since an evenly spaced grid resolves neither the root that sits against the
    edge nor the one that creeps towards zero.

    Above zero the domain is unbounded, and the equation falls monotonically
    towards ``-1`` as theta grows, crossing at most once. A logarithmic grid
    spanning twenty-four decades of ``theta`` therefore cannot step over the
    crossing, and its far end lies where the implied shape is larger than any
    tail worth fitting.
    """

    def equation(theta: float) -> float:
        terms = 1.0 + theta * peaks
        return float(np.mean(1.0 / terms) * (1.0 + np.mean(np.log(terms))) - 1.0)

    ends = np.logspace(-12.0, -1.0, _SCAN_POINTS)
    fractions = np.unique(
        np.concatenate([ends, np.linspace(0.1, 0.9, _SCAN_POINTS), 1.0 - ends])
    )
    # Ascending in theta: the largest fraction of the distance to the edge is the
    # most negative, so the fractions run backwards.
    yield from _roots(equation, (-1.0 / largest) * fractions[::-1])
    yield from _roots(equation, np.logspace(-12.0, 12.0, 4 * _SCAN_POINTS) / mean)


def _roots(
    equation: Callable[[float], float], grid: NDArray[np.float64]
) -> Iterator[float]:
    """Bisect every sign change of ``equation`` across an ascending scan.

    Parameters
    ----------
    equation
        The function to solve for zero.
    grid
        Points to evaluate, strictly increasing.

    Yields
    ------
    float
        One root per sign change.
    """
    values = [equation(float(point)) for point in grid]
    for index in range(len(values) - 1):
        left, right = values[index], values[index + 1]
        if not (math.isfinite(left) and math.isfinite(right)):
            continue
        if left == 0.0:
            yield float(grid[index])
            continue
        if (left < 0.0) == (right < 0.0):
            continue
        yield _bisect(equation, float(grid[index]), float(grid[index + 1]), left)


def _bisect(
    equation: Callable[[float], float], low: float, high: float, at_low: float
) -> float:
    """Halve a bracket known to change sign until it is narrower than the tolerance.

    Parameters
    ----------
    equation
        The function to solve for zero.
    low, high
        A bracket over which ``equation`` changes sign.
    at_low
        ``equation(low)``, already computed by the caller.

    Returns
    -------
    float
        The midpoint of the final bracket.

    Notes
    -----
    The stopping rule has to allow for the bracket running out of floats before it
    runs out of width. The scan that produced these brackets packs points hard
    against the edge of the domain, where two neighbours can be a part in a
    trillion apart while sitting on numbers of order one — and a relative
    tolerance alone would then ask for a width no float64 between them can express,
    leaving the midpoint equal to one of the ends and the loop turning forever. So
    the bracket collapsing is a stopping condition in its own right.
    """
    negative_at_low = at_low < 0.0
    span = high - low
    middle = 0.5 * (low + high)
    while high - low > _TOLERANCE * span:
        middle = 0.5 * (low + high)
        if middle <= low or middle >= high:
            break
        value = equation(middle)
        if value == 0.0:
            return middle
        if (value < 0.0) == negative_at_low:
            low = middle
        else:
            high = middle
    return middle


def _log_likelihood(peaks: NDArray[np.float64], shape: float, scale: float) -> float:
    """Log-likelihood of a generalised Pareto at one parameter pair.

    Parameters
    ----------
    peaks
        Strictly positive excesses.
    shape
        Generalised Pareto shape. Zero is read as the exponential limit rather
        than approached through it.
    scale
        Generalised Pareto scale.

    Returns
    -------
    float
        The log-likelihood, or ``-inf`` where the parameters put any excess
        outside the distribution's support.
    """
    if scale <= 0.0:
        return -math.inf
    n = peaks.size
    if shape == 0.0:
        return -n * math.log(scale) - float(peaks.sum()) / scale
    support = 1.0 + shape * peaks / scale
    if bool(np.any(support <= 0.0)):
        return -math.inf
    return -n * math.log(scale) - (1.0 + 1.0 / shape) * float(np.sum(np.log(support)))
