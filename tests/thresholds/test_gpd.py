"""Check the Grimshaw fit against SciPy and verify tail quantile inversion."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import genpareto

from hazure.thresholds._gpd import (
    _fence,
    _fit_gpd,
    _log_likelihood,
    _stationary_points,
)


def pareto_sample(
    rng: np.random.Generator, shape: float, size: int, scale: float = 1.0
) -> np.ndarray:
    """Draw from a generalised Pareto by inverting its own quantile function.

    Sampling this way rather than through scipy keeps the data a fixed function
    of the seed, so the comparison against scipy's fit is not also a comparison
    against its random variates.
    """
    uniform = rng.uniform(size=size)
    if shape == 0.0:
        return -scale * np.log(uniform)
    return scale * (uniform**-shape - 1.0) / shape


# -- the Grimshaw fit against scipy ------------------------------------------


@pytest.mark.parametrize(
    ("name", "shape"),
    [
        ("exponential", 0.0),
        ("heavy", 0.5),
        ("light", -0.3),
        ("lighter", -0.6),
    ],
)
def test_the_tail_fit_matches_scipys_likelihood(name: str, shape: float) -> None:
    """Two optimisers need not agree on parameters, only on what they maximise."""
    peaks = pareto_sample(np.random.default_rng(0), shape, 500)
    ours = _log_likelihood(peaks, *_fit_gpd(peaks))
    theirs = _log_likelihood(peaks, *_scipy_fit(peaks))
    assert ours >= theirs - 1e-6, name


def _scipy_fit(peaks: np.ndarray) -> tuple[float, float]:
    """Maximum-likelihood shape and scale from scipy, with the location pinned."""
    shape, _, scale = genpareto.fit(peaks, floc=0.0)
    return float(shape), float(scale)


@pytest.mark.parametrize("shape", [0.0, 0.25, 0.75, -0.2, -0.5])
def test_the_tail_fit_is_no_worse_than_scipy_across_sample_sizes(shape: float) -> None:
    rng = np.random.default_rng(1)
    for size in (20, 60, 250, 1000):
        peaks = pareto_sample(rng, shape, size)
        ours = _log_likelihood(peaks, *_fit_gpd(peaks))
        theirs = _log_likelihood(peaks, *_scipy_fit(peaks))
        assert ours >= theirs - 1e-6, (shape, size)


def test_the_tail_fit_recovers_the_shape_it_was_sampled_from() -> None:
    peaks = pareto_sample(np.random.default_rng(2), 0.5, 20_000)
    shape, scale = _fit_gpd(peaks)
    assert shape == pytest.approx(0.5, abs=0.05)
    assert scale == pytest.approx(1.0, abs=0.05)


def test_the_tail_fit_always_returns_a_positive_scale() -> None:
    rng = np.random.default_rng(3)
    for shape in (-0.9, -0.4, 0.0, 0.6, 1.5):
        _, scale = _fit_gpd(pareto_sample(rng, shape, 200))
        assert scale > 0.0


def test_the_tail_fit_stays_above_the_regularity_boundary() -> None:
    """Below a shape of -1 the likelihood is unbounded, so no estimate is taken."""
    rng = np.random.default_rng(4)
    for shape in (-1.0, -1.5, -3.0):
        peaks = pareto_sample(rng, shape, 400)
        fit_shape, fit_scale = _fit_gpd(peaks)
        assert fit_shape > -1.0
        assert math.isfinite(_log_likelihood(peaks, fit_shape, fit_scale))


def test_every_root_of_the_likelihood_equation_solves_it() -> None:
    peaks = pareto_sample(np.random.default_rng(5), 0.4, 300)
    largest, mean = float(peaks.max()), float(peaks.mean())
    roots = list(_stationary_points(peaks, largest, mean))
    assert roots
    for theta in roots:
        terms = 1.0 + theta * peaks
        residual = np.mean(1.0 / terms) * (1.0 + np.mean(np.log(terms))) - 1.0
        assert abs(float(residual)) < 1e-6


def test_the_log_likelihood_rejects_parameters_that_exclude_an_excess() -> None:
    peaks = np.array([0.5, 1.0, 4.0])
    # A shape of -0.1 with scale 1 puts the tail's endpoint at 10, inside which
    # every excess must lie; scale 0.2 moves it to 2 and leaves 4.0 outside.
    assert math.isfinite(_log_likelihood(peaks, -0.1, 1.0))
    assert _log_likelihood(peaks, -0.1, 0.2) == -math.inf
    assert _log_likelihood(peaks, 0.3, 0.0) == -math.inf


def test_the_fence_uses_the_exponential_form_at_a_shape_of_zero() -> None:
    assert _fence(2.0, 0.0, 3.0, 0.01) == pytest.approx(2.0 - 3.0 * math.log(0.01))
    # And approaches it as the shape is taken to zero from either side.
    for shape in (1e-7, -1e-7):
        assert _fence(2.0, shape, 3.0, 0.01) == pytest.approx(
            _fence(2.0, 0.0, 3.0, 0.01), rel=1e-4
        )
