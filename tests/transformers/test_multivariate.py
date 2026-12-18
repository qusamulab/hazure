"""Regression and principal component analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from hazure.transformers import (
    OrdinaryLeastSquares,
    PcaColumnError,
    PcaProjection,
    PcaReconstruction,
    PcaReconstructionError,
    RegressionResidual,
)
from tests.transformers.helpers import (
    applied,
    daily_frame,
    flat,
    rank_one_frame,
)


def test_an_exact_linear_relationship_leaves_no_residual() -> None:
    drive = np.arange(6.0)
    frame = daily_frame({"drive": drive, "follow": 2.0 * drive + 1.0})
    residual = applied(RegressionResidual(target="follow"), frame)
    assert residual.columns == ("residual",)
    np.testing.assert_allclose(flat(residual), np.zeros(6), atol=1e-12)


def test_a_broken_relationship_shows_up_in_the_residual() -> None:
    drive = np.arange(6.0)
    follow = 2.0 * drive + 1.0
    follow[4] += 10.0
    frame = daily_frame({"drive": drive, "follow": follow})
    residual = flat(applied(RegressionResidual(target="follow"), frame))
    assert int(np.argmax(np.abs(residual))) == 4


def test_regression_residual_accepts_any_fit_predict_object() -> None:
    class AlwaysZero:
        def fit(self, X: Any, y: Any) -> Any:
            return self

        def predict(self, X: Any) -> Any:
            return np.zeros(X.shape[0])

    frame = daily_frame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    model = RegressionResidual(target="b", regressor=AlwaysZero())
    np.testing.assert_array_equal(flat(applied(model, frame)), [4.0, 5.0, 6.0])


def test_regression_residual_leaves_incomplete_rows_missing() -> None:
    frame = daily_frame({"a": [1.0, 2.0, np.nan, 4.0], "b": [2.0, 4.0, 6.0, 8.0]})
    residual = flat(applied(RegressionResidual(target="b"), frame))
    assert np.isnan(residual[2])
    np.testing.assert_allclose(residual[[0, 1, 3]], np.zeros(3), atol=1e-12)


def test_regression_residual_rejects_an_unknown_target() -> None:
    frame = daily_frame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    with pytest.raises(ValueError, match="not a column of the training data"):
        RegressionResidual(target="missing").fit(frame)


def test_regression_residual_needs_a_feature_column() -> None:
    with pytest.raises(ValueError, match="at least one column besides"):
        RegressionResidual(target="a").fit(daily_frame({"a": [1.0, 2.0]}))


def test_regression_residual_needs_a_complete_training_row() -> None:
    frame = daily_frame({"a": [np.nan, 2.0], "b": [3.0, np.nan]})
    with pytest.raises(ValueError, match="nothing to regress on"):
        RegressionResidual(target="b").fit(frame)


def test_regression_residual_rejects_an_input_missing_a_feature() -> None:
    frame = daily_frame({"a": [1.0, 2.0, 3.0], "b": [2.0, 4.0, 6.0]})
    model = RegressionResidual(target="b").fit(frame)
    with pytest.raises(ValueError, match="the input is missing"):
        model.run(daily_frame({"b": [1.0, 2.0, 3.0], "c": [1.0, 1.0, 1.0]}))


def test_ordinary_least_squares_recovers_known_coefficients() -> None:
    X = np.column_stack([np.arange(5.0), np.ones(5)])
    model = OrdinaryLeastSquares().fit(X, 3.0 * np.arange(5.0) - 2.0)
    assert model.coefficients_[0] == pytest.approx(3.0)
    assert model.intercept_ + model.coefficients_[1] == pytest.approx(-2.0)


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------


def test_reconstruction_of_a_rank_one_subspace_is_exact() -> None:
    error = applied(PcaReconstructionError(k=1), rank_one_frame())
    assert error.columns == ("error",)
    np.testing.assert_allclose(flat(error), np.zeros(5), atol=1e-18)


def test_reconstruction_recovers_rank_one_data_column_by_column() -> None:
    frame = rank_one_frame()
    rebuilt = applied(PcaReconstruction(k=1), frame)
    assert rebuilt.columns == ("a", "b")
    np.testing.assert_allclose(rebuilt.values, frame.values, atol=1e-12)


def test_reconstruction_error_finds_a_point_off_the_subspace() -> None:
    base = np.arange(5.0)
    other = 2.0 * base
    other[2] += 1.0
    frame = daily_frame({"a": base, "b": other})
    error = flat(applied(PcaReconstructionError(k=1), frame))
    assert int(np.argmax(error)) == 2
    assert error[2] > 10 * error[0]


def test_the_projection_names_one_column_per_component() -> None:
    frame = daily_frame(
        {"a": [1.0, 2.0, 3.0], "b": [3.0, 1.0, 2.0], "c": [2.0, 3.0, 1.0]}
    )
    assert applied(PcaProjection(k=2), frame).columns == ("pc0", "pc1")


def test_the_projection_of_a_rank_one_subspace_is_exact() -> None:
    """Coordinates along the single direction, scaled by its unit length."""
    scores = flat(applied(PcaProjection(k=1), rank_one_frame()))
    centred = np.arange(5.0) - 2.0
    np.testing.assert_allclose(scores, centred * np.sqrt(5.0))


def test_the_projection_sign_is_fixed_rather_than_arbitrary() -> None:
    model = PcaProjection(k=1).fit(rank_one_frame())
    assert model.components_[0, np.argmax(np.abs(model.components_[0]))] > 0


def test_pca_stores_the_training_mean_and_components() -> None:
    model = PcaProjection(k=1).fit(rank_one_frame())
    np.testing.assert_allclose(model.mean_, [2.0, 5.0])
    np.testing.assert_allclose(model.components_, [[1.0, 2.0] / np.sqrt(5.0)])


def test_pca_leaves_rows_with_a_missing_value_missing() -> None:
    base = np.arange(5.0)
    other = 2.0 * base
    other[3] = np.nan
    frame = daily_frame({"a": base, "b": other})
    for transformer in (
        PcaProjection(k=1),
        PcaReconstruction(k=1),
        PcaReconstructionError(k=1),
        PcaColumnError(k=1),
    ):
        result = applied(transformer, frame)
        assert np.isnan(result.values[3]).all()
        assert not np.isnan(result.values[[0, 1, 2, 4]]).any()


def test_pca_rejects_more_components_than_columns() -> None:
    with pytest.raises(ValueError, match="exceeds the 2 column"):
        PcaProjection(k=3).fit(rank_one_frame())


def test_pca_rejects_a_non_positive_component_count() -> None:
    with pytest.raises(ValueError, match="k must be at least 1"):
        PcaProjection(k=0).fit(rank_one_frame())


def test_pca_needs_enough_complete_rows() -> None:
    frame = daily_frame({"a": [1.0, np.nan, np.nan], "b": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="at least 2 rows with no missing"):
        PcaProjection(k=2).fit(frame)


def test_pca_rejects_a_component_count_raised_after_fitting() -> None:
    model = PcaProjection(k=1).fit(rank_one_frame())
    model.set_params(k=2)
    with pytest.raises(ValueError, match="component"):
        model.run(rank_one_frame())


def test_the_column_errors_sum_to_the_reconstruction_error() -> None:
    """The identity the decomposition exists for, at two subspace sizes."""
    rng = np.random.default_rng(11)
    frame = daily_frame({name: rng.normal(size=40) for name in "abcd"})
    for k in (1, 3):
        parts = applied(PcaColumnError(k=k), frame)
        total = flat(applied(PcaReconstructionError(k=k), frame))
        np.testing.assert_allclose(parts.values.sum(axis=1), total)


def test_the_column_error_lands_on_the_pair_that_disagrees() -> None:
    """A break in one of two matched columns charges the pair, not the third."""
    base = np.arange(20.0)
    partner = base.copy()
    partner[8:10] += 8.0
    frame = daily_frame(
        {"a": base, "b": partner, "c": np.tile([0.0, 9.0, 3.0, 12.0], 5)}
    )
    parts = applied(PcaColumnError(k=2), frame).values
    totals = parts.sum(axis=1)
    # The two broken rows dominate, and inside them the unrelated column is
    # untouched: what the residual localises is the failed relation.
    assert totals[8:10].min() > 10 * np.delete(totals, [8, 9]).max()
    assert (parts[8:10, :2].sum(axis=1) / totals[8:10] > 0.99).all()


def test_the_column_error_keeps_the_input_columns_in_order() -> None:
    frame = daily_frame(
        {"b": [1.0, 2.0, 3.0], "a": [3.0, 1.0, 2.0], "c": [2.0, 3.0, 1.0]}
    )
    assert applied(PcaColumnError(k=2), frame).columns == ("b", "a", "c")


def test_the_column_error_rejects_a_component_count_raised_after_fitting() -> None:
    model = PcaColumnError(k=1).fit(rank_one_frame())
    model.set_params(k=2)
    with pytest.raises(ValueError, match="component"):
        model.run(rank_one_frame())
