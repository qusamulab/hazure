"""Chronological train and test splits across dataframe backends."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from hazure import TimeSeries
from hazure.evaluation import split_train_test
from tests.helpers import BACKENDS, make_native

DAY = 86_400_000_000_000


def daily(n_rows: int) -> pd.DataFrame:
    """A daily frame whose values are their own positions."""
    index = pd.date_range("2024-01-01", periods=n_rows, freq="D", name="time")
    return pd.DataFrame({"x": np.arange(float(n_rows))}, index=index)


def layout(data: pd.DataFrame, folds: list[tuple[Any, Any]]) -> list[str]:
    """Render each fold as a train/test/unused position string."""
    rendered = []
    for train, test in folds:
        row = ["0"] * len(data)
        for value in train["x"].to_numpy():
            row[int(value)] = "1"
        for value in test["x"].to_numpy():
            row[int(value)] = "2"
        rendered.append("".join(row))
    return rendered


def test_mode_1_cuts_equal_disjoint_folds() -> None:
    data = daily(40)
    assert layout(data, split_train_test(data, mode=1, n_splits=4)) == [
        "1111111222000000000000000000000000000000",
        "0000000000111111122200000000000000000000",
        "0000000000000000000011111112220000000000",
        "0000000000000000000000000000001111111222",
    ]


def test_mode_2_nests_folds_that_all_start_at_the_first_observation() -> None:
    data = daily(40)
    assert layout(data, split_train_test(data, mode=2, n_splits=4)) == [
        "1111111222000000000000000000000000000000",
        "1111111111111122222200000000000000000000",
        "1111111111111111111112222222220000000000",
        "1111111111111111111111111111222222222222",
    ]


def test_mode_3_appends_a_fixed_size_test_block_to_a_growing_train_window() -> None:
    data = daily(40)
    assert layout(data, split_train_test(data, mode=3, n_splits=4)) == [
        "1111111122222222000000000000000000000000",
        "1111111111111111222222220000000000000000",
        "1111111111111111111111112222222200000000",
        "1111111111111111111111111111111122222222",
    ]


def test_mode_4_tests_a_growing_train_window_against_the_whole_remainder() -> None:
    data = daily(40)
    assert layout(data, split_train_test(data, mode=4, n_splits=4)) == [
        "1111111122222222222222222222222222222222",
        "1111111111111111222222222222222222222222",
        "1111111111111111111111112222222222222222",
        "1111111111111111111111111111111122222222",
    ]


def test_the_default_split_is_one_fold_cut_at_the_train_ratio() -> None:
    folds = split_train_test(daily(10))
    assert len(folds) == 1
    assert (len(folds[0][0]), len(folds[0][1])) == (7, 3)


def test_train_ratio_moves_the_cut() -> None:
    folds = split_train_test(daily(10), train_ratio=0.9)
    assert (len(folds[0][0]), len(folds[0][1])) == (9, 1)


def test_modes_3_and_4_ignore_train_ratio() -> None:
    data = daily(20)
    for mode in (3, 4):
        lax = split_train_test(data, mode=mode, n_splits=2, train_ratio=0.2)
        strict = split_train_test(data, mode=mode, n_splits=2, train_ratio=0.9)
        assert layout(data, lax) == layout(data, strict)


def test_every_mode_1_fold_uses_each_observation_exactly_once() -> None:
    data = daily(23)
    seen = [
        value
        for train, test in split_train_test(data, mode=1, n_splits=3)
        for value in [*train["x"].to_numpy(), *test["x"].to_numpy()]
    ]
    assert sorted(seen) == list(np.arange(23.0))


def test_a_split_keeps_the_frequency_of_the_parent_series() -> None:
    train, _ = split_train_test(daily(10), mode=1)[0]
    assert TimeSeries.from_any(train).freq == DAY


@pytest.mark.parametrize("backend", BACKENDS)
def test_split_train_test_returns_the_flavour_it_was_given(backend: str) -> None:
    native = make_native(backend, np.arange(10.0))
    train, test = split_train_test(native, mode=1)[0]
    assert type(train) is type(native)
    assert type(test) is type(native)
    assert len(train) == 7
    assert len(test) == 3


def test_split_train_test_rejects_a_plain_list() -> None:
    with pytest.raises(TypeError, match="not a supported dataframe"):
        split_train_test([1.0, 2.0, 3.0])


def test_split_train_test_rejects_a_non_integer_mode() -> None:
    with pytest.raises(TypeError, match="mode must be an int"):
        split_train_test(daily(10), mode=1.0)  # type: ignore[arg-type]


def test_split_train_test_rejects_a_non_integer_n_splits() -> None:
    with pytest.raises(TypeError, match="n_splits must be an int"):
        split_train_test(daily(10), n_splits="2")  # type: ignore[arg-type]


def test_split_train_test_rejects_a_non_numeric_train_ratio() -> None:
    with pytest.raises(TypeError, match="train_ratio must be a number"):
        split_train_test(daily(10), train_ratio="0.7")  # type: ignore[arg-type]


def test_split_train_test_rejects_an_unknown_mode() -> None:
    with pytest.raises(ValueError, match=r"mode must be one of \[1, 2, 3, 4\]"):
        split_train_test(daily(10), mode=5)


def test_split_train_test_rejects_a_non_positive_n_splits() -> None:
    with pytest.raises(ValueError, match="n_splits must be at least 1"):
        split_train_test(daily(10), n_splits=0)


@pytest.mark.parametrize("ratio", [0.0, 1.0, -0.5, 1.5])
def test_split_train_test_rejects_a_train_ratio_outside_the_open_unit_interval(
    ratio: float,
) -> None:
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        split_train_test(daily(10), train_ratio=ratio)


def test_split_train_test_refuses_to_return_an_empty_side() -> None:
    with pytest.raises(ValueError, match="would be empty on one side"):
        split_train_test(daily(4), mode=1, n_splits=4)


def test_a_pyarrow_table_splits_into_tables() -> None:
    table = make_native("pyarrow", np.arange(12.0))
    folds = split_train_test(table, mode=3, n_splits=2)
    assert all(isinstance(part, pa.Table) for fold in folds for part in fold)
    assert [(len(a), len(b)) for a, b in folds] == [(4, 4), (8, 4)]
