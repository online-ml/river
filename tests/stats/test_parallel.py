from __future__ import annotations

import copy
import math
import random
import typing

import numpy as np
import pytest

from river import stats


def test_add_mean() -> None:
    A = stats.Mean()
    B = stats.Mean()
    C = stats.Mean()

    X = [random.random() for _ in range(30)]
    Y = [random.random() for _ in range(30)]
    W = [random.random() for _ in range(30)]

    for i, (x, y, w) in enumerate(zip(X, Y, W)):
        A.update(x, w)
        B.update(y, w)
        C.update(x, w)
        C.update(y, w)

        D = A + B
        assert math.isclose(C.get(), D.get())

        # TODO: clone should work instead of deepcopy
        E = copy.deepcopy(A)
        E += B
        assert math.isclose(C.get(), E.get())

        assert math.isclose(
            C.get(), np.average(X[: i + 1] + Y[: i + 1], weights=W[: i + 1] + W[: i + 1])
        )


def test_merge_mean_large_weights() -> None:
    left = stats.Mean()
    left.update(4.0, w=1e308)
    right = stats.Mean()
    right.update(2.0, w=5e307)
    merged = left + right
    assert merged.get() == pytest.approx(10 / 3)
    assert (merged - right).get() == pytest.approx(4.0)


def test_mean_keeps_unit_weight_at_float_precision_limit() -> None:
    mean = stats.Mean()
    large_weight = float(2**53)
    mean.update(2.0, w=large_weight)
    mean.update(2.0)

    copied = copy.deepcopy(mean)
    copied.revert(2.0, w=large_weight)
    assert copied.n == 1.0
    assert copied.get() == 2.0
    assert mean.n == large_weight

    mean.revert(2.0, w=large_weight)
    assert mean.n == 1.0
    assert mean.get() == 2.0


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 0, 2)])
def test_mean_revert_decimal_weights(order: tuple[int, ...]) -> None:
    observations = [(0.0, 0.1), (1.0, 0.2), (2.0, 0.3)]
    mean = stats.Mean()
    other = stats.Mean()
    for x, w in observations[:2]:
        mean.update(x, w)
    other.update(*observations[2])
    mean += other

    for i in order:
        mean.revert(*observations[i])

    assert mean.n == 0.0
    assert mean.get() == 0.0
    mean.update(7.0, w=0.25)
    assert mean.n == 0.25
    assert mean.get() == 7.0


def _weighted_var(X: typing.Any, W: typing.Any, ddof: int) -> float:
    average = np.average(X, weights=W)
    return float(np.average((X - average) ** 2, weights=W) * len(X) / (len(X) - ddof))


@pytest.mark.parametrize("ddof", [pytest.param(ddof, id=f"{ddof=}") for ddof in [0, 1, 2]])
def test_add_var(ddof: int) -> None:
    A = stats.Var(ddof)
    B = stats.Var(ddof)
    C = stats.Var(ddof)

    X = [random.random() for _ in range(30)]
    Y = [random.random() for _ in range(30)]
    W = [1 for _ in range(30)]

    for i, (x, y, w) in enumerate(zip(X, Y, W)):
        A.update(x, w)
        B.update(y, w)
        C.update(x, w)
        C.update(y, w)

        D = A + B
        assert math.isclose(C.get(), D.get())

        E = A.clone(include_attributes=True)
        E += B
        assert math.isclose(C.get(), E.get())

        if i >= ddof:
            assert math.isclose(
                C.get(), _weighted_var(X[: i + 1] + Y[: i + 1], W[: i + 1] + W[: i + 1], ddof=ddof)
            )


def test_var_combination_preserves_weight_correction() -> None:
    left = stats.Var()
    right = stats.Var()
    large_weight = float(2**53)
    left.update(0.0, w=large_weight)
    left.update(0.0)
    right.update(0.0)

    merged = left + right
    remaining = merged - left
    assert remaining.n == 1.0
    assert remaining.mean.get() == 0.0

    merged.revert(0.0, w=large_weight)
    assert merged.n == 2.0
    assert left.n == large_weight
    assert right.n == 1.0
    left.revert(0.0, w=large_weight)
    assert left.n == 1.0


@pytest.mark.parametrize("on_mean", [False, True])
def test_var_combination_copies_extra_state(on_mean: bool) -> None:
    left = stats.Var()
    right = stats.Var()
    left.update(0.0)
    right.update(1.0)
    owner = left.mean if on_mean else left
    setattr(owner, "extra", [])

    merged = left + right
    copied_owner = merged.mean if on_mean else merged
    getattr(copied_owner, "extra").append(1)
    assert getattr(owner, "extra") == []


@pytest.mark.parametrize(
    "factory", [stats.Mean, stats.Var, stats.Cov, stats.EWMean, stats.PearsonCorr]
)
def test_stat_deepcopy_preserves_shared_state(factory: typing.Callable) -> None:
    original = factory()
    shared = [original]
    original.first = original.second = shared

    copied = copy.deepcopy(original)

    assert copied is not original
    assert copied.first is copied.second
    assert copied.first is not shared
    assert copied.first[0] is copied


@pytest.mark.parametrize(
    ("factory", "rows", "next_row"),
    [
        (stats.EWMean, [(2.0,), (6.0,)], (10.0,)),
        (stats.PearsonCorr, [(1.0, 4.0), (2.0, 6.0), (3.0, 5.0)], (4.0, 2.0)),
    ],
)
def test_stat_deepcopy_can_continue_updates(
    factory: typing.Callable,
    rows: list[tuple[float, ...]],
    next_row: tuple[float, ...],
) -> None:
    original = factory()
    for row in rows:
        original.update(*row)
    initial = original.get()

    copied = copy.deepcopy(original)
    copied.update(*next_row)

    assert original.get() == initial
    original.update(*next_row)
    assert copied.get() == original.get()


def test_stat_subclass_deepcopy_uses_custom_state() -> None:
    class CustomVar(stats.Var):
        __slots__ = ("extra",)
        extra: list[int]

        def __getstate__(self) -> typing.Any:
            attributes, slots = super().__getstate__()
            slots["extra"] = self.extra + [2]
            return attributes, slots

    original = CustomVar()
    original.extra = [1]
    copied = copy.deepcopy(original)

    assert type(copied) is CustomVar
    assert copied.extra == [1, 2]
    assert original.extra == [1]


@pytest.mark.parametrize(
    "stat",
    [
        pytest.param(stat, id=stat.__class__.__name__)
        for stat in [stats.Mean(), stats.Var(ddof=0), stats.Var(ddof=1), stats.Var(ddof=2)]
    ],
)
def test_sub(stat: typing.Any) -> None:
    A = copy.deepcopy(stat)
    B = copy.deepcopy(stat)
    C = copy.deepcopy(stat)

    X = [random.random() for _ in range(30)]
    Y = [random.random() for _ in range(30)]
    W = [random.random() for _ in range(30)]

    for x, y, w in zip(X, Y, W):
        A.update(x, w)
        B.update(y, w)
        C.update(x, w)
        C.update(y, w)

    D = C - B
    assert math.isclose(D.get(), A.get())

    C -= B
    assert math.isclose(C.get(), A.get())


@pytest.mark.parametrize(
    "stat",
    [
        pytest.param(stat, id=stat.__class__.__name__)
        for stat in [stats.Mean(), stats.Var(ddof=0), stats.Var(ddof=1), stats.Var(ddof=2)]
    ],
)
def test_sub_back_to_zero(stat: typing.Any) -> None:
    A = copy.deepcopy(stat)
    B = copy.deepcopy(stat)
    C = copy.deepcopy(stat)

    x = random.random()
    A.update(x)
    B.update(x)

    D = A - B
    assert math.isclose(D.get(), C.get())


@pytest.mark.parametrize(
    "ddof",
    [pytest.param(ddof, id=f"{ddof=}") for ddof in [0, 1]],
)
def test_add_cov(ddof: int) -> None:
    c1 = stats.Cov(ddof=ddof)
    c2 = stats.Cov(ddof=ddof)

    X = [random.random() for _ in range(30)]
    Y = [random.random() for _ in range(30)]

    W = [random.random() for _ in range(30)]
    Z = [random.random() for _ in range(30)]

    for i, (x, y, w, z) in enumerate(zip(X, Y, W, Z)):
        c1.update(x, y)
        c2.update(w, z)
        if i >= c1.ddof:
            assert math.isclose(
                c1.get(),
                np.cov(X[: i + 1], Y[: i + 1], ddof=ddof)[0, 1],
                abs_tol=1e-10,
            )
            assert math.isclose(
                c2.get(),
                np.cov(W[: i + 1], Z[: i + 1], ddof=ddof)[0, 1],
                abs_tol=1e-10,
            )
            assert math.isclose(
                (c1 + c2).get(),
                np.cov(X[: i + 1] + W[: i + 1], Y[: i + 1] + Z[: i + 1], ddof=ddof)[0, 1],
                abs_tol=1e-10,
            )

    c1 += c2
    assert math.isclose(c1.get(), np.cov(X + W, Y + Z, ddof=ddof)[0, 1], abs_tol=1e-10)


@pytest.mark.parametrize(
    "ddof",
    [pytest.param(ddof, id=f"{ddof=}") for ddof in [0, 1]],
)
def test_sub_cov(ddof: int) -> None:
    c1 = stats.Cov(ddof=ddof)
    c2 = stats.Cov(ddof=ddof)

    X = [random.random() for _ in range(30)]
    Y = [random.random() for _ in range(30)]

    for x, y in zip(X, Y):
        c1.update(x, y)

    for i, (x, y) in enumerate(zip(X, Y)):
        c2.update(x, y)
        if i < len(X) - 2:
            assert math.isclose(
                (c1 - c2).get(), np.cov(X[i + 1 :], Y[i + 1 :], ddof=ddof)[0, 1], abs_tol=1e-10
            )

    # Test inplace subtraction
    X.extend(random.random() for _ in range(3))
    Y.extend(random.random() for _ in range(3))
    for i in range(30, 33):
        c1.update(X[i], Y[i])

    c1 -= c2
    assert math.isclose(c1.get(), np.cov(X[30:33], Y[30:33], ddof=ddof)[0, 1], abs_tol=1e-10)
