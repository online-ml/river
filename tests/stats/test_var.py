from __future__ import annotations

import math
import random

import pytest

from river import stats


def test_weighted_variance_with_close_numbers() -> None:
    """
    Origin of this test: https://github.com/online-ml/river/issues/732.

    This test would fail if Var were implemented with a numerically unstable algorithm.
    """
    D = [
        (99.99999978143265, 6),
        (99.99999989071631, 8),
        (99.99999994535816, 6),
        (99.99999997267908, 9),
        (99.99999998633952, 10),
        (99.99999999316977, 3),
        (99.99999999829245, 5),
        (99.99999999957309, 9),
    ]

    var = stats.Var()

    for x, w in D:
        var.update(x, w)

    assert var.get() > 0 and math.isclose(var.get(), 4.648047194845607e-15)


def test_revert() -> None:
    for _ in range(5):
        X = [random.random() for _ in range(20)]

        v1 = stats.Var()
        v2 = stats.Var()

        for x in X[:10]:
            v1.update(x)
            v2.update(x)

        for x in X[10:]:
            v2.update(x)
        for x in X[10:]:
            v2.revert(x)

        assert math.isclose(v1.get(), v2.get())


@pytest.mark.parametrize("ddof", [0, 1, 2])
@pytest.mark.parametrize("weights", [(1.0, 1.0, 1.0, 1.0), (0.1, 0.2, 0.3, 0.4)])
@pytest.mark.parametrize("order", [(0, 1, 2, 3), (3, 2, 1, 0), (1, 3, 0, 2)])
def test_weighted_update_revert(
    ddof: int, weights: tuple[float, ...], order: tuple[int, ...]
) -> None:
    var = stats.Var(ddof)
    active: dict[int, tuple[float, float]] = {}

    def check() -> None:
        weight = math.fsum(w for _, w in active.values())
        mean = math.fsum(x * w for x, w in active.values()) / weight if weight else 0.0
        expected = (
            math.fsum(w * (x - mean) ** 2 for x, w in active.values()) / (weight - ddof)
            if weight > ddof
            else 0.0
        )
        assert var.n == weight
        assert var.mean.get() == pytest.approx(mean)
        assert var.get() == pytest.approx(expected)

    for i, observation in enumerate(zip([0.0, 2.0, 4.0, -2.0], weights)):
        active[i] = observation
        var.update(*observation)
        check()

    for i in order:
        observation = active.pop(i)
        var.revert(*observation)
        check()
        var.update(*observation)
        active[i] = observation
        check()
        var.revert(*active.pop(i))
        check()


def test_large_weights() -> None:
    left = stats.Var()
    left.update(0.0, w=1e308)
    right = stats.Var()
    right.update(4.0, w=5e307)

    merged = left + right
    assert merged.get() == pytest.approx(32 / 9)
    assert (merged - right).get() == pytest.approx(0.0)

    left.update(4.0, w=5e307)
    assert left.get() == pytest.approx(32 / 9)
    left.revert(4.0, w=5e307)
    assert left.get() == pytest.approx(0.0)
