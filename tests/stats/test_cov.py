from __future__ import annotations

import math

import numpy as np
import pytest

from river import stats, utils
from river.__version__ import __version__


def check_cov(cov: stats.Cov, observations: list[tuple[float, float, float]]) -> None:
    weight = math.fsum(w for _, _, w in observations)
    assert cov.n == weight
    if weight:
        mean_x = math.fsum(w * x for x, _, w in observations) / weight
        mean_y = math.fsum(w * y for _, y, w in observations) / weight
    else:
        mean_x = mean_y = 0.0

    assert cov.mean_x.get() == pytest.approx(mean_x)
    assert cov.mean_y.get() == pytest.approx(mean_y)
    expected = 0.0
    if weight > cov.ddof:
        cross_products = math.fsum(w * (x - mean_x) * (y - mean_y) for x, y, w in observations)
        expected = cross_products / (weight - cov.ddof)
    assert cov.get() == pytest.approx(expected)


@pytest.mark.parametrize("ddof", [0, 1, 2])
@pytest.mark.parametrize(
    "weights", [(1.0, 1.0, 1.0, 1.0), (0.5, 0.75, 1.5, 2.0), (0.1, 0.2, 0.3, 0.4)]
)
@pytest.mark.parametrize("removal_order", [(0, 1, 2, 3), (3, 2, 1, 0), (1, 3, 0, 2)])
def test_update_revert(
    ddof: int, weights: tuple[float, ...], removal_order: tuple[int, ...]
) -> None:
    observations = list(zip([0.0, 2.0, 4.0, -2.0], [2.0, -1.0, 4.0, 3.0], weights))
    cov = stats.Cov(ddof)
    active = {}

    for index, observation in enumerate(observations):
        cov.update(*observation)
        active[index] = observation
        check_cov(cov, list(active.values()))

    for index in removal_order:
        observation = active.pop(index)
        cov.revert(*observation)
        check_cov(cov, list(active.values()))
        cov.update(*observation)
        check_cov(cov, [*active.values(), observation])
        cov.revert(*observation)
        check_cov(cov, list(active.values()))


@pytest.mark.parametrize("ddof", [0, 1, 2])
def test_merge_and_batch(ddof: int) -> None:
    observations = [(0.0, 2.0, 1.0), (2.0, -1.0, 1.0), (4.0, 4.0, 1.0)]
    left = stats.Cov(ddof)
    left.update(*observations[0])
    left.update(*observations[1])
    right = stats.Cov(ddof)
    right.update(*observations[2])
    merged = left + right
    check_cov(merged, observations)
    check_cov(merged - right, observations[:2])
    check_cov((merged - right) + right, observations)

    batch = stats.Cov(ddof)
    batch.update_many(np.array([0.0, 2.0]), np.array([2.0, -1.0]))
    check_cov(batch, observations[:2])
    batch.update(*observations[2])
    check_cov(batch, observations)


def test_rolling_fractional_weights() -> None:
    rolling = utils.Rolling(stats.Cov, window_size=2)
    for x in [0.0, 1.0, 3.0]:
        rolling.update(x, x, w=1.5)
    check_cov(rolling.obj, [(1.0, 1.0, 1.5), (3.0, 3.0, 1.5)])


def test_large_weights() -> None:
    cov = stats.Cov()
    cov.update(0.0, 0.0, w=1e308)
    cov.update(4.0, 4.0, w=5e307)
    assert cov.get() == pytest.approx(32 / 9)
    cov.revert(4.0, 4.0, w=5e307)
    assert cov.get() == pytest.approx(0.0)

    other = stats.Cov()
    other.update(4.0, 4.0, w=5e307)
    assert (cov + other).get() == pytest.approx(32 / 9)
    assert (cov + other - other).get() == pytest.approx(0.0)


def test_restore_legacy_covariance() -> None:
    cov = stats.Cov()
    cov.__setstate__(
        {
            "_river_version": __version__,
            "ddof": 1,
            "mean_x": stats.Mean._from_state(3.0, 2.0),
            "mean_y": stats.Mean._from_state(3.0, 2.0),
            "cov": 4.0,
        }
    )
    assert cov.get() == pytest.approx(4.0)
    cov.revert(4.0, 4.0)
    check_cov(cov, [(0.0, 0.0, 1.0), (2.0, 2.0, 1.0)])
