from __future__ import annotations

import copy
import typing

import pytest

from river._river_rust import stats

OBSERVATIONS = [(value,) for value in (1.0, 4.0, 2.0, 7.0, 3.0, 9.0)]
WEIGHTED = [(value, i + 0.5) for i, (value,) in enumerate(OBSERVATIONS)]
SCORES = [(i % 2, value / 10.0) for i, (value,) in enumerate(OBSERVATIONS)]


@pytest.mark.parametrize("copy_stat", [copy.copy, copy.deepcopy])
@pytest.mark.parametrize(
    ("factory", "parameters", "rows"),
    [
        (stats.RsMean, (), WEIGHTED),
        (stats.RsQuantile, (0.5,), OBSERVATIONS),
        (stats.RsEWMean, (0.25,), OBSERVATIONS),
        (stats.RsEWVar, (0.25,), OBSERVATIONS),
        (stats.RsGaussian, (), WEIGHTED),
        (stats.RsIQR, (0.25, 0.75), OBSERVATIONS),
        (stats.RsKurtosis, (False,), OBSERVATIONS),
        (stats.RsPeakToPeak, (), OBSERVATIONS),
        (stats.RsSkew, (False,), OBSERVATIONS),
        (stats.RsRollingQuantile, (0.5, 3), OBSERVATIONS),
        (stats.RsRollingIQR, (0.25, 0.75, 3), OBSERVATIONS),
        (stats.RsROCAUC, (), [(bool(label), score, 1.0) for label, score in SCORES]),
        (stats.RsRollingPRAUC, (1, 3), SCORES),
    ],
)
def test_copy_preserves_native_state(
    copy_stat: typing.Callable,
    factory: typing.Callable,
    parameters: tuple[typing.Any, ...],
    rows: list[tuple[float, ...]],
) -> None:
    original = factory(*parameters)
    for row in rows[:-1]:
        original.update(*row)
    original_state = original.__getstate__()

    cloned = copy_stat(original)

    assert type(cloned) is type(original)
    assert cloned is not original
    assert cloned.__getstate__() == original_state

    cloned.update(*rows[-1])
    assert original.__getstate__() == original_state
    original.update(*rows[-1])
    assert cloned.__getstate__() == original.__getstate__()
