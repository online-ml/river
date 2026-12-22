from __future__ import annotations

import copy
import datetime as dt
import math
import pickle
import random
from collections.abc import Iterable
from typing import Any

import pytest

from river import proba, stats, utils


def test_with_counter() -> None:
    """
    Example
    -------
    >>> from river import utils
    >>> import collections
    >>> collections.Counter.revert = collections.Counter.subtract

    >>> counter = utils.Rolling(collections.Counter, window_size=3)

    >>> for i in range(5):
    ...     counter.update([i])

    >>> counter
    Counter({2: 1, 3: 1, 4: 1, 0: 0, 1: 0})

    >>> counter.most_common(3)
    [(2, 1), (3, 1), (4, 1)]

    >>> counter[4]
    1

    """


def test_rolling_with_not_rollable() -> None:
    with pytest.raises(ValueError):
        utils.Rolling(stats.Quantile, window_size=10)  # type: ignore[type-var]


def test_time_rolling_with_not_rollable() -> None:
    with pytest.raises(ValueError):
        utils.TimeRolling(stats.Quantile, period=dt.timedelta(seconds=10))  # type: ignore[type-var]


def test_rolling_forwards_kwargs_to_class() -> None:
    rvar = utils.Rolling(stats.Var, window_size=3, ddof=0)
    for x in [1, 2, 3]:
        rvar.update(x)
    assert rvar.get() == pytest.approx(2 / 3)  # type: ignore[operator]


def test_rolling_deepcopy_preserves_window() -> None:
    original = utils.Rolling(stats.Mean, window_size=2)
    original.update(1)
    original.update(3)

    copied = copy.deepcopy(original)
    copied.update(5)

    assert type(copied) is utils.Rolling
    assert copied.obj.get() == 4.0
    assert original.obj.get() == 2.0


def test_time_rolling_deepcopy_preserves_window() -> None:
    period = dt.timedelta(days=1)
    t = dt.datetime(2026, 1, 1)
    original = utils.TimeRolling(stats.Mean, period=period)
    original.update(1, t=t)

    copied = copy.deepcopy(original)
    copied.update(5, t=t + period)

    assert type(copied) is utils.TimeRolling
    assert copied.obj.get() == 5.0
    assert original.obj.get() == 1.0


class RevertLog:
    def __init__(self) -> None:
        self.reverted: list[tuple[str, int]] = []

    def update(self, x: str, *, weight: int) -> None:
        pass

    def revert(self, x: str, *, weight: int) -> None:
        self.reverted.append((x, weight))


def test_time_rolling_expires_late_events_and_ties_in_order() -> None:
    t = dt.datetime(2026, 1, 1)
    period = dt.timedelta(seconds=10)
    rolling = utils.TimeRolling(RevertLog, period=period)
    rolling.update("first", weight=1, t=t)
    rolling.update("late", weight=2, t=t - period)
    rolling.update("tie", weight=3, t=t)
    assert rolling.obj.reverted == []

    rolling.update("advance", weight=4, t=t + period)
    assert rolling.obj.reverted == [("late", 2), ("tie", 3), ("first", 1)]


def test_time_rolling_pickle_preserves_tied_timestamps() -> None:
    t = dt.datetime(2026, 1, 1)
    period = dt.timedelta(seconds=10)
    rolling = utils.TimeRolling(RevertLog, period=period)
    rolling.update("first", weight=1, t=t)
    rolling.update("second", weight=2, t=t)
    restored = pickle.loads(pickle.dumps(rolling))
    restored.update("third", weight=3, t=t)
    restored.update("advance", weight=4, t=t + period)
    assert restored.obj.reverted == [("third", 3), ("second", 2), ("first", 1)]


def test_rolling_instance_is_deprecated() -> None:
    with pytest.warns(DeprecationWarning, match="deprecated"):
        utils.Rolling(stats.Mean(), window_size=3)


def test_time_rolling_instance_is_deprecated() -> None:
    with pytest.warns(DeprecationWarning, match="deprecated"):
        utils.TimeRolling(stats.Mean(), period=dt.timedelta(seconds=10))


def test_rolling_rejects_kwargs_alongside_instance() -> None:
    with pytest.raises(TypeError, match="instance"):
        utils.Rolling(stats.Var(), window_size=3, ddof=0)  # type: ignore[call-overload]


def test_issue_1343() -> None:
    """See https://github.com/online-ml/river/issues/1343."""
    rmean = utils.TimeRolling(proba.MultivariateGaussian, period=dt.timedelta(microseconds=1))
    t = dt.datetime.now()
    rmean.update({"a": 0}, t=t)
    rmean.update({"a": 1}, t=t)


def _window_samples(
    entries: Iterable[tuple[tuple[Any, ...], dict[str, Any]]],
) -> list[tuple[float, float]]:
    samples = []
    for args, kwargs in entries:
        weight = kwargs["w"] if "w" in kwargs else (args[1] if len(args) > 1 else 1.0)
        samples.append((args[0], weight))
    return samples


def _batch_variance(samples: list[tuple[float, float]], ddof: int) -> float:
    total = math.fsum(w for _, w in samples)
    if total <= ddof:
        return 0.0
    mean = math.fsum(x * w for x, w in samples) / total
    return math.fsum(w * (x - mean) ** 2 for x, w in samples) / (total - ddof)


def _assert_rolling_variance(
    rolling: Any, samples: list[tuple[float, float]], ddof: int, sem: bool
) -> None:
    total = math.fsum(w for _, w in samples)
    expected: float | None = _batch_variance(samples, ddof)
    if sem:
        if total <= ddof:
            expected = None if total == 0 else 0.0
        else:
            expected = math.sqrt(expected / total) if expected is not None else None
    result = rolling.get()
    if expected is None:
        assert result is None
        return
    spread = max(abs(x) for x, _ in samples)
    tolerance = (1e-6 * spread) ** 2
    if sem:
        tolerance = 1e-6 * spread
    assert result == pytest.approx(expected, rel=1e-6, abs=max(tolerance, 1e-300))  # type: ignore[operator]


@pytest.mark.parametrize("history", [[5, 5, 5, -1, -1], [4294967301] * 5])
def test_rolling_var_issue_2142(history: list[int]) -> None:
    """See https://github.com/online-ml/river/issues/2142."""
    large = [4294967301, 4294967301, 4294967301, 4294967295, 4294967295] * 2
    rolling = utils.Rolling(stats.Var, window_size=5, ddof=0)
    for x in history + large:
        rolling.update(float(x))
    assert rolling.get() == pytest.approx(8.64)  # type: ignore[operator]


@pytest.mark.parametrize("cls", [stats.Var, stats.SEM])
@pytest.mark.parametrize("ddof", [0, 1, 2])
@pytest.mark.parametrize("window_size", [1, 2, 5, 20])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize(
    "mode", ["issue", "drop", "constant", "constant_offset", "normal", "zeros"]
)
def test_rolling_var_matches_batch(
    cls: type[stats.Var], ddof: int, window_size: int, weighted: bool, mode: str
) -> None:
    rng = random.Random(0)
    rolling = utils.Rolling(cls, window_size=window_size, ddof=ddof)
    for i in range(window_size * 8):
        if mode == "issue":
            x = [5.0, -1.0][i % 2] if i < window_size else 4294967296.0 + [5, 5, -1, -1][i % 4]
        elif mode == "drop":
            x = 1e9 + rng.gauss(0, 2) if i < 2 * window_size else rng.gauss(0, 2)
        elif mode == "constant":
            x = 3.0
        elif mode == "constant_offset":
            x = 1e12
        elif mode == "zeros":
            x = 0.0
        else:
            x = rng.gauss(0, 1)
        weight = rng.choice([0.1, 0.5, 1.0, 2.5]) if weighted else 1.0
        rolling.update(float(x), w=weight)
        samples = _window_samples(rolling.window)
        _assert_rolling_variance(rolling, samples, ddof, cls is stats.SEM)


@pytest.mark.parametrize("cls", [stats.Var, stats.SEM])
@pytest.mark.parametrize("ddof", [0, 1])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("mode", ["issue", "drop", "constant", "normal"])
def test_time_rolling_var_matches_batch(
    cls: type[stats.Var], ddof: int, weighted: bool, mode: str
) -> None:
    rng = random.Random(1)
    period = dt.timedelta(seconds=5)
    start = dt.datetime(2026, 1, 1)
    rolling = utils.TimeRolling(cls, period=period, ddof=ddof)
    clock = 0.0
    for i in range(60):
        if mode == "issue":
            x = [5.0, -1.0][i % 2] if i < 5 else 4294967296.0 + [5, 5, -1, -1][i % 4]
        elif mode == "drop":
            x = 1e9 + rng.gauss(0, 2) if i < 10 else rng.gauss(0, 2)
        elif mode == "constant":
            x = 3.0
        else:
            x = rng.gauss(0, 1)
        weight = rng.choice([0.1, 0.5, 1.0, 2.5]) if weighted else 1.0
        clock += rng.choice([0.0, 1.0, 1.0, 2.0])
        rolling.update(float(x), w=weight, t=start + dt.timedelta(seconds=clock))
        samples = _window_samples((args, kwargs) for _, _, args, kwargs in rolling._heap)
        if samples:
            _assert_rolling_variance(rolling, samples, ddof, cls is stats.SEM)
