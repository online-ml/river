from __future__ import annotations

import copy
import datetime as dt
import pickle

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


@pytest.mark.parametrize("legacy_pickle", [False, True])
def test_time_rolling_pickle_preserves_tied_timestamps(legacy_pickle: bool) -> None:
    t = dt.datetime(2026, 1, 1)
    period = dt.timedelta(seconds=10)
    rolling = utils.TimeRolling(RevertLog, period=period)
    rolling.update("first", weight=1, t=t)
    rolling.update("second", weight=2, t=t)
    if legacy_pickle:
        del rolling._heap, rolling._sequence
        rolling.__dict__.update(
            _timestamps=[t, t],
            _datum=[(("second",), {"weight": 2}), (("first",), {"weight": 1})],
        )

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
