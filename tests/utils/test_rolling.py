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


def test_rolling_mean_pickle_preserves_mixed_calls() -> None:
    rolling = utils.Rolling(stats.Mean, window_size=2)
    rolling.update(1.0, 0.25)
    rolling.update(x=3.0, w=0.25)

    restored = pickle.loads(pickle.dumps(rolling))
    restored.update(5.0, w=0.25)

    assert restored.obj.get() == 4.0
    assert list(restored.window) == [((), {"x": 3.0, "w": 0.25}), ((5.0,), {"w": 0.25})]


def test_rolling_mean_subclass_preserves_overrides() -> None:
    class DoubledMean(stats.Mean):
        def update(self, x: float, w: float = 1.0) -> None:
            super().update(x * 2, w)

        def revert(self, x: float, w: float = 1.0) -> None:
            super().revert(x * 2, w)

    rolling = utils.Rolling(DoubledMean, window_size=2)
    for x in (1.0, 3.0, 5.0):
        rolling.update(x)

    assert rolling.obj.get() == 8.0


def test_rolling_mean_uses_current_native_state() -> None:
    rolling = utils.Rolling(stats.Mean, window_size=2)
    rolling.update(1.0)
    rolling.update(3.0)
    extra = stats.Mean()
    extra.update(6.0)
    rolling.obj += extra

    rolling.update(3.0)

    assert rolling.obj.get() == 4.0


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
