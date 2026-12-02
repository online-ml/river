from __future__ import annotations

import collections
import copy
import functools
import importlib
import inspect
import math
import pickle
import random
import statistics
import typing

import numpy as np
import pytest
from scipy import stats as sp_stats

from river import stats, utils

# TODO: there are many "type: ignore" comments in this file due to ill-defined interfaces:
# - .get() may return None
# - .update() accepts an extra "w" parameter for some univariate statistics
# - .update_many() is not part of any base interface
# - .revert() is not part of Bivariate's interface and some subclasses do not implement it


def load_stats() -> typing.Iterator[stats.base.Statistic[typing.Any]]:
    for _, obj in inspect.getmembers(importlib.import_module("river.stats"), inspect.isclass):
        try:
            if inspect.isabstract(obj):
                continue

            if issubclass(obj, stats.Link):
                yield obj(stats.Shift(1), stats.Mean())
                continue

            sig = inspect.signature(obj)
            yield obj(
                **{
                    param.name: param.default if param.default != param.empty else 1
                    for param in sig.parameters.values()
                }
            )
        except ValueError:
            yield obj()


@pytest.mark.parametrize("stat", load_stats(), ids=lambda stat: stat.__class__.__name__)
def test_pickling(stat: stats.base.Statistic) -> None:
    assert isinstance(pickle.loads(pickle.dumps(stat)), stat.__class__)
    assert isinstance(copy.deepcopy(stat), stat.__class__)

    # Check the statistic has a working __str__ and name method
    assert isinstance(str(stat), str)

    if isinstance(stat, stats.base.Univariate):
        assert isinstance(stat.name, str)


@pytest.mark.parametrize("stat", load_stats(), ids=lambda stat: stat.__class__.__name__)
def test_pickling_value(stat: stats.base.Statistic) -> None:
    for i in range(10):
        if isinstance(stat, stats.base.Bivariate):
            stat.update(i, i)
        elif isinstance(stat, stats.base.Univariate):
            stat.update(i)

    assert stat.get() == pickle.loads(pickle.dumps(stat)).get()
    assert stat.get() == copy.deepcopy(stat).get()


@pytest.mark.parametrize("stat", load_stats(), ids=lambda stat: stat.__class__.__name__)
def test_repr_with_no_updates(stat: stats.base.Statistic) -> None:
    assert isinstance(repr(stat), str)
    assert isinstance(str(stat), str)


@pytest.mark.parametrize(
    "stat, func",
    [
        (stats.Kurtosis(bias=True), sp_stats.kurtosis),
        (stats.Kurtosis(bias=False), functools.partial(sp_stats.kurtosis, bias=False)),
        (stats.Mean(), statistics.mean),
        (stats.Skew(bias=True), sp_stats.skew),
        (stats.Skew(bias=False), functools.partial(sp_stats.skew, bias=False)),
        (stats.Var(ddof=0), np.var),
        (stats.Var(), functools.partial(np.var, ddof=1)),
    ],
)
def test_univariate(stat: stats.base.Univariate, func: typing.Callable[..., typing.Any]) -> None:
    X = [random.random() for _ in range(30)]

    for i, x in enumerate(X):
        stat.update(x)
        if i >= 1:
            assert math.isclose(stat.get(), func(X[: i + 1]), abs_tol=1e-10)  # type: ignore[arg-type]


# TODO
# def _weighted_variance(X, W):
#     mean = np.average(X, weights=W)
#     return np.average((W - mean) ** 2, weights=W)


@pytest.mark.parametrize(
    "stat, func",
    [
        (stats.Mean(), lambda x, w: np.average(x, weights=w)),
    ],
)
def test_univariate_frequency_weights(
    stat: stats.base.Univariate, func: typing.Callable[..., typing.Any]
) -> None:
    """See https://en.wikipedia.org/wiki/Weighted_arithmetic_mean."""
    X = [random.random() for _ in range(30)]
    W = [random.randint(1, 5) for _ in range(30)]

    for i, (x, w) in enumerate(zip(X, W)):
        stat.update(x, w)  # type: ignore[call-arg]
        if i >= 1:
            assert math.isclose(stat.get(), func(X[: i + 1], W[: i + 1]), abs_tol=1e-10)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "stat, func",
    [
        (stats.Mean(), lambda x, w: np.average(x, weights=w)),
    ],
)
def test_univariate_reliability_weights(
    stat: stats.base.Univariate, func: typing.Callable[..., typing.Any]
) -> None:
    """See https://en.wikipedia.org/wiki/Weighted_arithmetic_mean."""
    X = [random.random() for _ in range(30)]
    W = [random.random() for _ in range(30)]

    for i, (x, w) in enumerate(zip(X, W)):
        stat.update(x, w)  # type: ignore[call-arg]
        if i >= 1:
            assert math.isclose(stat.get(), func(X[: i + 1], W[: i + 1]), abs_tol=1e-10)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "stat, func",
    [
        (utils.Rolling(stats.Mean, 3), statistics.mean),
        (utils.Rolling(stats.Mean, 10), statistics.mean),
        (utils.Rolling(stats.Var, 3, ddof=0), np.var),
        (utils.Rolling(stats.Var, 10, ddof=0), np.var),
        (
            stats.RollingQuantile(0.0, 10),
            functools.partial(np.quantile, q=0.0, method="linear"),
        ),
        (
            stats.RollingQuantile(0.25, 10),
            functools.partial(np.quantile, q=0.25, method="linear"),
        ),
        (
            stats.RollingQuantile(0.5, 10),
            functools.partial(np.quantile, q=0.5, method="linear"),
        ),
        (
            stats.RollingQuantile(0.75, 10),
            functools.partial(np.quantile, q=0.75, method="linear"),
        ),
        (
            stats.RollingQuantile(1, 10),
            functools.partial(np.quantile, q=1, method="linear"),
        ),
    ],
)
def test_rolling_univariate(
    stat: stats.base.RollingUnivariate, func: typing.Callable[..., typing.Any]
) -> None:
    def tail(iterable: typing.Iterable[typing.Any], n: int) -> collections.deque[typing.Any]:
        return collections.deque(iterable, maxlen=n)

    n = stat.window_size
    X = [random.random() for _ in range(30)]

    for i, x in enumerate(X):
        stat.update(x)
        if i >= 1:
            assert math.isclose(stat.get(), func(tail(X[: i + 1], n)), abs_tol=1e-10)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "stat, func",
    [
        (utils.Rolling(stats.Mean, 3), lambda x, w: np.average(x, weights=w)),
        (utils.Rolling(stats.Mean, 10), lambda x, w: np.average(x, weights=w)),
    ],
)
def test_rolling_univariate_sample_weights(
    stat: stats.base.RollingUnivariate, func: typing.Callable[..., typing.Any]
) -> None:
    def tail(iterable: typing.Iterable[typing.Any], n: int) -> collections.deque[typing.Any]:
        return collections.deque(iterable, maxlen=n)

    n = stat.window_size
    X = [random.random() for _ in range(30)]
    W = [random.randint(1, 5) for _ in range(30)]

    for i, (x, w) in enumerate(zip(X, W)):
        stat.update(x, w)  # type: ignore[call-arg]
        if i >= 1:
            assert math.isclose(
                stat.get(),  # type: ignore[arg-type]
                func(tail(X[: i + 1], n), tail(W[: i + 1], n)),
                abs_tol=1e-10,
            )


@pytest.mark.parametrize(
    "stat, func",
    [
        (utils.Rolling(stats.Mean, 3), lambda x, w: np.average(x, weights=w)),
        (utils.Rolling(stats.Mean, 10), lambda x, w: np.average(x, weights=w)),
    ],
)
def test_rolling_univariate_reliability_weights(
    stat: stats.base.RollingUnivariate, func: typing.Callable[..., typing.Any]
) -> None:
    def tail(iterable: typing.Iterable[typing.Any], n: int) -> collections.deque[typing.Any]:
        return collections.deque(iterable, maxlen=n)

    n = stat.window_size
    X = [random.random() for _ in range(30)]
    W = [random.random() for _ in range(30)]

    for i, (x, w) in enumerate(zip(X, W)):
        stat.update(x, w)  # type: ignore[call-arg]
        if i >= 1:
            assert math.isclose(
                stat.get(),  # type: ignore[arg-type]
                func(tail(X[: i + 1], n), tail(W[: i + 1], n)),
                abs_tol=1e-10,
            )


@pytest.mark.parametrize(
    "stat, func",
    [
        (stats.Cov(), lambda x, y: np.cov(x, y)[0, 1]),
        (stats.PearsonCorr(), lambda x, y: sp_stats.pearsonr(x, y)[0]),
    ],
)
def test_bivariate(stat: stats.base.Bivariate, func: typing.Callable[..., typing.Any]) -> None:
    X = [random.random() for _ in range(30)]
    Y = [random.random() * x for x in X]

    for i, (x, y) in enumerate(zip(X, Y)):
        stat.update(x, y)
        if i >= 1:
            assert math.isclose(stat.get(), func(X[: i + 1], Y[: i + 1]), abs_tol=1e-10)  # type: ignore[arg-type]


def test_pearson_large_variances() -> None:
    corr = stats.PearsonCorr()
    for x in [-1e100, 0.0, 1e100]:
        corr.update(x, x)
    assert corr.get() == pytest.approx(1.0)


@pytest.mark.parametrize(
    "stat_type, reference", [(stats.Skew, sp_stats.skew), (stats.Kurtosis, sp_stats.kurtosis)]
)
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize(
    "values",
    [
        [1e-200, 2e-200, 3e-200, 5e-200, 8e-200, -2e-200],
        [1e200, 2e200, 3e200, 5e200, 8e200, -2e200],
        [0.0, 1.0, 2.0, 5.0, 8e200, -2e200],
    ],
)
def test_standardized_moments_scale_invariance(
    stat_type: type[stats.Skew] | type[stats.Kurtosis],
    reference: typing.Callable[..., typing.Any],
    bias: bool,
    values: list[float],
) -> None:
    stat = stat_type(bias=bias)
    for i, x in enumerate(values, start=1):
        stat.update(x)
        if i >= 4:
            prefix = np.array(values[:i])
            expected = reference(prefix / np.max(np.abs(prefix)), bias=bias)
            assert stat.get() == pytest.approx(expected)
            stat = pickle.loads(pickle.dumps(stat))


def _chi2_stat(x: typing.Sequence[typing.Any], y: typing.Sequence[typing.Any]) -> float:
    # This is a bit slow but correct for testing

    import scipy.stats

    # Get unique values to build contingency table
    x_vals = sorted(set(x))
    y_vals = sorted(set(y))
    if len(x_vals) <= 1 or len(y_vals) <= 1:
        return 0.0

    table = []
    for xv in x_vals:
        row = []
        for yv in y_vals:
            count = sum(1 for xi, yi in zip(x, y) if xi == xv and yi == yv)
            row.append(count)
        table.append(row)

    chi2 = float(scipy.stats.chi2_contingency(table, correction=False)[0])
    return 0.0 if math.isnan(chi2) else chi2


@pytest.mark.parametrize(
    "stat, func",
    [
        (utils.Rolling(stats.PearsonCorr, 3), lambda x, y: sp_stats.pearsonr(x, y)[0]),
        (utils.Rolling(stats.PearsonCorr, 10), lambda x, y: sp_stats.pearsonr(x, y)[0]),
        (utils.Rolling(stats.Cov, 3), lambda x, y: np.cov(x, y)[0, 1]),
        (utils.Rolling(stats.Cov, 10), lambda x, y: np.cov(x, y)[0, 1]),
        (utils.Rolling(stats.ChiSquared, 3), _chi2_stat),
        (utils.Rolling(stats.ChiSquared, 10), _chi2_stat),
    ],
)
def test_rolling_bivariate(stat: typing.Any, func: typing.Callable[..., typing.Any]) -> None:
    # Enough already

    def tail(iterable: typing.Iterable[typing.Any], n: int) -> collections.deque[typing.Any]:
        return collections.deque(iterable, maxlen=n)

    n = stat.window_size
    X = [random.random() for _ in range(30)]
    Y = [random.random() * x for x in X]

    for i, (x, y) in enumerate(zip(X, Y)):
        stat.update(x, y)
        if i >= 1:
            x_tail = tail(X[: i + 1], n)
            y_tail = tail(Y[: i + 1], n)
            assert math.isclose(stat.get(), func(x_tail, y_tail), abs_tol=1e-10)


@pytest.mark.parametrize(
    "stat",
    filter(
        lambda stat: (
            hasattr(stat, "update_many") and issubclass(stat.__class__, stats.base.Univariate)
        ),
        load_stats(),
    ),
    ids=lambda stat: stat.__class__.__name__,
)
def test_update_many_univariate(stat: stats.base.Univariate) -> None:
    batch_stat = stat.clone()

    for _ in range(5):
        X = np.random.random(10)
        batch_stat.update_many(X)  # type: ignore[attr-defined]
        for x in X:
            stat.update(x)

    assert math.isclose(batch_stat.get(), stat.get())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "stat",
    filter(
        lambda stat: (
            hasattr(stat, "update_many") and issubclass(stat.__class__, stats.base.Bivariate)
        ),
        load_stats(),
    ),
    ids=lambda stat: stat.__class__.__name__,
)
def test_update_many_bivariate(stat: stats.base.Bivariate) -> None:
    batch_stat = stat.clone()

    for _ in range(5):
        X = np.random.random(10)
        Y = np.random.random(10)
        batch_stat.update_many(X, Y)  # type: ignore[attr-defined]
        for x, y in zip(X, Y):
            stat.update(x, y)

    assert math.isclose(batch_stat.get(), stat.get())  # type: ignore[arg-type]
