from __future__ import annotations

import collections
import typing
from collections.abc import Sequence

from river import metrics, time_series
from river.base.typing import FeatureName, Sample

_FeatureKey = typing.TypeVar("_FeatureKey", bound=FeatureName)
_FeatureValue = typing.TypeVar("_FeatureValue")
_Features = typing.TypeVar("_Features", contravariant=True)

__all__ = ["evaluate", "iter_evaluate"]


_Series: typing.TypeAlias = typing.Iterable[
    Sample[dict[_FeatureKey, _FeatureValue], float] | tuple[None, float]
]
_Horizon: typing.TypeAlias = tuple[
    dict[_FeatureKey, _FeatureValue] | None,
    float,
    collections.deque[dict[_FeatureKey, _FeatureValue] | None],
    collections.deque[float],
]


class _Forecaster(typing.Protocol[_Features]):
    def learn_one(self, y: float, x: _Features | None = None) -> None: ...

    def forecast(
        self, horizon: int, xs: Sequence[_Features | None] | None = None
    ) -> list[float]: ...


def _iter_with_horizon(
    dataset: _Series[_FeatureKey, _FeatureValue], horizon: int
) -> typing.Iterator[_Horizon[_FeatureKey, _FeatureValue]]:
    """

    Examples
    --------
    >>> from river import datasets
    >>> from river.evaluate.forecasting import _iter_with_horizon

    >>> dataset = datasets.AirlinePassengers()

    >>> for x, y, x_horizon, y_horizon in _iter_with_horizon(dataset.take(8), horizon=3):
    ...     print(x['month'].strftime('%Y-%m-%d'), y)
    ...     print([x['month'].strftime('%Y-%m-%d') for x in x_horizon])
    ...     print(list(y_horizon))
    ...     print('---')
    1949-01-01 112
    ['1949-02-01', '1949-03-01', '1949-04-01']
    [118, 132, 129]
    ---
    1949-02-01 118
    ['1949-03-01', '1949-04-01', '1949-05-01']
    [132, 129, 121]
    ---
    1949-03-01 132
    ['1949-04-01', '1949-05-01', '1949-06-01']
    [129, 121, 135]
    ---
    1949-04-01 129
    ['1949-05-01', '1949-06-01', '1949-07-01']
    [121, 135, 148]
    ---
    1949-05-01 121
    ['1949-06-01', '1949-07-01', '1949-08-01']
    [135, 148, 148]
    ---

    """
    x_horizon: collections.deque[dict[_FeatureKey, _FeatureValue] | None] = collections.deque(
        maxlen=horizon
    )
    y_horizon: collections.deque[float] = collections.deque(maxlen=horizon)

    stream = iter(dataset)

    for _ in range(horizon):
        x, y = next(stream)
        x_horizon.append(x)
        y_horizon.append(y)

    for x, y in stream:
        x_now = x_horizon.popleft()
        y_now = y_horizon.popleft()
        x_horizon.append(x)
        y_horizon.append(y)
        yield x_now, y_now, x_horizon, y_horizon


def iter_evaluate(
    dataset: _Series[_FeatureKey, _FeatureValue],
    model: _Forecaster[dict[_FeatureKey, _FeatureValue]],
    metric: metrics.base.RegressionMetric,
    horizon: int,
    agg_func: typing.Callable[[list[float]], float] | None = None,
) -> typing.Iterator[
    tuple[dict[_FeatureKey, _FeatureValue] | None, float, list[float], time_series.HorizonMetric]
]:
    """Evaluate the performance of a forecaster on a time series dataset and yields results.

    This does exactly the same as `evaluate.progressive_val_score`. The only difference is that
    this function returns an iterator, yielding results at every step. This can be useful if you
    want to have control over what you do with the results. For instance, you might want to plot
    the results.

    Parameters
    ----------
    dataset
        A sequential time series.
    model
        A forecaster.
    metric
        A regression metric.
    horizon
    agg_func
    """
    horizon_metric = (
        time_series.HorizonAggMetric(metric, agg_func)
        if agg_func
        else time_series.HorizonMetric(metric)
    )
    steps = _iter_with_horizon(dataset, horizon)

    for _ in range(horizon):
        x, y, x_horizon, y_horizon = next(steps)
        model.learn_one(y=y, x=x)

    for x, y, x_horizon, y_horizon in steps:
        y_pred = model.forecast(horizon, xs=x_horizon)
        horizon_metric.update(y_horizon, y_pred)
        model.learn_one(y=y, x=x)
        yield x, y, y_pred, horizon_metric


def evaluate(
    dataset: _Series[_FeatureKey, _FeatureValue],
    model: _Forecaster[dict[_FeatureKey, _FeatureValue]],
    metric: metrics.base.RegressionMetric,
    horizon: int,
    agg_func: typing.Callable[[list[float]], float] | None = None,
) -> time_series.HorizonMetric:
    """Evaluate the performance of a forecaster on a time series dataset.

    To understand why this method is useful, it's important to understand the difference between
    nowcasting and forecasting. Nowcasting is about predicting a value at the next time step. This
    can be seen as a special case of regression, where the value to predict is the value at the
    next time step. In this case, the `evaluate.progressive_val_score` function may be used to
    evaluate a model via progressive validation.

    Forecasting models can also be evaluated via progressive validation. This is the purpose of
    this function. At each time step `t`, the forecaster is asked to predict the values at `t + 1`,
    `t + 2`, ..., `t + horizon`. The performance at each time step is measured and returned.

    Parameters
    ----------
    dataset
        A sequential time series.
    model
        A forecaster.
    metric
        A regression metric.
    horizon
    agg_func
    """
    horizon_metric = None
    steps = iter_evaluate(dataset, model, metric, horizon, agg_func)
    for *_, horizon_metric in steps:
        pass

    assert horizon_metric is not None
    return horizon_metric
