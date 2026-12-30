from __future__ import annotations

import operator
import statistics
import typing
from collections import deque
from collections.abc import Sequence
from typing import Any, cast

from river import time_series

__all__ = ["HoltWinters"]


class Component(deque[float]): ...


class AdditiveLevel(Component):
    def __init__(self, alpha: float) -> None:
        super().__init__([], maxlen=2)
        self.alpha = alpha

    def __reduce__(self) -> Any:
        return self.__class__, (self.alpha,), None, iter(self)

    def update(
        self, y: float, trend: Trend | None, season: AdditiveSeason | MultiplicativeSeason | None
    ) -> None:
        self.append(
            self.alpha * (y - (season[-season.seasonality] if season else 0))
            + (1 - self.alpha) * (self[-1] + (trend[-1] if trend else 0))
        )


class MultiplicativeLevel(Component):
    def __init__(self, alpha: float) -> None:
        super().__init__([], maxlen=2)
        self.alpha = alpha

    def __reduce__(self) -> Any:
        return self.__class__, (self.alpha,), None, iter(self)

    def update(
        self, y: float, trend: Trend | None, season: AdditiveSeason | MultiplicativeSeason | None
    ) -> None:
        self.append(
            self.alpha * (y / (season[-season.seasonality] if season else 1))
            + (1 - self.alpha) * (self[-1] + (trend[-1] if trend else 0))
        )


class Trend(Component):
    def __init__(self, beta: float) -> None:
        super().__init__([], maxlen=2)
        self.beta = beta

    def __reduce__(self) -> Any:
        return self.__class__, (self.beta,), None, iter(self)

    def update(self, y: float, level: Component) -> None:
        self.append(self.beta * (level[-1] - level[-2]) + (1 - self.beta) * self[-1])


class AdditiveSeason(Component):
    def __init__(self, gamma: float, seasonality: int) -> None:
        super().__init__([], maxlen=seasonality + 1)
        self.gamma = gamma
        self.seasonality = seasonality

    def __reduce__(self) -> Any:
        return self.__class__, (self.gamma, self.seasonality), None, iter(self)

    def update(self, y: float, level: Component, trend: Trend) -> None:
        self.append(
            self.gamma * (y - level[-2] - trend[-2]) + (1 - self.gamma) * self[-self.seasonality]
        )


class MultiplicativeSeason(Component):
    def __init__(self, gamma: float, seasonality: int) -> None:
        super().__init__([], maxlen=seasonality + 1)
        self.gamma = gamma
        self.seasonality = seasonality

    def __reduce__(self) -> Any:
        return self.__class__, (self.gamma, self.seasonality), None, iter(self)

    def update(self, y: float, level: Component, trend: Trend) -> None:
        self.append(
            self.gamma * y / (level[-2] + trend[-2]) + (1 - self.gamma) * self[-self.seasonality]
        )


class HoltWinters(time_series.base.Forecaster[object]):
    r"""Holt-Winters forecaster.

    This is a standard implementation of the Holt-Winters forecasting method. Certain
    parametrisations result in special cases, such as simple exponential smoothing.

    Optimal parameters and initialisation values can be determined in a batch setting. However, in
    an online setting, it is necessary to wait and observe enough values. The first
    `k = max(2, seasonality)` values are indeed used to initialize the components.

    **Level initialization**

    $$l = \frac{1}{k} \sum_{i=1}{k} y_i$$

    **Trend initialization**

    $$t = \frac{1}{k - 1} \sum_{i=2}{k} y_i - y_{i-1}$$

    **Trend initialization**

    $$s_i = \frac{y_i}{k}$$

    Parameters
    ----------
    alpha
        Smoothing parameter for the level.
    beta
        Smoothing parameter for the trend.
    gamma
        Smoothing parameter for the seasonality.
    seasonality
        The number of periods in a season. For instance, this should be 4 for quarterly data,
        and 12 for yearly data.
    multiplicative
        Whether or not to use a multiplicative formulation.

    Examples
    --------
    >>> from river import datasets
    >>> from river import evaluate
    >>> from river import metrics
    >>> from river import time_series

    >>> dataset = datasets.AirlinePassengers()

    >>> model = time_series.HoltWinters(
    ...     alpha=0.3,
    ...     beta=0.1,
    ...     gamma=0.6,
    ...     seasonality=12,
    ...     multiplicative=True
    ... )

    >>> metric = metrics.MAE()

    >>> evaluate.evaluate(
    ...     dataset,
    ...     model,
    ...     metric,
    ...     horizon=12
    ... )
    +1  MAE: 25.899087
    +2  MAE: 26.26131
    +3  MAE: 25.735903
    +4  MAE: 25.625678
    +5  MAE: 26.093842
    +6  MAE: 26.90249
    +7  MAE: 28.634398
    +8  MAE: 29.284769
    +9  MAE: 31.018351
    +10 MAE: 32.252349
    +11 MAE: 33.518946
    +12 MAE: 33.975057

    References
    ----------
    [^1]: [Exponential smoothing — Wikipedia](https://en.wikipedia.org/wiki/Exponential_smoothing)
    [^2]: [Exponential smoothing — Forecasting: Principles and Practice](https://otexts.com/fpp2/expsmooth.html)
    [^3]: [What is Exponential Smoothing? — Engineering statistics handbook](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc43.htm)

    """

    @classmethod
    def _unit_test_params(cls) -> typing.Iterator[dict[str, typing.Any]]:
        yield {"alpha": 0.4}
        yield {"alpha": 0.4, "beta": 0.2}
        for multiplicative in (False, True):
            yield {
                "alpha": 0.4,
                "beta": 0.2,
                "gamma": 0.2,
                "seasonality": 2,
                "multiplicative": multiplicative,
            }

    def __init__(
        self,
        alpha: float,
        beta: float | None = None,
        gamma: float | None = None,
        seasonality: int = 0,
        multiplicative: bool = False,
    ) -> None:
        if seasonality and gamma is None:
            raise ValueError("gamma must be set if seasonality is set")

        if gamma and beta is None:
            raise ValueError("beta must be set if gamma is set")

        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.seasonality = seasonality
        self.multiplicative = multiplicative
        self.level = MultiplicativeLevel(alpha) if multiplicative else AdditiveLevel(alpha)
        self.trend = Trend(beta) if beta else None
        self.season = (
            (
                MultiplicativeSeason(gamma, seasonality)
                if multiplicative
                else AdditiveSeason(gamma, seasonality)
            )
            if seasonality and gamma is not None
            else None
        )
        self._first_values: list[float] = []
        self._initialized = False

    def learn_one(self, y: float, x: object = None) -> None:
        if self._initialized:
            level, trend, season = self.level, self.trend, self.season
            level.update(y, trend, season)
            if trend is not None:
                trend.update(y, level)
            if season is not None:
                season.update(y, level, cast(Trend, trend))
            return

        self._first_values.append(y)
        if len(self._first_values) < max(2, self.seasonality):
            return

        # The components can be initialized now that enough values have been observed
        self.level.append(statistics.mean(self._first_values))
        diffs = [b - a for a, b in zip(self._first_values[:-1], self._first_values[1:])]
        if self.trend is not None:
            self.trend.append(statistics.mean(diffs))
        if self.season is not None:
            if self.multiplicative:
                self.season.extend([y / self.level[-1] for y in self._first_values])
            else:
                self.season.extend([y - self.level[-1] for y in self._first_values])

        self._initialized = True

    def forecast(self, horizon: int, xs: Sequence[object] | None = None) -> list[float]:
        op = operator.mul if self.multiplicative else operator.add
        return [
            op(
                self.level[-1] + ((h + 1) * self.trend[-1] if self.trend else 0),
                (
                    self.season[-self.seasonality + h % self.seasonality]
                    if self.season
                    else (1 if self.multiplicative else 0)
                ),
            )
            for h in range(horizon)
        ]
