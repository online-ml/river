from __future__ import annotations

from collections.abc import Sequence

import pytest

from river import datasets, evaluate, metrics, stats, time_series


class MeanForecaster(time_series.base.Forecaster):
    def __init__(self):
        self.mean = stats.Mean()

    def learn_one(self, y, x=None):
        self.mean.update(y)

    def forecast(self, horizon, xs=None):
        return [self.mean.get()] * horizon


def test_forecasts_at_each_step():
    dataset = datasets.AirlinePassengers()
    model = MeanForecaster()
    metric = metrics.MAE()
    horizon = 12

    steps = evaluate.iter_evaluate(dataset=dataset, model=model, metric=metric, horizon=horizon)

    _, _, y_pred, _ = next(steps)
    assert y_pred == [pytest.approx(126.66666666666667)] * horizon
    _, _, y_pred, _ = next(steps)
    assert y_pred == [pytest.approx(125.76923076923077)] * horizon
    _, _, y_pred, _ = next(steps)
    assert y_pred == [pytest.approx(125.78571428571429)] * horizon
    _, _, y_pred, _ = next(steps)
    assert y_pred == [pytest.approx(126.8)] * horizon

    n_steps = sum(
        1
        for _ in evaluate.iter_evaluate(
            dataset=dataset, model=model, metric=metric, horizon=horizon
        )
    )
    assert n_steps == dataset.n_samples - 2 * horizon


def test_time_series_evaluate_deprecated():
    dataset = datasets.AirlinePassengers().take(20)
    model = MeanForecaster()
    metric = metrics.MAE()

    with pytest.warns(DeprecationWarning, match="time_series.evaluate"):
        time_series.evaluate(dataset=dataset, model=model, metric=metric, horizon=4)


def test_forecaster_with_typed_features() -> None:
    class Forecaster(time_series.base.Forecaster[dict[str, float]]):
        def learn_one(self, y: float, x: dict[str, float] | None = None) -> None:
            pass

        def forecast(
            self, horizon: int, xs: Sequence[dict[str, float] | None] | None = None
        ) -> list[float]:
            assert xs is not None
            return [x["value"] for x in xs if x is not None]

    dataset: list[tuple[dict[str, float], float]] = [({"value": float(i)}, i) for i in range(4)]
    steps = evaluate.iter_evaluate(dataset, Forecaster(), metrics.MAE(), horizon=1)

    assert [(x, y, prediction) for x, y, prediction, _ in steps] == [
        ({"value": 1.0}, 1, [2.0]),
        ({"value": 2.0}, 2, [3.0]),
    ]
