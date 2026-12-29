from __future__ import annotations

import datetime as dt
import statistics
import time
import typing

from river import base, datasets, evaluate, metrics
from river.base.typing import FeatureName, Sample, SampleWithKwargs

from .progressive_validation import _Checkpoint

if typing.TYPE_CHECKING:
    from .forecasting import _Forecaster

_TrackDataset: typing.TypeAlias = datasets.base.Dataset[
    Sample[dict[FeatureName, typing.Any], object]
    | SampleWithKwargs[dict[FeatureName, typing.Any], object, typing.Any]
]


class Track:
    """A track evaluate a model's performance.

    The following metrics are recorded:

    - Time, which should be interpreted with wisdom. Indeed time can depend on the architecture
        and local resource situations. Comparison via FLOPS should be preferred.
    - The model's memory footprint.
    - The model's predictive performance on the track's dataset.

    Parameters
    ----------
    name
        The name of the track.
    datasets
        The datasets that compose the track.
    metric
        The metric(s) used to track performance.

    """

    def __init__(
        self,
        name: str,
        datasets: typing.Iterable[_TrackDataset],
        metric: metrics.base.Metric[typing.Any, object] | metrics.base.ClusteringMetric,
    ) -> None:
        self.name = name
        self.datasets = datasets
        self.metric = metric

    def __iter__(self) -> typing.Iterator[_TrackDataset]:
        yield from self.datasets

    def run(
        self, model: base.Estimator, dataset: _TrackDataset, n_checkpoints: int = 10
    ) -> typing.Iterator[_Checkpoint]:
        n_samples = dataset.n_samples
        if n_samples is None:
            raise ValueError("Tracks require a dataset with a known number of samples")
        yield from evaluate.iter_progressive_val_score(
            dataset=dataset,
            model=model.clone(),
            metric=self.metric.clone(),
            step=n_samples // n_checkpoints,
            measure_time=True,
            measure_memory=True,
        )


class BinaryClassificationTrack(Track):
    """Evaluate a model's performance on binary classification tasks.

    These do not include synthetic datasets.

    Parameters
    ----------
    n_samples
        The number of samples to use for each dataset.

    """

    def __init__(self) -> None:
        super().__init__(
            name="Binary classification",
            datasets=[
                datasets.Bananas(),
                datasets.Elec2(),
                datasets.Phishing(),
                datasets.SMTP(),
            ],
            metric=metrics.Accuracy() + metrics.F1(),
        )


class MultiClassClassificationTrack(Track):
    """Evaluate a model's performance on multi-class classification tasks.

    These do not include synthetic datasets.

    Parameters
    ----------
    n_samples
        The number of samples to use for each dataset.

    """

    def __init__(self) -> None:
        super().__init__(
            name="Multiclass classification",
            datasets=[
                datasets.ImageSegments(),
                datasets.Insects(),
                datasets.Keystroke(),
            ],
            metric=metrics.Accuracy() + metrics.MicroF1() + metrics.MacroF1(),
        )


class RegressionTrack(Track):
    """Evaluate a model's performance on regression tasks.

    These do not include synthetic datasets.

    Parameters
    ----------
    n_samples
        The number of samples to use for each dataset.

    """

    def __init__(self) -> None:
        super().__init__(
            "Regression",
            datasets=[
                datasets.ChickWeights(),
                datasets.TrumpApproval(),
            ],
            metric=metrics.MAE() + metrics.RMSE() + metrics.R2(),
        )


class ForecastingTrack(Track):
    """Evaluate a model's performance on forecasting tasks.

    The objective is to compare time series forecasters with a common protocol over a fixed set of
    datasets and horizons.

    """

    def __init__(self) -> None:
        super().__init__(
            name="Forecasting",
            datasets=[
                datasets.AirlinePassengers(),
                datasets.WaterFlow(),
            ],
            metric=metrics.MAE(),
        )
        self.horizons: dict[type[_TrackDataset], int] = {
            datasets.AirlinePassengers: 12,
            datasets.WaterFlow: 24,
        }

    def run(
        self, model: base.Estimator, dataset: _TrackDataset, n_checkpoints: int = 10
    ) -> typing.Iterator[_Checkpoint]:
        horizon = self.horizons.get(type(dataset))
        if horizon is None:
            raise ValueError(f"No horizon configured for {dataset.__class__.__name__}")

        n_samples = dataset.n_samples
        if n_samples is None:
            raise ValueError("Tracks require a dataset with a known number of samples")
        checkpoint = max(1, (n_samples - 2 * horizon) // n_checkpoints)

        start = time.perf_counter()
        model = model.clone()
        steps = evaluate.iter_evaluate(
            dataset=typing.cast(
                datasets.base.Dataset[Sample[dict[FeatureName, object], float]], dataset
            ),
            model=typing.cast("_Forecaster[dict[FeatureName, object]]", model),
            metric=typing.cast(metrics.base.RegressionMetric, self.metric).clone(),
            horizon=horizon,
            agg_func=statistics.mean,
        )

        for step, (*_, horizon_metric) in enumerate(steps, start=1):
            if step % checkpoint != 0:
                continue

            state = _Checkpoint()
            state[horizon_metric.__class__.__name__] = horizon_metric
            state["Step"] = step
            state["Time"] = dt.timedelta(seconds=time.perf_counter() - start)
            state["Memory"] = model._raw_memory_usage
            yield state
