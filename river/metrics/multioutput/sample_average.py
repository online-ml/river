from __future__ import annotations

from river import base, metrics, stats
from river.base.estimator import unwrap_estimator
from river.metrics.base import Metric
from river.metrics.multioutput.base import MultiOutputMetric, _Predictions, _Targets

__all__ = ["SampleAverage"]


class SampleAverage(MultiOutputMetric[_Targets, float], metrics.base.WrapperMetric[float]):
    """Sample-average wrapper.

    The provided metric is evaluate on each sample. The arithmetic average over all the samples is
    returned. This is equivalent to using `average='samples'` in scikit-learn.

    Parameters
    ----------
    metric
        A classification or a regression metric.

    Examples
    --------
    >>> from river import metrics

    >>> y_true = [
    ...     {0: False, 1: True, 2: True},
    ...     {0: True, 1: True, 2: False}
    ... ]
    >>> y_pred = [
    ...     {0: True, 1: True, 2: True},
    ...     {0: True, 1: False, 2: False}
    ... ]

    >>> sample_jaccard = metrics.multioutput.SampleAverage(metrics.Jaccard())

    >>> for yt, yp in zip(y_true, y_pred):
    ...     sample_jaccard.update(yt, yp)

    >>> sample_jaccard
    SampleAverage(Jaccard): 58.33%

    """

    def __init__(self, metric: Metric) -> None:
        self._metric = metric
        self._avg = stats.Mean()

    @property
    def metric(self) -> Metric:
        return self._metric

    def works_with(self, model: base.Estimator) -> bool:
        if isinstance(self.metric, metrics.base.ClassificationMetric):
            return isinstance(unwrap_estimator(model), base.MultiLabelClassifier)
        return isinstance(unwrap_estimator(model), base.MultiTargetRegressor)

    def update(self, y_true: _Targets, y_pred: _Predictions, w: float = 1.0) -> None:
        metric = self.metric.clone()
        for i in y_true:
            metric.update(y_true[i], y_pred[i])
        self._avg.update(metric.get(), w)

    def revert(self, y_true: _Targets, y_pred: _Predictions, w: float = 1.0) -> None:
        metric = self.metric.clone()
        for i in y_true:
            metric.update(y_true[i], y_pred[i])
        self._avg.revert(metric.get(), w)

    def get(self) -> float:
        return self._avg.get()
