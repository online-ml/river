from __future__ import annotations

from river import base, metrics
from river.base.estimator import unwrap_estimator
from river.metrics.base import Metric
from river.metrics.multioutput.base import MultiOutputMetric, _Predictions, _Targets

__all__ = ["MicroAverage"]


class MicroAverage(MultiOutputMetric[_Targets, float], metrics.base.WrapperMetric[float]):
    """Micro-average wrapper.

    The provided metric is updated with the value of each output.

    Parameters
    ----------
    metric
        A classification or a regression metric.

    """

    def __init__(self, metric: Metric) -> None:
        self._metric = metric

    @property
    def metric(self) -> Metric:
        return self._metric

    def works_with(self, model: base.Estimator) -> bool:
        if isinstance(self.metric, metrics.base.ClassificationMetric):
            return isinstance(unwrap_estimator(model), base.MultiLabelClassifier)
        return isinstance(unwrap_estimator(model), base.MultiTargetRegressor)

    def update(self, y_true: _Targets, y_pred: _Predictions, w: float = 1.0) -> None:
        for i in y_true:
            self.metric.update(y_true[i], y_pred[i], w)

    def revert(self, y_true: _Targets, y_pred: _Predictions, w: float = 1.0) -> None:
        for i in y_true:
            self.metric.revert(y_true[i], y_pred[i], w)

    def get(self) -> float:
        return self.metric.get()
