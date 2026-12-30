from __future__ import annotations

import statistics
from collections import defaultdict
from copy import deepcopy
from functools import partial

from river import base, metrics
from river.base.estimator import unwrap_estimator
from river.base.typing import FeatureName
from river.metrics.base import Metric
from river.metrics.multioutput.base import MultiOutputMetric, _Predictions, _Targets

__all__ = ["MacroAverage"]


class MacroAverage(MultiOutputMetric[_Targets, float], metrics.base.WrapperMetric[float]):
    """Macro-average wrapper.

    A copy of the provided metric is made for each output. The arithmetic average of all the
    metrics is returned.

    Parameters
    ----------
    metric
        A classification or a regression metric.

    """

    def __init__(self, metric: Metric) -> None:
        self._metric = metric
        self.metrics: defaultdict[FeatureName, Metric] = defaultdict(
            partial(deepcopy, self._metric)
        )

    @property
    def metric(self) -> Metric:
        return self._metric

    def works_with(self, model: base.Estimator) -> bool:
        if isinstance(self.metric, metrics.base.ClassificationMetric):
            return isinstance(unwrap_estimator(model), base.MultiLabelClassifier)
        return isinstance(unwrap_estimator(model), base.MultiTargetRegressor)

    def update(self, y_true: _Targets, y_pred: _Predictions, w: float = 1.0) -> None:
        for i in y_true:
            self.metrics[i].update(y_true[i], y_pred[i], w)

    def revert(self, y_true: _Targets, y_pred: _Predictions, w: float = 1.0) -> None:
        for i in y_true:
            self.metrics[i].revert(y_true[i], y_pred[i], w)

    def get(self) -> float:
        return statistics.mean(metric.get() for metric in self.metrics.values())
