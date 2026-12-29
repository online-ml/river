from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from functools import partial

from river import base, metrics
from river.base.estimator import unwrap_estimator
from river.base.typing import FeatureName
from river.metrics.base import Metric
from river.metrics.multioutput.base import MultiOutputMetric, _Predictions, _Targets

__all__ = ["PerOutput"]


class PerOutput(
    MultiOutputMetric[_Targets, dict[FeatureName, Metric]],
    metrics.base.WrapperMetric[dict[FeatureName, Metric]],
):
    """Per-output wrapper.

    A copy of the metric is maintained for each output.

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

    def get(self) -> dict[FeatureName, Metric]:
        return dict(self.metrics)

    def __repr__(self) -> str:
        return "\n".join(f"{i} - {metric}" for i, metric in self.metrics.items())
