from __future__ import annotations

import abc
import typing
from collections.abc import Mapping

from river import base
from river.base.estimator import unwrap_estimator
from river.base.typing import ClfTarget, Target
from river.metrics.base import Metric, _MetricValue

from .confusion import MultiLabelConfusionMatrix

__all__ = ["MultiOutputClassificationMetric", "MultiOutputRegressionMetric"]


_Labels: typing.TypeAlias = Mapping[typing.Any, ClfTarget]
_Targets: typing.TypeAlias = Mapping[typing.Any, Target]
_Predictions: typing.TypeAlias = Mapping[typing.Any, Target | Mapping[ClfTarget, float] | None]
_RegressionTargets: typing.TypeAlias = Mapping[typing.Any, float]


_MultiTarget = typing.TypeVar("_MultiTarget", contravariant=True)


class MultiOutputMetric(
    Metric[_MultiTarget, _MetricValue], typing.Generic[_MultiTarget, _MetricValue]
):
    """Mother class for all multi-output metrics."""


class MultiOutputClassificationMetric(MultiOutputMetric[_Labels, float]):
    """Mother class for all multi-output classification metrics.

    Parameters
    ----------
    cm
        This parameter allows sharing the same confusion matrix between multiple metrics. Sharing a
        confusion matrix reduces the amount of storage and computation time.

    """

    _fmt = ".2%"

    def __init__(self, cm: MultiLabelConfusionMatrix | None = None) -> None:
        if cm is None:
            cm = MultiLabelConfusionMatrix()
        self.cm = cm

    def update(
        self,
        y_true: _Labels,
        y_pred: _Labels,
        w: float = 1.0,
    ) -> None:
        """Update the metric."""
        self.cm.update(y_true, y_pred, w)

    def revert(
        self,
        y_true: _Labels,
        y_pred: _Labels,
        w: float = 1.0,
    ) -> None:
        """Revert the metric."""
        self.cm.revert(y_true, y_pred, w)

    def works_with(self, model: base.Estimator) -> bool:
        return isinstance(unwrap_estimator(model), base.MultiLabelClassifier)

    @property
    def bigger_is_better(self) -> bool:
        return True

    @property
    def requires_labels(self) -> bool:
        return True


class MultiOutputRegressionMetric(Metric[_RegressionTargets, float]):
    """Mother class for all multi-output regression metrics."""

    @abc.abstractmethod
    def update(
        self,
        y_true: _RegressionTargets,
        y_pred: _RegressionTargets,
    ) -> None:
        """Update the metric."""

    @abc.abstractmethod
    def revert(
        self,
        y_true: _RegressionTargets,
        y_pred: _RegressionTargets,
    ) -> None:
        """Revert the metric."""

    def works_with(self, model: base.Estimator) -> bool:
        return isinstance(unwrap_estimator(model), base.MultiTargetRegressor)

    @property
    def bigger_is_better(self) -> bool:
        return False
