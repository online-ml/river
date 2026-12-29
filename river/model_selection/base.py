from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from typing import Any, Generic, TypeAlias, TypeVar

from river import base, compose, metrics
from river.base.typing import ClfTarget, FeatureName

__all__ = ["ModelSelectionRegressor", "ModelSelectionClassifier"]


_Model = TypeVar("_Model", bound=base.Estimator)
_Target = TypeVar("_Target")
_Regressor: TypeAlias = base.Regressor | compose.Pipeline
_Classifier: TypeAlias = base.Classifier | compose.Pipeline
_Features: TypeAlias = dict[FeatureName, Any]


class ModelSelector(base.Ensemble[_Model], ABC, Generic[_Model, _Target]):
    """A generic model selector.

    Parameters
    ----------
    models
    metric

    """

    def __init__(self, models: Iterable[_Model], metric: metrics.base.Metric[_Target]) -> None:
        super().__init__(iter(models))
        for model in self.models:
            if not metric.works_with(model):
                raise ValueError(
                    f"{metric.__class__.__name__} metric can't be used to evaluate a "
                    + f"{model.__class__.__name__}"
                )
        self.metric = metric

    @property
    @abstractmethod
    def best_model(self) -> _Model | None:
        """The current best model."""


class ModelSelectionRegressor(ModelSelector[_Regressor, float], base.Regressor):
    """A model selector for regression.

    Parameters
    ----------
    models
    metric

    """

    def predict_one(self, x: _Features) -> float:
        model = self.best_model
        if model is None:
            model = self.models[0]
        prediction: float = model.predict_one(x)
        return prediction

    @classmethod
    def _unit_test_params(cls) -> Iterator[dict[str, Any]]:
        from river import compose, linear_model, optim, preprocessing

        yield {
            "models": [
                compose.Pipeline(
                    preprocessing.StandardScaler(),
                    linear_model.LinearRegression(optimizer=optim.SGD(lr=1e-2)),
                ),
                compose.Pipeline(
                    preprocessing.StandardScaler(),
                    linear_model.LinearRegression(optimizer=optim.SGD(lr=1e-1)),
                ),
            ],
            "metric": metrics.MAE(),
        }
        yield {
            "models": [
                compose.Pipeline(
                    preprocessing.StandardScaler(),
                    linear_model.LinearRegression(optimizer=optim.SGD(lr=lr)),
                )
                for lr in [1e-4, 1e-3, 1e-2, 1e-1]
            ],
            "metric": metrics.MAE(),
        }


class ModelSelectionClassifier(ModelSelector[_Classifier, ClfTarget], base.Classifier):
    """A model selector for classification.

    Parameters
    ----------
    models
    metric

    """

    metric: metrics.base.ClassificationMetric

    def predict_proba_one(self, x: _Features, **kwargs: Any) -> dict[ClfTarget, float]:
        model = self.best_model
        if model is None:
            model = self.models[0]
        return model.predict_proba_one(x, **kwargs)

    @classmethod
    def _unit_test_params(cls) -> Iterator[dict[str, Any]]:
        from river import compose, linear_model, optim, preprocessing

        yield {
            "models": [
                compose.Pipeline(
                    preprocessing.StandardScaler(),
                    linear_model.LogisticRegression(optimizer=optim.SGD(lr=1e-2)),
                ),
                compose.Pipeline(
                    preprocessing.StandardScaler(),
                    linear_model.LogisticRegression(optimizer=optim.SGD(lr=1e-1)),
                ),
            ],
            "metric": metrics.Accuracy(),
        }
        yield {
            "models": [
                compose.Pipeline(
                    preprocessing.StandardScaler(),
                    linear_model.LogisticRegression(optimizer=optim.SGD(lr=lr)),
                )
                for lr in [1e-4, 1e-3, 1e-2, 1e-1]
            ],
            "metric": metrics.Accuracy(),
        }
