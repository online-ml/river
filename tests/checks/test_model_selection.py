from __future__ import annotations

from typing import Any

from river import base, linear_model, metrics
from river.base.typing import FeatureName
from river.checks.model_selection import check_model_selection_order_does_not_matter
from river.model_selection.base import ModelSelector


class CustomSelector(ModelSelector, base.Regressor):
    @property
    def best_model(self) -> linear_model.LinearRegression:
        return min(self.models, key=lambda model: model.intercept_init)

    def predict_one(self, x: dict[FeatureName, Any]) -> float:
        return self.best_model.predict_one(x)

    def learn_one(self, x: dict[FeatureName, Any], y: float) -> None:
        self.best_model.learn_one(x, y)


def test_model_selection_check_accepts_custom_selector() -> None:
    model = CustomSelector(
        iter([linear_model.LinearRegression(), linear_model.LinearRegression(intercept_init=1.0)]),
        metrics.MAE(),
    )

    check_model_selection_order_does_not_matter(model, [({"x": 1.0}, 2.0)])
