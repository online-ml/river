from __future__ import annotations

import pytest

from river import ensemble, linear_model


@pytest.mark.parametrize("bagging_method", ["me", "half"])
def test_leveraging_bagging_can_train_with_seeded_randomness(bagging_method: str) -> None:
    model = ensemble.LeveragingBaggingClassifier(
        linear_model.LogisticRegression(), n_models=2, seed=42, bagging_method=bagging_method
    )

    for i in range(10):
        model.learn_one({"x": 1.0}, i % 2 == 0)

    assert model.predict_proba_one({"x": 1.0})
