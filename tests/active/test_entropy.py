from __future__ import annotations

from typing import Any

from river import active, base, compose, tree
from river.base.typing import ClfTarget, FeatureName


def test_entropy_sampler_prediction_with_classifier_pipeline() -> None:
    classifier = compose.Select("feature") | tree.HoeffdingTreeClassifier()
    model = active.EntropySampler(classifier, seed=42)
    x: dict[FeatureName, float] = {"feature": 1.0}

    assert model.predict_one(x) is None
    assert model.predict_proba_one(x) == {}
    assert model.query_one(x) == (None, False)
    assert model.query_proba_one(x) == ({}, False)

    model.learn_one(x, "yes")

    rng_state = model._rng.getstate()
    assert model.predict_one(x) == "yes"
    assert model.predict_proba_one(x) == {"yes": 1.0}
    assert model._rng.getstate() == rng_state
    assert model.query_one(x) == ("yes", False)
    assert model.query_proba_one(x) == ({"yes": 1.0}, False)
    assert isinstance(model, base.Classifier)


def test_active_classifier_forwards_supported_learning_arguments():
    class WeightedClassifier(base.Classifier):
        def __init__(self) -> None:
            self.weight = 1.0

        def learn_one(self, x, y: ClfTarget, w: float = 1.0) -> None:
            self.weight = w

    classifier = WeightedClassifier()
    sampler = active.EntropySampler(classifier)
    sampler.learn_one({}, True, w=3.0, unused="ignored")

    assert classifier.weight == 3.0


def test_active_classifier_forwards_prediction_arguments() -> None:
    class LabelClassifier(base.Classifier):
        def learn_one(self, x: dict[FeatureName, float], y: ClfTarget) -> None:
            pass

        def predict_proba_one(
            self, x: dict[FeatureName, Any], *, label: ClfTarget = True, **kwargs: Any
        ) -> dict[ClfTarget, float]:
            return {label: 1.0}

    sampler = active.EntropySampler(LabelClassifier(), seed=42)

    assert sampler.predict_proba_one({}, label="yes") == {"yes": 1.0}
    assert sampler.query_proba_one({}, label="yes") == ({"yes": 1.0}, False)
    assert sampler.query_one({}, label="yes") == ("yes", False)
