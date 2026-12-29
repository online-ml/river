from __future__ import annotations

from river import active, base, compose, tree
from river.base.typing import FeatureName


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
