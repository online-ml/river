from __future__ import annotations

import pickle
import random

import pytest

from river import forest


def test_issue_1272():
    """
    See https://github.com/online-ml/river/issues/1272.

    >>> import river
    >>> from river import forest, metrics

    >>> model = forest.ARFClassifier(metric=metrics.CrossEntropy())
    >>> model.learn_one({"x": 1}, True)

    >>> model = forest.ARFClassifier()
    >>> model.learn_one({"x": 1}, True)

    """


def test_amf_regressor_predict_one_before_learning() -> None:
    model = forest.AMFRegressor(seed=42)
    x = {"x": 0.5}

    assert model.predict_one(x) == 0.0
    assert not model.models

    model.learn_one(x, 3.0)
    assert model.predict_one(x) == 3.0


@pytest.mark.parametrize("estimator", [forest.AMFClassifier, forest.AMFRegressor])
@pytest.mark.parametrize("use_aggregation", [False, True])
def test_native_forest_matches_individual_trees(estimator, use_aggregation):
    kwargs = dict(n_estimators=4, max_nodes=63, use_aggregation=use_aggregation, seed=7)
    batched, individual = estimator(**kwargs), estimator(**kwargs)
    rng = random.Random(42)
    copies = []

    for i in range(250):
        x = {"b": rng.random()}
        if i % 3:
            x["a"] = rng.random()
        if i > 50 and i % 5:
            x["c"] = rng.random()
        y = (i // 25) % 4
        if i == 1:
            assert len(individual.models) == 4
        if i == 90:
            copies = [pickle.loads(pickle.dumps(batched)), batched.clone(include_attributes=True)]
        if i == 120:
            for model in [batched, individual, *copies]:
                model.use_aggregation = not use_aggregation

        if estimator is forest.AMFClassifier:
            expected = individual.predict_proba_one(x)
            for model in [batched, *copies]:
                actual = model.predict_proba_one(x)
                assert actual == expected
                assert list(actual) == list(expected)
        else:
            expected = individual.predict_one(x)
            for model in [batched, *copies]:
                assert model.predict_one(x) == expected

        for model in [individual, batched, *copies]:
            model.learn_one(x, y)

    for model in [batched, *copies]:
        for actual, expected in zip(model.models, individual.models, strict=True):
            assert actual.iteration == expected.iteration == 250
            assert actual._n_nodes == expected._n_nodes <= 63
        model[0].learn_one({"new": 1.0}, 0)
        assert "new" not in model[1]._native_adapter.features


@pytest.mark.parametrize("estimator", [forest.AMFClassifier, forest.AMFRegressor])
def test_native_forest_recovers_after_invalid_new_feature(estimator):
    model = estimator(n_estimators=3, seed=42)
    model.learn_one({"a": 0.0}, 0)

    with pytest.raises(ValueError, match="infinite values"):
        model.learn_one({"b": 1.0, "c": float("inf")}, 1)

    model.learn_one({"b": 1.0, "c": 2.0}, 2)

    assert model.predict_one({"b": 0.5}) is not None
    for member in model.models:
        assert member._native_adapter.feature_names == ["a", "b", "c"]
        assert member.iteration == 2
