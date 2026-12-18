from __future__ import annotations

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
