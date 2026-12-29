from __future__ import annotations

import importlib
import inspect
import random

import pytest

from river import (
    bandit,
    datasets,
    dummy,
    evaluate,
    linear_model,
    metrics,
    model_selection,
    optim,
    preprocessing,
    stats,
    utils,
)


def test_1259():
    """
    See https://github.com/online-ml/river/issues/1259.

    >>> from river import bandit
    >>> from river import datasets
    >>> from river import evaluate
    >>> from river import linear_model
    >>> from river import metrics
    >>> from river import model_selection
    >>> from river import optim
    >>> from river import preprocessing

    >>> models = [
    ...     linear_model.LogisticRegression(optimizer=optim.SGD(lr=lr))
    ...     for lr in [0.0001, 0.001, 1e-05, 0.01]
    ... ]

    >>> dataset = datasets.Phishing()
    >>> model = (
    ...     preprocessing.StandardScaler() |
    ...     model_selection.BanditClassifier(
    ...         models,
    ...         metric=metrics.Accuracy(),
    ...         policy=bandit.Exp3(
    ...             gamma=0.5,
    ...             seed=42
    ...         )
    ...     )
    ... )
    >>> metric = metrics.Accuracy()

    >>> evaluate.progressive_val_score(dataset, model, metric)
    Accuracy: 87.20%

    """


@pytest.mark.parametrize(
    "policy",
    [
        pytest.param(
            policy(**params),
            id=f"{policy.__name__}",
        )
        for _, policy in inspect.getmembers(
            importlib.import_module("river.bandit"),
            lambda obj: (
                inspect.isclass(obj)
                and issubclass(obj, bandit.base.Policy)
                and not issubclass(obj, bandit.base.ContextualPolicy)
                and obj.__name__ not in {"ThompsonSampling"}
            ),
        )
        for params in policy._unit_test_params()
    ],
)
def test_bandit_classifier_with_each_policy(policy):
    models = [
        linear_model.LogisticRegression(optimizer=optim.SGD(lr=lr))
        for lr in [0.0001, 0.001, 1e-05, 0.01]
    ]

    dataset = datasets.Phishing()
    model = preprocessing.StandardScaler() | model_selection.BanditClassifier(
        models, metric=metrics.Accuracy(), policy=policy
    )
    metric = metrics.Accuracy()

    score = evaluate.progressive_val_score(dataset, model, metric)
    assert score.get() > 0.5


@pytest.mark.parametrize(
    "policy",
    [
        pytest.param(
            policy(**params),
            id=f"{policy.__name__}",
        )
        for _, policy in inspect.getmembers(
            importlib.import_module("river.bandit"),
            lambda obj: (
                inspect.isclass(obj)
                and issubclass(obj, bandit.base.Policy)
                and not issubclass(obj, bandit.base.ContextualPolicy)
                and obj.__name__ not in {"ThompsonSampling", "Exp3"}
            ),
        )
        for params in policy._unit_test_params()
    ],
)
def test_bandit_regressor_with_each_policy(policy):
    models = [
        linear_model.LinearRegression(optimizer=optim.SGD(lr=lr))
        for lr in [0.0001, 0.001, 1e-05, 0.01]
    ]

    dataset = datasets.TrumpApproval()
    model = preprocessing.StandardScaler() | model_selection.BanditRegressor(
        models, metric=metrics.MSE(), policy=policy
    )
    metric = metrics.MSE()

    score = evaluate.progressive_val_score(dataset, model, metric)
    assert score.get() < 300


def test_bandit_checks_models_from_an_iterator():
    models = iter([linear_model.LogisticRegression(), linear_model.LinearRegression()])

    with pytest.raises(ValueError, match="Accuracy metric can't be used"):
        model_selection.BanditClassifier(models, metrics.Accuracy(), bandit.EpsilonGreedy(0.1))


class BiasedRegressor(dummy.StatisticRegressor):
    def __init__(self, bias):
        super().__init__(stats.Mean())
        self.bias = bias

    def predict_one(self, x):
        return super().predict_one(x) + self.bias


@pytest.mark.parametrize("best_arm_id", [0, 1, 2])
@pytest.mark.parametrize(
    "metric",
    [metrics.MAE(), metrics.MSE(), metrics.R2(), utils.Rolling(metrics.MAE, window_size=50)],
    ids=["MAE", "MSE", "R2", "RollingMAE"],
)
@pytest.mark.parametrize(
    "policy",
    [
        bandit.EpsilonGreedy(epsilon=0.1, seed=42),
        bandit.RandomPolicy(seed=42),
        bandit.UCB(delta=1, burn_in=20, seed=42),
    ],
    ids=["EpsilonGreedy", "RandomPolicy", "UCB"],
)
def test_bandit_regressor_best_model_has_the_best_metric(policy, metric, best_arm_id):
    rng = random.Random(42)
    biases = [3, 6, 9]
    biases[best_arm_id] = 0
    model = model_selection.BanditRegressor(
        [BiasedRegressor(bias) for bias in biases], metric=metric, policy=policy
    )
    for _ in range(300):
        model.learn_one({}, rng.gauss(0, 1))

    assert model.best_model is model[best_arm_id]
    assert model.predict_one({}) == model[best_arm_id].predict_one({})


def test_bandit_regressor_best_model_ignores_untrained_models():
    model = model_selection.BanditRegressor(
        [BiasedRegressor(bias) for bias in (1, 2, 3)],
        metric=metrics.MAE(),
        policy=bandit.EpsilonGreedy(epsilon=0, seed=42),
    )
    assert model.best_model is None

    model.learn_one({}, 10)
    assert model.best_model is model[0]
