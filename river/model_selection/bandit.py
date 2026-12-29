from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any, cast

from river import bandit, metrics, model_selection
from river.base.typing import ClfTarget
from river.model_selection.base import (
    ModelSelector,
    _Classifier,
    _Features,
    _Model,
    _Regressor,
    _Target,
)


class BanditModelSection(ModelSelector[_Model, _Target]):
    policy: bandit.base.Policy

    def _pick_arms(self) -> list[int]:
        """Decide which models (arms) to pull.

        We want to pull every model at least burn_in times. This provides a significant accuracy
        boost, albeit at the cost of a longer training time in the beginning.

        """
        arm_ids = [
            arm_id
            for arm_id in range(len(self.models))
            if self.policy._counts[arm_id] < self.policy.burn_in
        ]
        if arm_ids:
            return arm_ids
        arms: list[bandit.base.ArmID] = list(range(len(self.models)))
        return [cast(int, self.policy.pull(arms))]

    @property
    def best_model(self) -> _Model | None:
        counts = cast("Mapping[int, int]", self.policy._counts)
        rewards = cast("Mapping[int, metrics.base.Metric[_Target]]", self.policy._rewards)
        if not counts:
            return None
        best = max if self.metric.bigger_is_better else min
        best_arm_id = best(counts, key=lambda arm: rewards[arm].get())
        return self[best_arm_id]

    @classmethod
    def _unit_test_params(cls) -> Iterator[dict[str, Any]]:
        params_fn: Callable[[], Iterator[dict[str, Any]]] = getattr(super(), "_unit_test_params")
        for params in params_fn():
            yield {**params, "policy": bandit.EpsilonGreedy(0.2)}

    def _unit_test_skips(self) -> set[str]:
        return (
            {"check_model_selection_order_does_not_matter"}
            if hasattr(self.policy, "seed")
            else set()
        )


class BanditRegressor(
    BanditModelSection[_Regressor, float], model_selection.base.ModelSelectionRegressor
):
    """Bandit-based model selection for regression.

    Each model is associated with an arm. At each `learn_one` call, the policy decides which
    arm/model to pull. The reward is the performance of the model on the provided sample. The
    `predict_one` method uses the current best model.

    Parameters
    ----------
    models
        The models to select from.
    metric
        The metric that is used to measure the performance of each model.
    policy
        The bandit policy to use.

    Examples
    --------
    >>> from river import bandit
    >>> from river import datasets
    >>> from river import evaluate
    >>> from river import linear_model
    >>> from river import metrics
    >>> from river import model_selection
    >>> from river import optim
    >>> from river import preprocessing

    >>> models = [
    ...     linear_model.LinearRegression(optimizer=optim.SGD(lr=lr))
    ...     for lr in [0.0001, 0.001, 1e-05, 0.01]
    ... ]

    >>> dataset = datasets.TrumpApproval()
    >>> model = (
    ...     preprocessing.StandardScaler() |
    ...     model_selection.BanditRegressor(
    ...         models,
    ...         metric=metrics.MAE(),
    ...         policy=bandit.EpsilonGreedy(
    ...             epsilon=0.1,
    ...             decay=0.001,
    ...             burn_in=100,
    ...             seed=42
    ...         )
    ...     )
    ... )
    >>> metric = metrics.MAE()

    >>> evaluate.progressive_val_score(dataset, model, metric)
    MAE: 1.329229

    Here's another example using the UCB policy. The latter is more sensitive to the target scale,
    and usually works better when the target is rescaled.

    >>> models = [
    ...     linear_model.LinearRegression(optimizer=optim.SGD(lr=lr))
    ...     for lr in [0.0001, 0.001, 1e-05, 0.01]
    ... ]

    >>> model = (
    ...     preprocessing.StandardScaler() |
    ...     preprocessing.TargetStandardScaler(
    ...         model_selection.BanditRegressor(
    ...             models,
    ...             metric=metrics.MAE(),
    ...             policy=bandit.UCB(
    ...                 delta=1,
    ...                 burn_in=100
    ...             )
    ...         )
    ...     )
    ... )
    >>> metric = metrics.MAE()

    >>> evaluate.progressive_val_score(dataset, model, metric)
    MAE: 0.385627

    """

    def __init__(
        self,
        models: Iterable[_Regressor],
        metric: metrics.base.RegressionMetric,
        policy: bandit.base.Policy,
    ) -> None:
        super().__init__(models, metric)
        self.policy = policy.clone({"reward_obj": self.metric})

    def learn_one(self, x: _Features, y: float) -> None:
        update: Callable[..., None] = self.policy.update
        for arm_id in self._pick_arms():
            model = self[arm_id]
            y_pred = model.predict_one(x)
            update(arm_id, y, y_pred)
            model.learn_one(x, y)


class BanditClassifier(
    BanditModelSection[_Classifier, ClfTarget], model_selection.base.ModelSelectionClassifier
):
    """Bandit-based model selection for classification.

    Each model is associated with an arm. At each `learn_one` call, the policy decides which
    arm/model to pull. The reward is the performance of the model on the provided sample. The
    `predict_one` and `predict_proba_one` methods use the current best model.

    Parameters
    ----------
    models
        The models to select from.
    metric
        The metric that is used to measure the performance of each model.
    policy
        The bandit policy to use.

    Examples
    --------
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
    ...         policy=bandit.EpsilonGreedy(
    ...             epsilon=0.1,
    ...             decay=0.001,
    ...             burn_in=20,
    ...             seed=42
    ...         )
    ...     )
    ... )
    >>> metric = metrics.Accuracy()

    >>> evaluate.progressive_val_score(dataset, model, metric)
    Accuracy: 88.96%

    """

    def __init__(
        self,
        models: Iterable[_Classifier],
        metric: metrics.base.ClassificationMetric,
        policy: bandit.base.Policy,
    ) -> None:
        super().__init__(models, metric)
        self.policy = policy.clone({"reward_obj": self.metric})

    def learn_one(self, x: _Features, y: ClfTarget) -> None:
        update: Callable[..., None] = self.policy.update
        for arm_id in self._pick_arms():
            model = self[arm_id]
            y_pred = (
                model.predict_one(x) if self.metric.requires_labels else model.predict_proba_one(x)
            )
            update(arm_id, y, y_pred)
            model.learn_one(x, y)
