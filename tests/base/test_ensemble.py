from __future__ import annotations

import pickle
from typing import Any

import pytest

from river import base, dummy, ensemble, linear_model, multiclass, preprocessing
from river.base.typing import ClfTarget, FeatureName


def test_voting_and_stacking_accept_single_pass_iterables():
    models = [linear_model.LogisticRegression(), linear_model.LogisticRegression()]

    voting = ensemble.VotingClassifier(iter(models))
    stacking = ensemble.StackingClassifier(iter(models), linear_model.LogisticRegression())

    assert voting.models == models
    assert stacking.models == models


def test_ewa_initializes_one_weight_per_model_from_iterator():
    models = [linear_model.LinearRegression(), linear_model.LinearRegression()]

    ewa = ensemble.EWARegressor(iter(models))

    assert ewa.models == models
    assert ewa.weights == [1.0, 1.0]


@pytest.mark.parametrize("method", ["me", "half"])
def test_leveraging_bagging_resampling_methods(method: str) -> None:
    class ConstantClassifier(base.Classifier):
        def learn_one(self, x: dict[FeatureName, Any], y: ClfTarget) -> None:
            pass

        def predict_proba_one(
            self, x: dict[FeatureName, Any], **kwargs: Any
        ) -> dict[ClfTarget, float]:
            return {True: 1.0}

    model = ensemble.LeveragingBaggingClassifier(
        ConstantClassifier(), n_models=3, bagging_method=method, seed=42
    )
    model.learn_one({}, True)
    assert model.predict_proba_one({}) == {True: 1.0}


class _RecordingDetector(base.DriftDetector):
    def __init__(self, trigger: bool = False) -> None:
        super().__init__()
        self.trigger = trigger
        self.values: list[float] = []

    def update(self, x: float) -> None:
        self.values.append(x)
        self._drift_detected = self.trigger


class _ConstantRegressor(base.Regressor):
    def learn_one(self, x: dict[FeatureName, Any], y: float) -> None:
        pass

    def predict_one(self, x: dict[FeatureName, Any]) -> float:
        return 2.0


@pytest.mark.parametrize(("criterion", "value"), [("error", 3.0), ("prediction", 2.0)])
def test_srp_regressor_uses_configured_drift_criterion(criterion: str, value: float) -> None:
    model = ensemble.SRPRegressor(
        _ConstantRegressor(),
        n_models=2,
        training_method="subspaces",
        drift_detector=_RecordingDetector(),
        warning_detector=_RecordingDetector(trigger=True),
        drift_detection_criteria=criterion,
        seed=42,
    )
    model.learn_one({"a": 1, "b": 2, "c": 3}, 5.0)

    for member in model:
        assert isinstance(member.drift_detector, _RecordingDetector)
        assert member.drift_detector.values == [value]
        assert member._background_learner is not None
        assert member._background_learner.drift_detection_criteria == criterion


def test_srp_regressor_restores_drift_criterion_in_legacy_pickle() -> None:
    model = ensemble.SRPRegressor(
        _ConstantRegressor(),
        n_models=2,
        training_method="subspaces",
        drift_detector=_RecordingDetector(),
        warning_detector=_RecordingDetector(trigger=True),
        seed=42,
    )
    x: dict[FeatureName, int] = {"a": 1, "b": 2, "c": 3}
    model.learn_one(x, 5.0)
    for member in model:
        member.drift_detection_criteria = None
        assert member._background_learner is not None
        member._background_learner.drift_detection_criteria = None

    restored: ensemble.SRPRegressor = pickle.loads(pickle.dumps(model))
    for member in restored:
        assert member.drift_detection_criteria == "error"
        assert member._background_learner is not None
        assert member._background_learner.drift_detection_criteria == "error"


def test_voting_predicts_normalized_probabilities() -> None:
    first, second, empty = (dummy.PriorClassifier() for _ in range(3))
    model = ensemble.VotingClassifier([first, second, empty])

    assert model.predict_proba_one({}) == {}
    assert model.predict_one({}) is None

    for label in ("a", "a", "a", "b"):
        first.learn_one({}, label)
    second.learn_one({}, "b")

    assert model.predict_proba_one({}) == {"a": 0.375, "b": 0.625}
    assert model.predict_one({}) == "b"


@pytest.mark.parametrize("use_probabilities", [True, False])
def test_voting_breaks_ties_with_the_first_vote(use_probabilities: bool) -> None:
    first, second = dummy.PriorClassifier(), dummy.PriorClassifier()
    first.learn_one({}, "a")
    second.learn_one({}, "b")
    model = ensemble.VotingClassifier([first, second], use_probabilities=use_probabilities)

    assert model.predict_one({}) == "a"
    if use_probabilities:
        assert model.predict_proba_one({}) == {"a": 0.5, "b": 0.5}
    else:
        with pytest.raises(NotImplementedError, match="use_probabilities=True"):
            model.predict_proba_one({})


def test_soft_voting_surfaces_an_unsupported_member_at_prediction_time() -> None:
    label_only = multiclass.OneVsOneClassifier(linear_model.LogisticRegression())
    nested = preprocessing.StandardScaler() | label_only
    model = ensemble.VotingClassifier([linear_model.LogisticRegression(), nested])

    with pytest.raises(NotImplementedError, match="OneVsOneClassifier.*predict_proba_one"):
        model.predict_proba_one({})


@pytest.mark.parametrize("model_type", [ensemble.SRPClassifier, ensemble.SRPRegressor])
@pytest.mark.parametrize(("subspace_size", "expected"), [(2, 2), (-2, 3)])
def test_srp_integer_subspace_size(
    model_type: type[ensemble.SRPClassifier | ensemble.SRPRegressor],
    subspace_size: int,
    expected: int,
) -> None:
    model = model_type(n_models=3, subspace_size=subspace_size, seed=42)
    model.learn_one({i: float(i) for i in range(5)}, 0)

    assert len(model) == 3
    for member in model:
        assert member.features is not None
        assert len(member.features) == expected
