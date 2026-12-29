from __future__ import annotations

import typing

import pytest

from river import drift, dummy, linear_model, rules, stats, tree
from river.base.typing import FeatureName
from river.base.typing import Sample as DatasetSample
from river.datasets import synth
from river.rules import amrules
from river.rules.base import NominalLiteral

if typing.TYPE_CHECKING:
    from collections.abc import Iterator

    from river.datasets.base import Dataset

Sample: typing.TypeAlias = DatasetSample[dict[FeatureName, float] | dict[FeatureName, int], float]

DRIFTING_STREAMS: dict[str, tuple[Dataset[Sample], Dataset[Sample], float]] = {
    "planes2d-then-friedman": (synth.Planes2D(seed=42), synth.Friedman(seed=42), 1.0),
    "friedman-then-scaled-friedman": (synth.Friedman(seed=42), synth.Friedman(seed=43), 10.0),
    "planes2d-then-scaled-planes2d": (synth.Planes2D(seed=42), synth.Planes2D(seed=43), 10.0),
}


def make_model(ordered_rule_set: bool = True) -> rules.AMRules:
    return rules.AMRules(
        n_min=50,
        delta=0.1,
        drift_detector=drift.ADWIN(),
        splitter=tree.splitter.QOSplitter(),
        ordered_rule_set=ordered_rule_set,
    )


def fit_and_score(model: rules.AMRules) -> tuple[float, float, float]:
    samples: list[Sample] = list(synth.Friedman(seed=42).take(1001))
    for x, y in samples[:-1]:
        model.learn_one(x, y)
    return model.anomaly_score(samples[-1][0])


def abrupt_drift(before: Dataset[Sample], after: Dataset[Sample], scale: float) -> Iterator[Sample]:
    yield from before.take(2000)
    drifted: list[Sample] = list(after.take(2000))
    for x, y in drifted:
        yield x, scale * y


def same_hash(rule: amrules.RegRule) -> int:
    return 0


@pytest.mark.parametrize("ordered_rule_set", [True, False], ids=["ordered", "unordered"])
@pytest.mark.parametrize(
    ("before", "after", "scale"), DRIFTING_STREAMS.values(), ids=DRIFTING_STREAMS
)
def test_rules_are_only_dropped_by_drift(
    before: Dataset,
    after: Dataset,
    scale: float,
    ordered_rule_set: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(amrules.RegRule, "__hash__", same_hash)
    model = make_model(ordered_rule_set)
    default_rule = model._default_rule
    n_created = 0

    for x, y in abrupt_drift(before, after, scale):
        model.learn_one(x, y)
        if model._default_rule is not default_rule:
            default_rule = model._default_rule
            n_created += 1

    assert model.n_drifts_detected > 0
    assert len(model._rules) == n_created - model.n_drifts_detected


def test_new_rule_does_not_overwrite_a_live_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    # See https://github.com/online-ml/river/issues/2052
    expected = fit_and_score(make_model())
    monkeypatch.setattr(amrules.RegRule, "__hash__", same_hash)

    assert fit_and_score(make_model()) == expected


def test_nominal_features_with_mean_predictor() -> None:
    model = rules.AMRules(
        n_min=30,
        delta=0.1,
        pred_type="mean",
        drift_detector=drift.ADWIN(),
        splitter=tree.splitter.QOSplitter(),
    )

    for i in range(200):
        cat = "a" if i % 2 == 0 else "b"
        noise = float((i % 7) - 3) * 0.5
        x: dict[FeatureName, float | str] = {"num": float(i % 5), "cat": cat}
        model.learn_one(x, (10.0 if cat == "a" else -10.0) + noise)

    assert len(model) > 1
    assert isinstance(model[0], amrules.RegRule)
    assert isinstance(model[:1], list)
    assert any(isinstance(lit, NominalLiteral) for rule in model[:] for lit in rule.literals)
    assert model.predict_one({"num": 1.0, "cat": "a"}) > model.predict_one({"num": 1.0, "cat": "b"})
    score, std, support = model.anomaly_score({"num": 1.0, "cat": "a"})
    assert isinstance(score, float)
    assert isinstance(std, float)
    assert 0.0 <= support <= 1.0
    assert isinstance(model.debug_one({"num": 1.0, "cat": "a"}), str)


def test_model_pred_type_with_unweighted_regressor() -> None:
    model = rules.AMRules(pred_type="model", pred_model=dummy.StatisticRegressor(stats.Mean()))
    x: dict[FeatureName, float] = {"x": 1.0}

    model.learn_one(x, 0.0)
    model.learn_one(x, 10.0, w=3)

    assert model.predict_one(x) == 7.5


def test_unweighted_regressor_rejects_fractional_weight() -> None:
    model = rules.AMRules(pred_type="model", pred_model=dummy.StatisticRegressor(stats.Mean()))
    x: dict[FeatureName, float] = {"x": 1.0}
    model.learn_one(x, 1.0)

    with pytest.raises(ValueError, match="integer sample weights"):
        model.learn_one(x, 10.0, w=0.5)

    assert model.predict_one(x) == 1.0


@pytest.mark.parametrize("pred_type", ["model", "adaptive"])
def test_native_sample_weights(pred_type: str) -> None:
    model = rules.AMRules(pred_type=pred_type)
    reference = linear_model.LinearRegression()
    x: dict[FeatureName, float] = {"x": 1.0}

    for y, w in [(1.0, 3.0), (0.0, 0.5)]:
        reference.learn_one(x, y, w=w)
        model.learn_one(x, y, w=w)

    assert model.predict_one(x) == pytest.approx(reference.predict_one(x))


def test_keyword_only_sample_weights() -> None:
    predictor = tree.HoeffdingTreeRegressor(leaf_prediction="mean")
    model = rules.AMRules(pred_type="model", pred_model=predictor)
    x: dict[FeatureName, float] = {"x": 1.0}

    model.learn_one(x, 0.0, w=1.5)
    model.learn_one(x, 10.0, w=3.5)

    assert model.predict_one(x) == pytest.approx(7.0)


@pytest.mark.parametrize(
    ("features", "targets", "expected"),
    [
        ([{}] * 8, range(8), 3.5),
        ([{"cat": None}] * 8, range(8), 3.5),
        ([{"cat": "a"}] * 8, range(8), 3.5),
        ([{"cat": "a"}, {"cat": "b"}] * 4, [1.0] * 8, 1.0),
    ],
    ids=["empty", "missing-category", "one-category", "constant-target"],
)
def test_unsplittable_stream_uses_default_rule(
    features: list[dict[FeatureName, object]], targets: typing.Iterable[float], expected: float
) -> None:
    model = rules.AMRules(n_min=4, min_samples_split=2, pred_type="mean")
    for x, y in zip(features, targets, strict=True):
        model.learn_one(x, y)

    assert len(model) == 1
    assert model.predict_one(features[-1]) == expected


def test_rule_expansion_keeps_the_trained_predictor() -> None:
    model = rules.AMRules(n_min=4, min_samples_split=2, pred_type="mean")
    for category, target in [("a", 10.0), ("b", 0.0), ("a", 12.0), ("b", 2.0)]:
        model.learn_one({"cat": category}, target)

    assert len(model) == 2
    predictions = [model.predict_one({"cat": category}) for category in ("a", "b")]
    assert sorted(predictions) == [0.0, 6.0]
