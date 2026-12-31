from __future__ import annotations

import math
import pickle
import random

import pytest

from river import datasets, stats, tree
from river.datasets import synth
from river.tree.split_criterion import VarianceReductionSplitCriterion
from river.tree.utils import GradHess, GradHessStats


def get_regression_data():
    return iter(synth.Friedman(seed=42).take(200))


@pytest.mark.parametrize(
    "dataset, splitter",
    [
        (datasets.Phishing(), tree.splitter.ExhaustiveSplitter()),
        (datasets.Phishing(), tree.splitter.HistogramSplitter()),
        (datasets.Phishing(), tree.splitter.GaussianSplitter()),
    ],
)
def test_class_splitter(dataset, splitter):
    model = tree.HoeffdingTreeClassifier(
        splitter=splitter, grace_period=10, leaf_prediction="mc", delta=0.1
    )

    for x, y in dataset:
        model.learn_one(x, y)

    assert model.height > 0


@pytest.mark.parametrize(
    "dataset, splitter",
    [
        (get_regression_data(), tree.splitter.EBSTSplitter()),
        (get_regression_data(), tree.splitter.TEBSTSplitter()),
        (get_regression_data(), tree.splitter.QOSplitter()),
        (get_regression_data(), tree.splitter.QOSplitter(allow_multiway_splits=True)),
    ],
)
def test_reg_splitter(dataset, splitter):
    model = tree.HoeffdingTreeRegressor(
        splitter=splitter, grace_period=20, delta=0.1, leaf_prediction="mean"
    )

    for x, y in dataset:
        model.learn_one(x, y)

    assert model.height > 0


def test_nominal_reg_splitter():
    dataset = synth.Mv(seed=42).take(200)
    model = tree.HoeffdingTreeRegressor(grace_period=10, leaf_prediction="mean")

    for x, y in dataset:
        model.learn_one(x, y)

    assert model.height > 0

    # Evaluates nominal binary splits
    dataset = synth.Mv(seed=42).take(200)
    model = tree.HoeffdingTreeRegressor(grace_period=10, leaf_prediction="mean", binary_split=True)

    for x, y in dataset:
        model.learn_one(x, y)

    assert model.height > 0


@pytest.mark.parametrize("n_bins", [2, 64])
@pytest.mark.parametrize(
    ("repeated", "other"),
    [
        (0.0, -1.0),
        (0.0, 1.0),
        (0.0, math.ulp(0.0)),
        (1.0, math.nextafter(1.0, math.inf)),
        (-1e308, 1e308),
    ],
)
def test_static_quantizer_constant_warm_start(n_bins, repeated, other):
    quantizer = tree.splitter.StaticQuantizer(n_bins=n_bins, warm_start=8)
    expected = GradHessStats()
    for i in range(1024):
        gradients = GradHess(i % 2, 1 + i % 2)
        weight = 1 + i % 2
        quantizer.update(repeated, gradients, weight)
        expected.update(gradients, weight)

    assert len(quantizer) == 1
    assert quantizer._buffer is None
    assert len(quantizer.clone()) == 0

    quantizer.update(other, GradHess(3, 5), 4)
    bins = list(quantizer)
    (constant_threshold, constant), (_, new) = bins if repeated < other else reversed(bins)
    assert constant.total_weight == expected.total_weight
    assert constant.mean.gradient == pytest.approx(expected.mean.gradient)
    assert constant.mean.hessian == pytest.approx(expected.mean.hessian)
    assert constant.covariance == pytest.approx(expected.covariance)
    assert new.total_weight == 4
    assert new.mean.gradient == 3

    clone = quantizer.clone()
    clone.update(repeated, GradHess(1, 1), 2)
    [(threshold, stats)] = clone
    assert threshold == constant_threshold
    assert stats.total_weight == 2


def test_static_quantizer_rebuilds_thresholds_from_saved_buckets():
    quantizer = tree.splitter.StaticQuantizer(n_bins=2, warm_start=2)
    gradients = GradHess(1, 1)
    quantizer.update(0, gradients, 1)
    quantizer.update(1, gradients, 1)
    del quantizer._thresholds

    restored = pickle.loads(pickle.dumps(quantizer))
    restored.update(1, gradients, 1)

    assert [stats.total_weight for _, stats in restored] == [1, 2]


def test_ebst_split_copies_winning_left_distribution() -> None:
    splitter = tree.splitter.EBSTSplitter()
    distribution = stats.Var()
    for x, y in [(0.0, 0.0), (1.0, 10.0)]:
        splitter.update(x, y, 1.0)
        distribution.update(y)

    criterion = VarianceReductionSplitCriterion[stats.Var](min_samples_split=1)
    suggestion = splitter.best_evaluated_split_suggestion(criterion, distribution, "x")
    assert suggestion.split_info == 0.0
    assert suggestion.children_stats is not None
    left, right = suggestion.children_stats

    splitter.update(0.0, 5.0, 1.0)
    assert left.n == right.n == 1.0
    assert left.mean.get() == 0.0
    assert right.mean.get() == 10.0


@pytest.mark.parametrize(
    "splitter_class", [tree.splitter.EBSTSplitter, tree.splitter.TEBSTSplitter]
)
def test_native_ebst_matches_python_after_pruning_and_pickle(splitter_class):
    class PythonSplitter(splitter_class):
        pass

    class CustomCriterion(VarianceReductionSplitCriterion[stats.Var]):
        pass

    native, reference = splitter_class(), PythonSplitter()
    total = stats.Var()
    criterion = VarianceReductionSplitCriterion[stats.Var](min_samples_split=2)
    rng = random.Random(42)

    def compare(current_criterion):
        candidate = native.best_evaluated_split_suggestion(current_criterion, total, "x")
        expected = reference.best_evaluated_split_suggestion(criterion, total, "x")
        assert candidate.merit == expected.merit
        assert candidate.split_info == expected.split_info
        assert type(candidate.split_info) is type(expected.split_info)
        if expected.children_stats:
            for actual, dist in zip(candidate.children_stats, expected.children_stats, strict=True):
                assert (actual.n, actual.mean.get(), actual.get()) == (
                    dist.n,
                    dist.mean.get(),
                    dist.get(),
                )
        return candidate.merit

    for i in range(250):
        x = rng.randint(-40, 40) if i % 2 else round(rng.uniform(-2, 2), 3)
        y = x + rng.random()
        weight = rng.choice([0.0, 0.5, 1.0, 3.0])
        total.update(y, weight)
        native.update(x, y, weight)
        reference.update(x, y, weight)
        if i % 20 == 19:
            merit = compare(criterion)
            for splitter in (native, reference):
                splitter.remove_bad_splits(criterion, 0.9, merit, 0.01, total)
            compare(criterion)
        if i == 100:
            assert native._native is not None
            native = pickle.loads(pickle.dumps(native))

    compare(CustomCriterion(min_samples_split=2))
    assert native._native is None


def test_native_ebst_keeps_large_integral_split_points_distinct():
    splitter = tree.splitter.EBSTSplitter()
    total = stats.Var()
    criterion = VarianceReductionSplitCriterion[stats.Var](min_samples_split=1)
    for x, y in [(2**53, 0.0), (2**53 + 1, 1.0), (2**53 + 2, 1.0)]:
        splitter.update(x, y, 1.0)
        total.update(y)

    suggestion = splitter.best_evaluated_split_suggestion(criterion, total, "x")

    assert suggestion.split_info == 2**53
    assert type(suggestion.split_info) is int
    assert suggestion.children_stats[0].n == 1
