from __future__ import annotations

import random

import pytest

from river import drift, tree
from river.datasets import synth
from river.stats import Var


def get_classification_data():
    return synth.LED(seed=42).take(500)


def get_regression_data():
    return synth.Friedman(seed=42).take(500)


@pytest.mark.parametrize(
    "dataset, model",
    [
        (
            get_classification_data(),
            tree.HoeffdingTreeClassifier(
                leaf_prediction="mc",
                max_size=0.05,
                grace_period=50,
                memory_estimate_period=50,
                splitter=tree.splitter.ExhaustiveSplitter(),
            ),
        ),
        (
            get_classification_data(),
            tree.HoeffdingAdaptiveTreeClassifier(
                leaf_prediction="mc",
                max_size=0.05,
                grace_period=50,
                memory_estimate_period=50,
                splitter=tree.splitter.ExhaustiveSplitter(),
            ),
        ),
        (
            get_classification_data(),
            tree.ExtremelyFastDecisionTreeClassifier(
                leaf_prediction="mc",
                max_size=0.05,
                grace_period=50,
                memory_estimate_period=50,
                splitter=tree.splitter.ExhaustiveSplitter(),
            ),
        ),
    ],
)
def test_memory_usage_class(dataset, model):
    for x, y in dataset:
        model.learn_one(x, y)

    assert model._raw_memory_usage / (2**20) < 0.066


@pytest.mark.parametrize(
    "dataset, model",
    [
        (
            get_regression_data(),
            tree.HoeffdingTreeRegressor(
                leaf_prediction="mean", max_size=0.5, memory_estimate_period=100
            ),
        ),
        (
            get_regression_data(),
            tree.HoeffdingAdaptiveTreeRegressor(
                leaf_prediction="mean", max_size=0.5, memory_estimate_period=100
            ),
        ),
    ],
)
def test_memory_usage_reg(dataset, model):
    for x, y in dataset:
        model.learn_one(x, y)

    assert model._raw_memory_usage / (2**20) < 0.5


def test_memory_usage_multitarget():
    dataset = get_regression_data()

    model = tree.ISOUPTreeRegressor(
        leaf_prediction="mean",
        max_size=0.5,
        memory_estimate_period=100,
    )

    for x, y in dataset:
        # Handcrafted targets
        y_ = {0: y, 1: 2 * y, 2: 3 * y}
        model.learn_one(x, y_)

    assert model._raw_memory_usage / (2**20) < 0.5


def test_efdt_split_reevaluation():
    dataset = synth.SEA(seed=7, variant=2).take(500)

    model = tree.ExtremelyFastDecisionTreeClassifier(
        leaf_prediction="nb",
        grace_period=50,
        min_samples_reevaluate=10,
        split_criterion="hellinger",
        delta=0.1,
    )

    max_depth = -1
    for x, y in dataset:
        model.learn_one(x, y)

        if model.height > max_depth:
            max_depth = model.height

    assert model.height != max_depth


def test_drift_adaptation_hatc():
    rng = random.Random(42)
    dataset = iter(synth.Sine(seed=8, classification_function=0, has_noise=True))

    model = tree.HoeffdingAdaptiveTreeClassifier(
        leaf_prediction="mc",
        grace_period=10,
        drift_detector=drift.ADWIN(0.1),
        delta=0.1,
        drift_window_threshold=2,
        seed=42,
        max_depth=3,
    )

    for i in range(1000):
        if i % 200 == 0 and i > 0:
            dataset = iter(
                synth.Sine(seed=8, classification_function=rng.randint(0, 3), has_noise=False)
            )

        x, y = next(dataset)
        model.learn_one(x, y)

    assert model._n_switch_alternate_trees > 0


def test_drift_adaptation_hatr():
    dataset = synth.Friedman(seed=7).take(1000)

    model = tree.HoeffdingAdaptiveTreeRegressor(
        leaf_prediction="mean",
        grace_period=10,
        delta=0.1,
        drift_detector=drift.ADWIN(0.1),
        drift_window_threshold=10,
        seed=7,
        max_depth=3,
    )

    for i, (x, y) in enumerate(dataset):
        y_ = y
        if i > 500:
            # Emulate an abrupt drift
            y_ = 1.5 * y
        model.learn_one(x, y_)

    assert model._n_alternate_trees > 0


def test_adaptive_classifier_predicts_from_alternate_subtree() -> None:
    model = tree.HoeffdingAdaptiveTreeClassifier(leaf_prediction="mc", seed=42)
    branch = model._branch_selector()
    positive = model._new_leaf({True: 1.0})
    negative = model._new_leaf({False: 1.0})
    root = branch({}, "x", 0.5, 0, positive, negative, drift_detector=model.drift_detector.clone())
    root._alternate_tree = branch(
        {}, "x", 0.5, 0, negative, positive, drift_detector=model.drift_detector.clone()
    )
    model._root = root
    model.classes.update((False, True))

    assert model.predict_proba_one({"x": 0.25}) == {False: 0.5, True: 0.5}


def test_adaptive_regressor_predicts_from_alternate_subtree() -> None:
    model = tree.HoeffdingAdaptiveTreeRegressor(leaf_prediction="mean", seed=42)
    branch = model._branch_selector()
    left = model._new_leaf()
    right = model._new_leaf()
    left.update_stats(2.0, 1.0)
    right.update_stats(8.0, 1.0)
    root = branch(Var(), "x", 0.5, 0, left, right, drift_detector=model.drift_detector.clone())
    root._alternate_tree = branch(
        Var(), "x", 0.5, 0, right, left, drift_detector=model.drift_detector.clone()
    )
    model._root = root

    assert model.predict_one({"x": 0.25}) == 5.0
