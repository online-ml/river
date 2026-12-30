from __future__ import annotations

import copy
import pickle
import random

import pytest
from sklearn.metrics import roc_auc_score

from river import metrics, utils


@pytest.mark.parametrize("decimals", [None, 1, -1])
@pytest.mark.parametrize("window_size", [None, 2, 17])
def test_roc_auc_matches_batch(decimals, window_size):
    rng = random.Random(42)
    if window_size is None:
        metric = metrics.ROCAUC(pos_val="yes", decimals=decimals)
    else:
        metric = utils.Rolling(
            metrics.ROCAUC, window_size=window_size, pos_val="yes", decimals=decimals
        )
    labels, scores, weights = [], [], []
    for _ in range(150):
        label = rng.choice([False, True])
        score = rng.choice([-0.0, 0.0, 0.51, 0.52, rng.uniform(-5.0, 5.0)])
        weight = rng.choice([0.0, 0.1, 0.2, 0.75, 2.0])
        metric.update("yes" if label else "no", {"yes": score}, w=weight)
        labels.append(label)
        scores.append(score if decimals is None else round(score, decimals))
        weights.append(weight)

        start = 0 if window_size is None else max(0, len(labels) - window_size)
        if len({y for y, w in zip(labels[start:], weights[start:]) if w}) == 2:
            expected = roc_auc_score(labels[start:], scores[start:], sample_weight=weights[start:])
        else:
            expected = 0.0
        assert metric.get() == pytest.approx(expected, abs=1e-12)


def test_roc_auc_revert_repeated_scores():
    metric = metrics.ROCAUC()
    for weight in (0.1, 0.2, 0.4):
        metric.update(True, 0.5, w=weight)
    metric.update(False, 1.0)
    metric.update(True, 2.0, w=0.01)
    assert metric.get() < 0.02
    for weight in (0.4, 0.1, 0.2):
        metric.revert(True, 0.5, w=weight)
    assert metric.get() == 1.0
    metric.revert(False, 1.0)
    assert metric.get() == 0.0


@pytest.mark.parametrize("weight", [1e-200, 1e200])
def test_roc_auc_invariant_to_weight_scale(weight):
    metric = metrics.ROCAUC()
    metric.update(False, 0.5, w=weight)
    metric.update(True, 0.5, w=weight)
    assert metric.get() == 0.5
    metric.update(True, 0.6, w=weight)
    assert metric.get() == 0.75


def test_roc_auc_recovers_small_weight_after_revert():
    metric = metrics.ROCAUC()
    metric.update(False, 0.5)
    metric.update(True, 0.75, w=1e20)
    metric.update(True, 0.75)
    metric.revert(True, 0.75, w=1e20)
    assert metric.get() == 1.0


@pytest.mark.parametrize("duplicate", [copy.deepcopy, lambda obj: pickle.loads(pickle.dumps(obj))])
def test_roc_auc_copy_preserves_state(duplicate):
    metric = metrics.ROCAUC(decimals=2)
    metric.update(False, 0.51)
    metric.update(True, 0.514)
    cloned = duplicate(metric)
    assert cloned.get() == 0.5
    cloned.update(True, 0.8)
    assert cloned.get() == 0.75
    assert metric.get() == 0.5


def test_roc_auc_preserves_explicit_legacy_thresholds():
    exact = metrics.ROCAUC(pos_val=False)
    with pytest.warns(DeprecationWarning, match="n_thresholds"):
        thresholded = metrics.ROCAUC(10, False)
    for metric in (exact, thresholded):
        metric.update(True, {False: 0.505})
        metric.update(False, {False: 0.510})
    assert exact.get() == 1.0
    assert thresholded.get() == 0.5
    thresholded.revert(False, {False: 0.510})
    assert thresholded.get() == 0.0


@pytest.mark.parametrize(("negative", "positive"), [(0.5, 0.5), (0.0, -0.0)])
def test_rolling_roc_auc_ties(negative, positive):
    metric = utils.Rolling(metrics.ROCAUC, window_size=2)
    metric.update(False, negative)
    metric.update(True, positive)
    assert metric.get() == 0.5
    metric.update(False, 1.0)
    assert metric.get() == 0.0
