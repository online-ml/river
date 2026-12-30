from __future__ import annotations

import functools

import pytest

from river import anomaly, base, checks, datasets
from river.checks import anomaly as anomaly_checks


class ConstantDetector(base.AnomalyDetector):
    def learn_one(self, x):
        return None

    def score_one(self, x):
        return 0.5


class RankingDetector(base.AnomalyDetector):
    def learn_one(self, x):
        return None

    def score_one(self, x):
        return x["anomalous"]


DATASET = [
    ({"anomalous": 0.0}, False),
    ({"anomalous": 0.0}, False),
    ({"anomalous": 0.0}, False),
    ({"anomalous": 1.0}, True),
    ({"anomalous": 0.0}, False),
]


def test_check_roc_auc_rejects_constant_scores():
    with pytest.raises(AssertionError):
        anomaly_checks.check_roc_auc(ConstantDetector(), DATASET)


def test_check_roc_auc_accepts_ranking_detector():
    anomaly_checks.check_roc_auc(RankingDetector(), DATASET)


def test_local_outlier_factor_check_sample_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(datasets.CreditCard, "take", lambda self, n: range(n))
    lengths = {
        check.func.__name__: len(list(check.keywords["dataset"]))
        for check in checks.yield_checks(anomaly.LocalOutlierFactor())
        if isinstance(check, functools.partial) and "dataset" in check.keywords
    }

    assert lengths["check_emerging_features"] == 250
    assert lengths["check_disappearing_features"] == 250
    assert lengths["check_pickling"] == 250
    assert lengths["check_predict_one_pure"] == 250
    assert lengths["check_roc_auc"] == 1000
    assert lengths["check_bounded_memory_growth"] == 10_000
