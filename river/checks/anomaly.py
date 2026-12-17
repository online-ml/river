from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from river.base import AnomalyDetector
    from river.base.typing import ClfTarget, FeatureName, Sample


def check_roc_auc(
    anomaly_detector: AnomalyDetector,
    dataset: Iterable[Sample[dict[FeatureName, Any], ClfTarget]],
) -> None:
    """A detector should rank anomalies above normal points (ROC AUC > 50%).

    Each sample is scored *before* it is learned (prequential evaluation), so the detector is
    never asked to score a point it has already memorised — which would leak the label and
    inflate the score.
    """  # noqa: D401
    from sklearn import metrics

    scores = []
    labels = []

    for x, y in dataset:
        scores.append(anomaly_detector.score_one(x))
        anomaly_detector.learn_one(x)
        labels.append(y)

    assert metrics.roc_auc_score(labels, scores) > 0.5
