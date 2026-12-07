from __future__ import annotations

from river import anomaly, base


class CountingDetector(base.AnomalyDetector):
    def __init__(self) -> None:
        self.count = 0

    def learn_one(self, x: dict[base.typing.FeatureName, float]) -> None:
        self.count += 1

    def score_one(self, x: dict[base.typing.FeatureName, float]) -> float:
        return 1.0


def test_threshold_filter_updates_detector_when_protection_is_disabled() -> None:
    detector = CountingDetector()
    filter_ = anomaly.ThresholdFilter(detector, threshold=0.5, protect_anomaly_detector=False)
    filter_.learn_one({"x": 1.0})

    assert detector.count == 1
