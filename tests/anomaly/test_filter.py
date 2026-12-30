from __future__ import annotations

import pytest

from river import anomaly


@pytest.mark.parametrize(("protect", "expected_updates"), [(True, 0), (False, 1)])
def test_threshold_filter_updates_detector(protect: bool, expected_updates: int) -> None:
    detector = anomaly.OneClassSVM()
    model = anomaly.ThresholdFilter(detector, threshold=0.0, protect_anomaly_detector=protect)
    model.learn_one({"x": 1.0})

    assert detector.optimizer.n_iterations == expected_updates
