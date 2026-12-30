from __future__ import annotations

from typing import Any

import pytest

from river import drift


@pytest.mark.parametrize("params", tuple(drift.PageHinkley._unit_test_params()))
def test_page_hinkley_direction(params: dict[str, Any]) -> None:
    for mode, step in (("up", 1.0), ("down", -1.0)):
        detector = drift.PageHinkley(**params)
        detected = False
        for value in [0.0] * 20 + [step] * 20:
            detector.update(value)
            detected |= detector.drift_detected
        assert detected == (detector.mode in (mode, "both"))


@pytest.mark.parametrize("params", tuple(drift.DummyDriftDetector._unit_test_params()))
def test_dummy_drift_detector_trigger(params: dict[str, Any]) -> None:
    detector = drift.DummyDriftDetector(**params)
    first_detection = None
    for t in range(1, 21):
        detector.update(0)
        if detector.drift_detected:
            first_detection = t
            break

    assert first_detection is not None
    if detector.trigger_method == "fixed":
        assert detector.t_0 <= first_detection <= detector.t_0 + detector.w + 1
    clone = detector.clone()
    assert clone.trigger_method == detector.trigger_method
    if detector.dynamic_cloning:
        assert clone.seed != detector.seed
