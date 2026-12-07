from __future__ import annotations

import pytest

from river import base, dummy, ensemble, stats
from river.base.typing import FeatureName


class RecordingDetector(base.DriftDetector):
    def __init__(self) -> None:
        super().__init__()
        self.values: list[float] = []

    def update(self, x: int | float) -> None:
        self.values.append(x)


@pytest.mark.parametrize(
    ("criterion", "expected"), [("prediction", [4.0, 7.0]), ("error", [0.0, 3.0])]
)
def test_srp_regressor_uses_configured_drift_input(criterion: str, expected: list[float]) -> None:
    model = ensemble.SRPRegressor(
        model=dummy.StatisticRegressor(stats.Mean()),
        n_models=1,
        training_method="subspaces",
        subspace_size=2,
        drift_detection_criteria=criterion,
        drift_detector=RecordingDetector(),
        warning_detector=RecordingDetector(),
        seed=42,
    )
    x: dict[FeatureName, float] = {"a": 0.0, "b": 1.0, "c": 2.0}
    model.learn_one(x, 4.0)

    learner = model[0]
    assert learner.features is not None
    assert len(learner.features) == 2
    learner._trigger_warning(list(x), n_samples_seen=1)
    background = learner._background_learner
    assert background is not None
    assert background.drift_detection_criteria == criterion

    model.learn_one(x, 10.0)

    detector = learner.drift_detector
    assert isinstance(detector, RecordingDetector)
    assert detector.values == expected
