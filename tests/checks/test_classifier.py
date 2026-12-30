from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import pytest

from river import base
from river.base.typing import ClfTarget, FeatureName, Sample
from river.checks import clf

_Features = dict[FeatureName, Any]
_Check = Callable[[base.Classifier, Iterable[Sample[_Features, ClfTarget]]], None]
_ROWS: tuple[Sample[_Features, ClfTarget], ...] = (({}, False), ({}, True), ({}, True))


class _StopsPredictingProbabilities(base.Classifier):
    def __init__(self) -> None:
        self.learned = 0

    def learn_one(self, x: _Features, y: ClfTarget) -> None:
        self.learned += 1

    def predict_proba_one(self, x: _Features, **kwargs: Any) -> dict[ClfTarget, float]:
        if self.learned >= 2:
            raise NotImplementedError("probabilities failed after learning")
        return {False: 0.5, True: 0.5}


class _StopsLearning(_StopsPredictingProbabilities):
    def learn_one(self, x: _Features, y: ClfTarget) -> None:
        raise NotImplementedError("learning failed")


@pytest.mark.parametrize("check", [clf.check_predict_proba_one, clf.check_predict_proba_one_binary])
def test_classifier_checks_propagate_late_probability_errors(check: _Check) -> None:
    with pytest.raises(NotImplementedError, match="probabilities failed after learning"):
        check(_StopsPredictingProbabilities(), _ROWS)


@pytest.mark.parametrize(
    "check",
    [
        clf.check_predict_proba_one,
        clf.check_predict_proba_one_binary,
        clf.check_classifier_tracks_seen_labels,
    ],
)
def test_classifier_checks_propagate_learning_errors(check: _Check) -> None:
    with pytest.raises(NotImplementedError, match="learning failed"):
        check(_StopsLearning(), _ROWS)
