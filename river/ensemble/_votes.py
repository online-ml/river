from __future__ import annotations

import math
import statistics
from collections.abc import Iterable
from typing import TypeVar

import numpy as np

from river.base.typing import ClfTarget

_Label = TypeVar("_Label", bound=ClfTarget | None)


def add_votes(totals: dict[_Label, float], votes: Iterable[tuple[_Label, float]]) -> None:
    if not totals:
        totals.update(votes)
        return
    for label, weight in votes:
        totals[label] = totals.get(label, 0.0) + weight


def add_probabilities(
    totals: dict[_Label, float], probabilities: dict[_Label, float], weight: float
) -> None:
    if weight > 0.0 and weight != 1.0:
        for label, probability in probabilities.items():
            totals[label] = totals.get(label, 0.0) + weight * probability
    elif not totals:
        totals.update(probabilities)
    else:
        add_votes(totals, probabilities.items())


def median_prediction(predictions: list[float]) -> float:
    if predictions and all(math.isfinite(value) for value in predictions):
        return statistics.median(predictions)
    return float(np.median(predictions))
