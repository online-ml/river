from __future__ import annotations

from collections.abc import Iterable
from typing import TypeVar

from river.base.typing import ClfTarget

_Label = TypeVar("_Label", bound=ClfTarget | None)


def add_votes(totals: dict[_Label, float], votes: Iterable[tuple[_Label, float]]) -> None:
    if not totals:
        totals.update(votes)
        return
    for label, weight in votes:
        totals[label] = totals.get(label, 0.0) + weight
