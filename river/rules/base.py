from __future__ import annotations

import abc
from typing import Any

from river.base.typing import FeatureName


class Literal:
    __slots__ = "on", "at", "neg"

    on: FeatureName
    at: Any
    neg: bool

    def __init__(self, on: FeatureName, at: Any, neg: bool = False) -> None:
        self.on = on
        self.at = at
        self.neg = neg

    @abc.abstractmethod
    def __call__(self, x: dict[FeatureName, Any]) -> bool:
        pass

    @abc.abstractmethod
    def describe(self) -> str:
        pass


class NumericLiteral(Literal):
    __slots__ = ()

    at: float

    def __init__(self, on: FeatureName, at: float, neg: bool) -> None:
        super().__init__(on, at, neg)

    def __call__(self, x: dict[FeatureName, Any]) -> bool:
        if self.on in x:
            if not self.neg:
                return bool(x[self.on] <= self.at)
            else:
                return bool(x[self.on] > self.at)

        return False

    def describe(self) -> str:
        if not self.neg:
            return f"{self.on} ≤ {self.at:.4f}"
        else:
            return f"{self.on} > {self.at:.4f}"


class NominalLiteral(Literal):
    __slots__ = ()

    def __init__(self, on: FeatureName, at: Any, neg: bool) -> None:
        super().__init__(on, at, neg)

    def __call__(self, x: dict[FeatureName, Any]) -> bool:
        if self.on in x:
            if not self.neg:
                return bool(x[self.on] == self.at)
            else:
                return bool(x[self.on] != self.at)

        return False

    def describe(self) -> str:
        if not self.neg:
            return f"{self.on} = {self.at}"
        else:
            return f"{self.on} ≠ {self.at}"
