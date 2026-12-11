from __future__ import annotations

import abc
import typing
from collections.abc import Sequence

from river import base
from river.base.typing import FeatureName

_FeatureKey = typing.TypeVar("_FeatureKey", bound=FeatureName)
_FeatureValue = typing.TypeVar("_FeatureValue")

__all__ = ["Forecaster"]


class Forecaster(base.Estimator):
    @property
    def _supervised(self):
        return True

    @abc.abstractmethod
    def learn_one(self, y: float, x: dict[_FeatureKey, _FeatureValue] | None = None) -> None:
        """Update the model.

        Parameters
        ----------
        y
            In the literature this is called the endogenous variable.
        x
            Optional additional features to learn from. In the literature these are called the
            exogenous variables.

        """
        raise NotImplementedError

    @abc.abstractmethod
    def forecast(
        self, horizon: int, xs: Sequence[dict[_FeatureKey, _FeatureValue] | None] | None = None
    ) -> list[float]:
        """Make a forecast at each step of the given horizon.

        Parameters
        ----------
        horizon
            The number of steps ahead to forecast.
        xs
            The set of optional additional features. If given, then it's length should be equal to
            the horizon.

        """
