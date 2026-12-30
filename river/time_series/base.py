from __future__ import annotations

import abc
import typing
from collections.abc import Sequence

from river import base

__all__ = ["Forecaster"]

if typing.TYPE_CHECKING:
    _Features = typing.TypeVar("_Features", contravariant=True, default=typing.Any)
else:
    _Features = typing.TypeVar("_Features", contravariant=True)


class Forecaster(base.Estimator, typing.Generic[_Features]):
    @property
    def _supervised(self) -> bool:
        return True

    @abc.abstractmethod
    def learn_one(self, y: float, x: _Features | None = None) -> None:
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
    def forecast(self, horizon: int, xs: Sequence[_Features | None] | None = None) -> list[float]:
        """Make a forecast at each step of the given horizon.

        Parameters
        ----------
        horizon
            The number of steps ahead to forecast.
        xs
            The set of optional additional features. If given, then it's length should be equal to
            the horizon.

        """
