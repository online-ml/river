from __future__ import annotations

import abc
import inspect
from typing import Any, TypeGuard

from . import estimator, typing


class Clusterer(estimator.Estimator):
    """A clustering model."""

    @property
    def _supervised(self) -> bool:
        return False

    @abc.abstractmethod
    def learn_one(self, x: dict[typing.FeatureName, Any]) -> None:
        """Update the model with a set of features `x`.

        Parameters
        ----------
        x
            A dictionary of features.

        """

    @abc.abstractmethod
    def predict_one(self, x: dict[typing.FeatureName, Any]) -> int:
        """Predicts the cluster number for a set of features `x`.

        Parameters
        ----------
        x
            A dictionary of features.

        Returns
        -------
        A cluster number.

        """


def has_centers(model: estimator.Estimator) -> TypeGuard[typing.CentroidClusterer]:
    if not isinstance(model, Clusterer):
        return False

    try:
        inspect.getattr_static(model, "centers")
    except AttributeError:
        return False
    return True
