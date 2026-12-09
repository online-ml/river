from __future__ import annotations

import abc
from collections.abc import Sequence
from typing import Generic, TypeVar

from river.base.typing import ClfTarget, FeatureName
from river.stats import Var

ClassDistribution = dict[ClfTarget, float]
TargetVariances = dict[FeatureName, Var]
RegressionStats = Var | TargetVariances
RegressionTarget = float | dict[FeatureName, float]
Distribution = TypeVar("Distribution")


class SplitCriterion(abc.ABC, Generic[Distribution]):
    """SplitCriterion.

    Abstract class for computing splitting criteria with respect to distributions of class values.
    The split criterion is used as a parameter on decision trees and decision stumps.

    This class should not me instantiated, as none of its methods are implemented.

    """

    def __init__(self) -> None:
        super().__init__()

    @abc.abstractmethod
    def merit_of_split(
        self, pre_split_dist: Distribution, post_split_dist: Sequence[Distribution]
    ) -> float:
        """Compute the merit of splitting for a given distribution before the split and after it.

        Parameters
        ----------
        pre_split_dist
            The target statistics before the split.
        post_split_dist
            the target statistics after the split.

        Returns
        -------
        Value of the merit of splitting
        """

    @abc.abstractmethod
    def current_merit(self, dist: Distribution) -> float:
        """Compute the merit of the distribution.

        Parameters
        ----------
        dist
            The data distribution.

        Returns
        -------
        Value of merit of the distribution according to the splitting criterion
        """

    @staticmethod
    @abc.abstractmethod
    def range_of_merit(pre_split_dist: Distribution) -> float:
        """Compute the range of splitting merit.

        Parameters
        ----------
        pre_split_dist
            The target statistics before the split.

        Returns
        -------
        Value of the range of splitting merit
        """
