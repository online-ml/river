from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar, cast

from river.stats import Var

from .base import SplitCriterion, TargetVariances

VarianceDistribution = TypeVar("VarianceDistribution", bound=Var | TargetVariances)


class VarianceReductionSplitCriterion(SplitCriterion[VarianceDistribution]):
    """Variance Reduction split criterion.

    Often employed in cases where the target variable is continuous (regression tree),
    meaning that use of many other metrics would first require discretization before being applied.

    References
    ----------
    [Wikipedia entry](https://en.wikipedia.org/wiki/Decision_tree_learning#Variance_reduction)

    """

    def __init__(self, min_samples_split: int = 5) -> None:
        super().__init__()
        self.min_samples_split = min_samples_split

    def merit_of_split(
        self, pre_split_dist: VarianceDistribution, post_split_dist: Sequence[VarianceDistribution]
    ) -> float:
        children = cast("Sequence[Var]", post_split_dist)
        for child in children:
            if not child.mean.n >= self.min_samples_split:
                return 0.0

        n = cast(Var, pre_split_dist).mean.n
        merit = self.compute_var(pre_split_dist)
        compute_var = cast("Callable[[Var], float]", self.compute_var)
        for child in children:
            merit -= child.mean.n / n * compute_var(child)
        return merit

    def current_merit(self, dist: VarianceDistribution) -> float:
        return self.compute_var(dist)

    @staticmethod
    def compute_var(dist: VarianceDistribution) -> float:
        return cast(Var, dist).get()

    @staticmethod
    def range_of_merit(pre_split_dist: VarianceDistribution) -> float:
        # The VR values are unbounded, but as we compare the ratio between the attributes' VRs
        # the actual range is between 0 (the second best candidate has a merit of zero) and 1
        # (both compared split candidates have the same merit).
        return 1.0
