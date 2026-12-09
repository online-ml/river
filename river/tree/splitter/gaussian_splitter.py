from __future__ import annotations

import math
import typing

from river.base.typing import ClfTarget
from river.proba import Gaussian

from ..utils import BranchFactory
from .base import Splitter

if typing.TYPE_CHECKING:
    from river.base.typing import FeatureName
    from river.tree.split_criterion.base import ClassDistribution, SplitCriterion


class GaussianSplitter(Splitter):
    """Numeric attribute observer for classification tasks that is based on
    Gaussian estimators.

    The distribution of each class is approximated using a Gaussian distribution. Hence,
    the probability density function can be easily calculated.


    Parameters
    ----------
    n_splits
        The number of partitions to consider when querying for split candidates.
    """

    def __init__(self, n_splits: int = 10) -> None:
        super().__init__()
        self._min_per_class: dict[ClfTarget, float] = {}
        self._max_per_class: dict[ClfTarget, float] = {}
        self._att_dist_per_class: dict[ClfTarget, Gaussian] = {}
        self.n_splits = n_splits

    def update(self, att_val: float | None, target_val: ClfTarget, w: float) -> None:
        if att_val is None:
            return
        else:
            try:
                val_dist = self._att_dist_per_class[target_val]
                if att_val < self._min_per_class[target_val]:
                    self._min_per_class[target_val] = att_val
                if att_val > self._max_per_class[target_val]:
                    self._max_per_class[target_val] = att_val
            except KeyError:
                val_dist = Gaussian()
                self._att_dist_per_class[target_val] = val_dist
                self._min_per_class[target_val] = att_val
                self._max_per_class[target_val] = att_val

            val_dist.update(att_val, w)

    def cond_proba(self, att_val: float, target_val: ClfTarget) -> float:
        if target_val in self._att_dist_per_class:
            obs = self._att_dist_per_class[target_val]
            return obs(att_val)
        else:
            return 0.0

    def cond_log_proba(self, att_val: float, target_val: ClfTarget) -> float:
        if target_val in self._att_dist_per_class:
            return self._att_dist_per_class[target_val].log_pdf(att_val)
        return -math.inf

    def best_evaluated_split_suggestion(
        self,
        criterion: SplitCriterion[ClassDistribution],
        pre_split_dist: ClassDistribution,
        att_idx: FeatureName,
        binary_only: bool,
    ) -> BranchFactory[float]:
        best_suggestion = BranchFactory()
        suggested_split_values = self._split_point_suggestions()
        for split_value in suggested_split_values:
            post_split_dist = self._class_dists_from_binary_split(split_value)
            merit = criterion.merit_of_split(pre_split_dist, post_split_dist)
            if merit > best_suggestion.merit:
                best_suggestion = BranchFactory(merit, att_idx, split_value, post_split_dist)

        return best_suggestion

    def _split_point_suggestions(self) -> list[float]:
        suggested_split_values = []
        min_value = math.inf
        max_value = -math.inf
        for k, estimator in self._att_dist_per_class.items():
            if self._min_per_class[k] < min_value:
                min_value = self._min_per_class[k]
            if self._max_per_class[k] > max_value:
                max_value = self._max_per_class[k]
        if min_value < math.inf:
            bin_size = max_value - min_value
            bin_size /= self.n_splits + 1.0
            for i in range(self.n_splits):
                split_value = min_value + (bin_size * (i + 1))
                if min_value < split_value < max_value:
                    suggested_split_values.append(split_value)
        return suggested_split_values

    def _class_dists_from_binary_split(self, split_value: float) -> list[ClassDistribution]:
        lhs_dist = {}
        rhs_dist = {}
        for k, estimator in self._att_dist_per_class.items():
            if split_value < self._min_per_class[k]:
                rhs_dist[k] = estimator.n_samples
            elif split_value >= self._max_per_class[k]:
                lhs_dist[k] = estimator.n_samples
            else:
                lhs_dist[k] = estimator.cdf(split_value) * estimator.n_samples
                rhs_dist[k] = estimator.n_samples - lhs_dist[k]
        return [lhs_dist, rhs_dist]
