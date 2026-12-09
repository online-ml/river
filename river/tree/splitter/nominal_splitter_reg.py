from __future__ import annotations

import collections
import typing

from river.stats import Var
from river.tree.split_criterion.base import RegressionStats, RegressionTarget

from ..utils import BranchFactory, combine_stats
from .base import Splitter

if typing.TYPE_CHECKING:
    from river.base.typing import FeatureName, Target
    from river.tree.split_criterion.base import SplitCriterion


class NominalSplitterReg(Splitter):
    """Splitter utilized to monitor nominal features in regression tasks.

    As the monitored feature is nominal, it already has well-defined partitions. Hence,
    this splitter simply keeps the split-enabling target statistics for each incoming
    category.
    """

    def __init__(self) -> None:
        super().__init__()
        self._statistics: dict[typing.Hashable, RegressionStats] = {}
        # The way in which the target statistics are update are selected on the fly.
        # Different strategies are used for univariate and multivariate regression.
        self._update_estimator = self._update_estimator_univariate

    @property
    def is_numeric(self) -> bool:
        return False

    @staticmethod
    def _update_estimator_univariate(estimator: typing.Any, target: typing.Any, w: float) -> None:
        estimator.update(target, w)

    @staticmethod
    def _update_estimator_multivariate(estimator: typing.Any, target: typing.Any, w: float) -> None:
        for t in target:
            estimator[t].update(target[t], w)

    def update(self, att_val: typing.Any, target_val: RegressionTarget, w: float) -> None:
        if att_val is None or w is None:
            return
        else:
            try:
                estimator = self._statistics[att_val]
            except KeyError:
                if isinstance(target_val, dict):  # Multi-target case
                    self._statistics[att_val] = collections.defaultdict(Var)
                    self._update_estimator = self._update_estimator_multivariate
                else:
                    self._statistics[att_val] = Var()
                estimator = self._statistics[att_val]
            self._update_estimator(estimator, target_val, w)

    def cond_proba(self, att_val: typing.Any, target_val: Target) -> float:
        """Not implemented in regression splitters."""
        raise NotImplementedError

    def best_evaluated_split_suggestion(
        self,
        criterion: SplitCriterion[typing.Any],
        pre_split_dist: typing.Any,
        att_idx: FeatureName,
        binary_only: bool,
    ) -> BranchFactory[float]:
        current_best = BranchFactory()
        ordered_feature_values = sorted(
            typing.cast("typing.Iterable[typing.Any]", self._statistics)
        )
        if not binary_only and len(self._statistics) > 2:
            post_split_dist = [self._statistics[k] for k in ordered_feature_values]

            merit = criterion.merit_of_split(pre_split_dist, post_split_dist)
            current_best = BranchFactory(
                merit,
                att_idx,
                ordered_feature_values,
                post_split_dist,
                numerical_feature=False,
                multiway_split=True,
            )

        for att_val in ordered_feature_values:
            actual_dist = self._statistics[att_val]
            remaining_dist = combine_stats(pre_split_dist, actual_dist, subtract=True)
            post_split_dist = [actual_dist, remaining_dist]

            merit = criterion.merit_of_split(pre_split_dist, post_split_dist)

            if merit > current_best.merit:
                current_best = BranchFactory(
                    merit,
                    att_idx,
                    att_val,
                    post_split_dist,
                    numerical_feature=False,
                    multiway_split=False,
                )

        return current_best
