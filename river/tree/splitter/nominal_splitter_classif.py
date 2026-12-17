from __future__ import annotations

import collections
import typing

from ..utils import BranchFactory
from .base import Splitter

if typing.TYPE_CHECKING:
    from river.base.typing import ClfTarget, FeatureName
    from river.tree.split_criterion.base import ClassDistribution, SplitCriterion


class NominalSplitterClassif(Splitter):
    """Splitter utilized to monitor nominal features in classification tasks.

    As the monitored feature is nominal, it already has well-defined partitions. Hence,
    this splitter uses dictionary structures to keep class counts for each incoming category.
    """

    def __init__(self) -> None:
        super().__init__()
        self._total_weight_observed = 0.0
        self._missing_weight_observed = 0.0
        self._att_dist_per_class: dict[ClfTarget, dict[typing.Hashable, float]] = (
            collections.defaultdict(dict)
        )
        self._att_values: set[typing.Hashable] = set()

    @property
    def is_numeric(self) -> bool:
        return False

    def update(self, att_val: typing.Any, target_val: ClfTarget, w: float) -> None:
        if att_val is None:
            self._missing_weight_observed += w
        else:
            self._att_values.add(att_val)

            try:
                self._att_dist_per_class[target_val][att_val] += w
            except KeyError:
                self._att_dist_per_class[target_val][att_val] = w

        self._total_weight_observed += w

    def cond_proba(self, att_val: typing.Any, target_val: ClfTarget) -> float:
        class_dist = self._att_dist_per_class[target_val]

        if att_val not in class_dist:
            return 0.0

        value = class_dist[att_val]
        try:
            return value / sum(class_dist.values())
        except ZeroDivisionError:
            return 0.0

    def best_evaluated_split_suggestion(
        self,
        criterion: SplitCriterion[ClassDistribution],
        pre_split_dist: ClassDistribution,
        att_idx: FeatureName,
        binary_only: bool,
    ) -> BranchFactory[float]:
        best_suggestion = BranchFactory()

        if not binary_only:
            post_split_dist = self._class_dist_from_multiway_split()
            merit = criterion.merit_of_split(pre_split_dist, post_split_dist)

            best_suggestion = BranchFactory(
                merit,
                att_idx,
                sorted(typing.cast(typing.Iterable[typing.Any], self._att_values)),
                post_split_dist,
                numerical_feature=False,
                multiway_split=True,
            )

        for att_val in self._att_values:
            post_split_dist = self._class_dist_from_binary_split(att_val)
            merit = criterion.merit_of_split(pre_split_dist, post_split_dist)
            if best_suggestion is None or merit > best_suggestion.merit:
                best_suggestion = BranchFactory(
                    merit,
                    att_idx,
                    att_val,
                    post_split_dist,
                    numerical_feature=False,
                    multiway_split=False,
                )

        return best_suggestion

    def _class_dist_from_multiway_split(self) -> list[ClassDistribution]:
        resulting_dist: dict[typing.Hashable, ClassDistribution] = {}
        for class_val, att_dist in self._att_dist_per_class.items():
            for att_val, weight in att_dist.items():
                if att_val not in resulting_dist:
                    resulting_dist[att_val] = {}
                if class_val not in resulting_dist[att_val]:
                    resulting_dist[att_val][class_val] = 0.0
                resulting_dist[att_val][class_val] += weight

        sorted_keys = sorted(typing.cast(typing.Iterable[typing.Any], resulting_dist.keys()))
        distributions = [dict(sorted(resulting_dist[k].items())) for k in sorted_keys]
        return distributions

    def _class_dist_from_binary_split(self, val_idx: typing.Hashable) -> list[ClassDistribution]:
        equal_dist = {}
        not_equal_dist = {}
        for class_val, att_dist in self._att_dist_per_class.items():
            for att_val, weight in att_dist.items():
                if att_val == val_idx:
                    if class_val not in equal_dist:
                        equal_dist[class_val] = 0.0
                    equal_dist[class_val] += weight
                else:
                    if class_val not in not_equal_dist:
                        not_equal_dist[class_val] = 0.0
                    not_equal_dist[class_val] += weight
        return [equal_dist, not_equal_dist]
