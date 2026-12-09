from __future__ import annotations

import abc
import random
import sys
import typing

from river import stats
from river.tree.splitter import Splitter
from river.tree.utils import BranchFactory

if typing.TYPE_CHECKING:
    from river.base.typing import ClfTarget, FeatureName, Target
    from river.tree.split_criterion.base import SplitCriterion


class RandomSplitter(Splitter):
    def __init__(self, seed: int | None, buffer_size: int) -> None:
        super().__init__()
        self.seed = seed
        self.buffer_size = buffer_size

        self.threshold: float | None = None
        self.stats: dict[int, stats.Var] | dict[int, dict[ClfTarget, float]] | None = None

        self._rng = random.Random(self.seed)
        self._buffer: list[tuple[float, Target, float]] | None = []

    def clone(
        self, new_params: dict[str, typing.Any] | None = None, include_attributes: bool = False
    ) -> typing.Self:
        """Change the behavior of clone to allow copies to have a different rng."""
        new_params = new_params or {}
        new_params["seed"] = self._rng.randint(0, sys.maxsize)
        return super().clone(new_params, include_attributes)

    @abc.abstractmethod
    def _update_stats(self, branch: int, target_val: Target, w: float) -> None:
        pass

    def cond_proba(self, att_val: float | None, class_val: ClfTarget) -> float:
        """Not implemented.

        This attribute observer does not support probability density estimation.
        """
        raise NotImplementedError

    def update(self, att_val: float, target_val: Target, w: float) -> None:
        if self.threshold is None:
            assert self._buffer is not None
            if len(self._buffer) < self.buffer_size:
                self._buffer.append((att_val, target_val, w))
                return

            mn = min(self._buffer, key=lambda t: t[0])[0]
            mx = max(self._buffer, key=lambda t: t[0])[0]

            self.threshold = self._rng.uniform(mn, mx)

            for a, t, w in self._buffer:
                self._update_stats(0 if a <= self.threshold else 1, t, w)
            self._buffer = None

            return

        self._update_stats(0 if att_val <= self.threshold else 1, target_val, w)

    def best_evaluated_split_suggestion(
        self,
        criterion: SplitCriterion[typing.Any],
        pre_split_dist: typing.Any,
        att_idx: FeatureName,
        binary_only: bool,
    ) -> BranchFactory[float]:
        assert self.stats is not None
        post_split_dist = [self.stats[0], self.stats[1]]
        merit = criterion.merit_of_split(pre_split_dist, post_split_dist)

        split_suggestion = BranchFactory(
            merit=merit,
            feature=att_idx,
            split_info=self.threshold,
            children_stats=post_split_dist,
        )

        return split_suggestion


class RegRandomSplitter(RandomSplitter):
    stats: dict[int, stats.Var]

    def __init__(self, seed: int | None, buffer_size: int) -> None:
        super().__init__(seed, buffer_size)
        self.stats = {0: stats.Var(), 1: stats.Var()}

    def _update_stats(self, branch: int, target_val: Target, w: float) -> None:
        self.stats[branch].update(typing.cast(float, target_val), w)

    @property
    def is_target_class(self) -> bool:
        return False
