from __future__ import annotations

import collections
import math
import numbers
import sys
import typing
from collections.abc import Hashable

from river import stats
from river.base.typing import FeatureName

from ..base import Leaf
from ..splitter.base import Quantizer
from ..utils import BranchFactory, GradHess, GradHessMerit, GradHessStats
from .branch import NominalMultiwayBranch, NumericBinaryBranch

if typing.TYPE_CHECKING:
    from river.tree.nodes.branch import DTBranch
    from river.tree.stochastic_gradient_tree import StochasticGradientTree
    from river.tree.utils import Features


class SGTLeaf(Leaf):
    """Leaf Node of the Stochastic Gradient Trees (SGT).

    There is only one type of leaf in SGTs. It handles only gradient and hessian
    information about the target. The tree handles target transformation and encoding.

    Parameters
    ----------
    prediction
        The initial prediction of the leaf.
    depth
        The depth of the leaf in the tree.
    split_params
        Parameters passed to the feature quantizers.
    """

    def __init__(
        self,
        prediction: float = 0.0,
        depth: int = 0,
        split_params: dict[FeatureName, dict[str, typing.Any]] | None = None,
    ) -> None:
        super().__init__()
        self._prediction = prediction
        self.depth = depth

        # Quantizer params are dynamically updated
        self.split_params = (
            split_params if split_params is not None else collections.defaultdict(dict)
        )
        self.last_split_attempt_at = 0.0

        self._split_stats: dict[FeatureName, dict[Hashable, GradHessStats] | Quantizer] = {}
        self._update_stats = GradHessStats()

    def reset(self) -> None:
        self._split_stats = {}
        self._update_stats = GradHessStats()

    @staticmethod
    def is_categorical(
        idx: FeatureName, x_val: object, nominal_attributes: typing.Collection[typing.Hashable]
    ) -> bool:
        return not isinstance(x_val, numbers.Number) or idx in nominal_attributes

    def update(
        self, x: Features, gh: GradHess, sgt: StochasticGradientTree[typing.Any], w: float = 1.0
    ) -> None:
        for idx, x_val in x.items():
            if self.is_categorical(idx, x_val, sgt.nominal_attributes):
                # Update the set of nominal features
                sgt.nominal_attributes.add(idx)
                try:
                    category_stats = typing.cast(
                        "dict[Hashable, GradHessStats]", self._split_stats[idx]
                    )
                except KeyError:
                    category_stats = {}
                    self._split_stats[idx] = category_stats

                try:
                    entry = category_stats[x_val]
                except KeyError:
                    entry = category_stats[x_val] = GradHessStats()
                entry.update(gh, w)
            else:
                try:
                    quantizer = typing.cast(Quantizer, self._split_stats[idx])
                    quantizer.update(x_val, gh, w)
                except KeyError:
                    quantizer = sgt.feature_quantizer.clone(self.split_params[idx])
                    self._split_stats[idx] = quantizer
                    quantizer.update(x_val, gh, w)

        self._update_stats.update(gh, w=w)

    def prediction(self) -> float:
        return self._prediction

    def _eval_categorical_splits(
        self,
        feature_idx: FeatureName,
        candidate: BranchFactory[GradHessMerit],
        sgt: StochasticGradientTree[typing.Any],
    ) -> tuple[BranchFactory[GradHessMerit], bool]:
        skip_candidate = True

        # Nominal attribute has been already used in a previous split
        if feature_idx in sgt._split_features:
            return candidate, skip_candidate

        skip_candidate = False
        candidate.numerical_feature = False
        delta_predictions: dict[Hashable, float] = {}
        candidate.merit.delta_pred = delta_predictions
        all_dlms = stats.Var()

        cat_collection = typing.cast(
            "dict[Hashable, GradHessStats]", self._split_stats[feature_idx]
        )
        candidate.split_info = list(cat_collection.keys())
        for category, category_stats in cat_collection.items():
            dp = self.delta_prediction(category_stats.mean, sgt.lambda_value)

            dlms = category_stats.delta_loss_mean_var(dp)
            delta_predictions[category] = dp

            all_dlms += dlms

        candidate.merit.loss_mean = (
            all_dlms.mean.get() + len(cat_collection) * sgt.gamma / self.total_weight
        )
        candidate.merit.loss_var = all_dlms.get()

        return candidate, skip_candidate

    def _eval_numerical_splits(
        self,
        feature_idx: FeatureName,
        candidate: BranchFactory[GradHessMerit],
        sgt: StochasticGradientTree[typing.Any],
    ) -> tuple[BranchFactory[GradHessMerit], bool]:
        skip_candidate = True
        quantizer = typing.cast(Quantizer, self._split_stats[feature_idx])

        # Get updated quantizer params
        self.split_params[feature_idx].update(quantizer._get_params())

        n_bins = len(quantizer)
        if n_bins == 1:  # Insufficient number of bins to perform splits
            return candidate, skip_candidate

        skip_candidate = False
        candidate.merit.loss_mean = math.inf
        delta_predictions: dict[Hashable, float] = {}
        candidate.merit.delta_pred = delta_predictions

        # Auxiliary gradient and hessian statistics
        left_ghs = GradHessStats()
        left_dlms = stats.Var()
        for thresh, ghs in quantizer:
            left_ghs += ghs
            left_delta_pred = self.delta_prediction(left_ghs.mean, sgt.lambda_value)
            left_dlms += left_ghs.delta_loss_mean_var(left_delta_pred)

            right_ghs = self._update_stats - left_ghs
            right_delta_pred = self.delta_prediction(right_ghs.mean, sgt.lambda_value)
            right_dlms = right_ghs.delta_loss_mean_var(right_delta_pred)

            all_dlms = left_dlms + right_dlms

            loss_mean = all_dlms.mean.get()
            loss_var = all_dlms.get()

            if loss_mean < candidate.merit.loss_mean:
                candidate.merit.loss_mean = loss_mean + 2.0 * sgt.gamma / self.total_weight
                candidate.merit.loss_var = loss_var
                delta_predictions[0] = left_delta_pred
                delta_predictions[1] = right_delta_pred

                candidate.split_info = thresh

        return candidate, skip_candidate

    def find_best_split(
        self, sgt: StochasticGradientTree[typing.Any]
    ) -> BranchFactory[GradHessMerit]:
        best_split = BranchFactory(merit=GradHessMerit())

        # Null split: update the prediction using the new gradient information
        delta_prediction = self.delta_prediction(self._update_stats.mean, sgt.lambda_value)
        best_split.merit.delta_pred = delta_prediction
        dlms = self._update_stats.delta_loss_mean_var(delta_prediction)
        best_split.merit.loss_mean = dlms.mean.get()
        best_split.merit.loss_var = dlms.get()

        for feature_idx in self._split_stats:
            candidate = BranchFactory(merit=GradHessMerit())
            candidate.feature = feature_idx

            if feature_idx in sgt.nominal_attributes:
                candidate, skip_candidate = self._eval_categorical_splits(
                    feature_idx, candidate, sgt
                )
            else:  # Numerical features
                candidate, skip_candidate = self._eval_numerical_splits(feature_idx, candidate, sgt)

            if skip_candidate:
                continue

            if candidate.merit.loss_mean < best_split.merit.loss_mean:
                best_split = candidate

        return best_split

    def apply_split(
        self,
        split: BranchFactory[GradHessMerit],
        p_node: DTBranch | None,
        p_branch: int | None,
        sgt: StochasticGradientTree[typing.Any],
    ) -> None:
        # Null split: update tree prediction and reset learning node
        if split.feature is None:
            self._prediction += typing.cast(float, split.merit.delta_pred)
            sgt._n_node_updates += 1
            self.reset()
            return

        sgt._n_splits += 1
        sgt._split_features.add(split.feature)

        branch = NumericBinaryBranch if split.numerical_feature else NominalMultiwayBranch
        child_depth = self.depth + 1
        leaves = tuple(
            SGTLeaf(
                self._prediction + delta_pred,
                depth=child_depth,
                split_params=self.split_params.copy(),
            )
            for delta_pred in typing.cast("dict[Hashable, float]", split.merit.delta_pred).values()
        )

        new_split = split.assemble(branch, self.split_params.copy(), self.depth, *leaves)

        if p_branch is None:
            sgt._root = new_split
        else:
            assert p_node is not None
            p_node.children[p_branch] = new_split

    @property
    def total_weight(self) -> float:
        return self._update_stats.total_weight

    @property
    def update_stats(self) -> GradHessStats:
        return self._update_stats

    @staticmethod
    def delta_prediction(gh: GradHess, lambda_value: float) -> float:
        # Add small constant value to avoid division by zero
        return -gh.gradient / (gh.hessian + sys.float_info.min + lambda_value)

    def __repr__(self) -> str:
        return str(self.prediction())
