from __future__ import annotations

import functools
import inspect
import types
import typing

from river.stats import Var

from ..splitter import EBSTSplitter
from ..splitter.nominal_splitter_reg import NominalSplitterReg
from .leaf import HTLeaf

if typing.TYPE_CHECKING:
    from river.base import Regressor
    from river.tree.hoeffding_tree_regressor import HoeffdingTreeRegressor
    from river.tree.split_criterion.base import SplitCriterion
    from river.tree.splitter.base import Splitter
    from river.tree.utils import Features


@functools.lru_cache(maxsize=64)
def _supports_sample_weight(method: types.FunctionType) -> bool:
    parameters = tuple(inspect.signature(method).parameters)[1:]
    return "sample_weight" in parameters or "w" in parameters


class RegressionLeaf(HTLeaf):
    @staticmethod
    def new_nominal_splitter() -> Splitter:
        return NominalSplitterReg()

    def manage_memory(
        self,
        criterion: SplitCriterion[typing.Any],
        last_check_ratio: float,
        last_check_vr: float,
        last_check_e: float,
    ) -> None:
        """Trigger Attribute Observers' memory management routines.

        Currently, only `EBSTSplitter` and `TEBSTSplitter` have support to this feature.

        Parameters
        ----------
        criterion
            Split criterion
        last_check_ratio
            The ratio between the second best candidate's merit and the merit of the best
            split candidate.
        last_check_vr
            The best candidate's split merit.
        last_check_e
            Hoeffding bound value calculated in the last split attempt.
        """
        assert self.splitters is not None
        for splitter in self.splitters.values():
            if isinstance(splitter, EBSTSplitter):
                splitter.remove_bad_splits(
                    criterion=criterion,
                    last_check_ratio=last_check_ratio,
                    last_check_vr=last_check_vr,
                    last_check_e=last_check_e,
                    pre_split_dist=self.stats,
                )

    def calculate_promise(self) -> int:
        """Estimate how likely a leaf node is going to be split.

        Uses the node's depth as a heuristic to estimate how likely the leaf is going to become
        a decision node. The deeper the node is in the tree, the more unlikely it is going to be
        split. To cope with the general tree memory management framework, takes the negative of
        the node's depth as return value. In this way, when sorting the tree leaves by their
        "promise value", the deepest nodes are going to be placed at the first positions as
        candidates to be deactivated.


        Returns
        -------
        int
            The smaller the value, the more unlikely the node is going to be split.

        """
        return -self.depth


class LeafMean(RegressionLeaf):
    """Learning Node for regression tasks that always use the average target
        value as response.

    Parameters
    ----------
    stats
        In regression tasks the node keeps an instance of `river.stats.Var` to estimate
        the target's statistics.
    depth
        The depth of the node.
    splitter
        The numeric attribute observer algorithm used to monitor target statistics
        and perform split attempts.
    kwargs
        Other parameters passed to the learning node.
    """

    stats: Var

    def __init__(
        self, stats: Var | None, depth: int, splitter: Splitter, **kwargs: typing.Any
    ) -> None:
        if stats is None:
            # Enforce the usage of Var to keep track of target statistics
            stats = Var()
        super().__init__(stats, depth, splitter, **kwargs)

    def update_stats(self, y: float, w: float) -> None:
        self.stats.update(y, w)

    def prediction(self, x: Features, *, tree: HoeffdingTreeRegressor | None = None) -> float:
        return self.stats.mean.get()

    @property
    def total_weight(self) -> float:
        """Calculate the total weight seen by the node.

        Returns
        -------
        float
            Total weight seen.

        """
        return self.stats.mean.n

    def __repr__(self) -> str:
        return f"{repr(self.stats.mean)} | {repr(self.stats)}" if self.stats else ""


class LeafModel(LeafMean):
    """Learning Node for regression tasks that always use a learning model to provide
        responses.

    Parameters
    ----------
    stats
        In regression tasks the node keeps an instance of `river.stats.Var` to estimate
        the target's statistics.
    depth
        The depth of the node.
    splitter
        The numeric attribute observer algorithm used to monitor target statistics
        and perform split attempts.
    leaf_model
        A `river.base.Regressor` instance used to learn from instances and provide
        responses.
    kwargs
        Other parameters passed to the learning node.
    """

    def __init__(
        self,
        stats: Var | None,
        depth: int,
        splitter: Splitter,
        leaf_model: Regressor,
        **kwargs: typing.Any,
    ) -> None:
        super().__init__(stats, depth, splitter, **kwargs)

        self._leaf_model = leaf_model
        learn = leaf_model.learn_one
        if isinstance(learn, types.MethodType) and isinstance(learn.__func__, types.FunctionType):
            self._model_supports_weights = _supports_sample_weight(learn.__func__)
        else:
            parameters = inspect.signature(learn).parameters
            self._model_supports_weights = "sample_weight" in parameters or "w" in parameters

    def learn_one(
        self, x: Features, y: float, *, w: float = 1.0, tree: HoeffdingTreeRegressor | None = None
    ) -> None:
        super().learn_one(x, y, w=w, tree=tree)

        if self._model_supports_weights:
            typing.cast(
                "typing.Callable[[Features, float, float], None]", self._leaf_model.learn_one
            )(x, y, w)
        else:
            for _ in range(int(w)):
                self._leaf_model.learn_one(x, y)

    def prediction(self, x: Features, *, tree: HoeffdingTreeRegressor | None = None) -> float:
        return self._leaf_model.predict_one(x)


class LeafAdaptive(LeafModel):
    """Learning Node for regression tasks that dynamically selects between predictors and
        might behave as a regression tree node or a model tree node, depending on which predictor
        is the best one.

    Parameters
    ----------
    stats
        In regression tasks the node keeps an instance of `river.stats.Var` to estimate
        the target's statistics.
    depth
        The depth of the node.
    splitter
        The numeric attribute observer algorithm used to monitor target statistics
        and perform split attempts.
    leaf_model
        A `river.base.Regressor` instance used to learn from instances and provide
        responses.
    kwargs
        Other parameters passed to the learning node.
    """

    def __init__(
        self,
        stats: Var | None,
        depth: int,
        splitter: Splitter,
        leaf_model: Regressor,
        **kwargs: typing.Any,
    ) -> None:
        super().__init__(stats, depth, splitter, leaf_model, **kwargs)
        self._fmse_mean = 0.0
        self._fmse_model = 0.0

    def learn_one(
        self, x: Features, y: float, *, w: float = 1.0, tree: HoeffdingTreeRegressor | None = None
    ) -> None:
        assert tree is not None
        pred_mean = self.stats.mean.get()
        pred_model = self._leaf_model.predict_one(x)

        self._fmse_mean = tree.model_selector_decay * self._fmse_mean + (y - pred_mean) ** 2
        self._fmse_model = tree.model_selector_decay * self._fmse_model + (y - pred_model) ** 2

        super().learn_one(x, y, w=w, tree=tree)

    def prediction(self, x: Features, *, tree: HoeffdingTreeRegressor | None = None) -> float:
        if self._fmse_mean < self._fmse_model:  # Act as a regression tree
            return self.stats.mean.get()
        else:  # Act as a model tree
            return super().prediction(x)
