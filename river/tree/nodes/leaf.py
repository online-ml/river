from __future__ import annotations

import abc
import numbers
import typing

from ..base import Leaf
from ..utils import BranchFactory

if typing.TYPE_CHECKING:
    from river.base.typing import FeatureName
    from river.tree.split_criterion.base import SplitCriterion
    from river.tree.splitter.base import Splitter
    from river.tree.utils import Features


class HTLeaf(Leaf, abc.ABC):
    """Base leaf class to be used in Hoeffding Trees.

    Parameters
    ----------
    stats
        Target statistics (they differ in classification and regression tasks).
    depth
        The depth of the node
    splitter
        The numeric attribute observer algorithm used to monitor target statistics
        and perform split attempts.
    attributes
        Other parameters passed to the learning node.
    """

    def __init__(
        self, stats: typing.Any, depth: int, splitter: Splitter, **kwargs: typing.Any
    ) -> None:
        super().__init__(**kwargs)
        self.stats = stats
        self.depth = depth

        self.splitter = splitter

        self.splitters: dict[FeatureName, Splitter] | None = {}
        self._disabled_attrs: set[FeatureName] = set()
        self._last_split_attempt_at = self.total_weight

    @property
    @abc.abstractmethod
    def total_weight(self) -> float:
        pass

    def is_active(self) -> bool:
        return self.splitters is not None

    def activate(self) -> None:
        if not self.is_active():
            self.splitters = {}

    def deactivate(self) -> None:
        self.splitters = None

    @property
    def last_split_attempt_at(self) -> float:
        """The weight seen at last split evaluation.

        Returns
        -------
        Weight seen at last split evaluation.
        """
        return self._last_split_attempt_at

    @last_split_attempt_at.setter
    def last_split_attempt_at(self, weight: float) -> None:
        """Set the weight seen at last split evaluation.

        Parameters
        ----------
        weight
            Weight seen at last split evaluation.
        """
        self._last_split_attempt_at = weight

    @staticmethod
    @abc.abstractmethod
    def new_nominal_splitter() -> Splitter:
        pass

    @abc.abstractmethod
    def update_stats(self, y: typing.Any, w: float) -> None:
        pass

    def _iter_features(self, x: Features) -> typing.Iterable[tuple[FeatureName, typing.Any]]:
        """Determine how the input instance is looped through when updating the splitters.

        Parameters
        ----------
        x
            The input instance.
        """
        yield from x.items()

    def update_splitters(
        self,
        x: Features,
        y: typing.Any,
        w: float,
        nominal_attributes: typing.Collection[FeatureName] | None,
    ) -> None:
        splitters = self.splitters
        assert splitters is not None
        for att_id, att_val in self._iter_features(x):
            if att_id in self._disabled_attrs:
                continue

            try:
                splitter = splitters[att_id]
            except KeyError:
                if (
                    nominal_attributes is not None and att_id in nominal_attributes
                ) or not isinstance(att_val, numbers.Number):
                    splitter = self.new_nominal_splitter()
                else:
                    splitter = self.splitter.clone()

                splitters[att_id] = splitter
            splitter.update(att_val, y, w)

    def best_split_suggestions(
        self, criterion: SplitCriterion[typing.Any], tree: typing.Any
    ) -> list[BranchFactory[float]]:
        """Find possible split candidates.

        Parameters
        ----------
        criterion
            The splitting criterion to be used.
        tree
            Decision tree.

        Returns
        -------
        Split candidates.
        """
        best_suggestions = []
        pre_split_dist = self.stats
        if tree.merit_preprune:
            # Add null split as an option
            null_split = BranchFactory()
            best_suggestions.append(null_split)
        assert self.splitters is not None
        for att_id, splitter in self.splitters.items():
            best_suggestion = splitter.best_evaluated_split_suggestion(
                criterion, pre_split_dist, att_id, tree.binary_split
            )
            best_suggestions.append(best_suggestion)

        return best_suggestions

    def disable_attribute(self, att_id: FeatureName) -> None:
        """Disable an attribute observer.

        Parameters
        ----------
        att_id
            Attribute index.

        """
        if self.splitters is not None and att_id in self.splitters:
            del self.splitters[att_id]
            self._disabled_attrs.add(att_id)

    def learn_one(
        self, x: Features, y: typing.Any, *, w: float = 1.0, tree: typing.Any = None
    ) -> None:
        """Update the node with the provided sample.

        Parameters
        ----------
        x
            Sample attributes for updating the node.
        y
            Target value.
        w
            Sample weight.
        tree
            Tree to update.

        Notes
        -----
        This base implementation defines the basic functioning of a learning node.
        All classes overriding this method should include a call to `super().learn_one`
        to guarantee the learning process happens consistently.
        """
        self.update_stats(y, w)
        if self.is_active():
            assert tree is not None
            self.update_splitters(x, y, w, tree.nominal_attributes)

    @abc.abstractmethod
    def prediction(self, x: Features, *, tree: typing.Any = None) -> typing.Any:
        pass

    @abc.abstractmethod
    def calculate_promise(self) -> float:
        """Calculate node's promise.

        Returns
        -------
        int
            A small value indicates that the node has seen more samples of a
            given class than the other classes.

        """
