from __future__ import annotations

import typing

from ..utils import do_naive_bayes_prediction
from .htc_nodes import LeafMajorityClass

if typing.TYPE_CHECKING:
    from river.base.typing import ClfTarget, FeatureName
    from river.tree.hoeffding_tree_classifier import HoeffdingTreeClassifier
    from river.tree.last_classifier import LASTClassifier
    from river.tree.split_criterion.base import ClassDistribution
    from river.tree.splitter.base import Splitter
    from river.tree.utils import Features


class LeafMajorityClassWithDetector(LeafMajorityClass):
    """Leaf that always predicts the majority class.

    Parameters
    ----------
    stats
        Initial class observations.
    depth
        The depth of the node.
    splitter
        The numeric attribute observer algorithm used to monitor target statistics
        and perform split attempts.
    change_detector
        Change detector that monitors the leaf error rate or class distribution and
        determines when the leaf will split.
    kwargs
        Other parameters passed to the learning node.
    """

    def __init__(
        self,
        stats: ClassDistribution,
        depth: int,
        splitter: Splitter,
        change_detector: typing.Any,
        **kwargs: typing.Any,
    ) -> None:
        super().__init__(stats, depth, splitter, **kwargs)
        self.change_detector = change_detector

    def learn_one(
        self,
        x: Features,
        y: ClfTarget,
        *,
        w: float = 1,
        tree: HoeffdingTreeClassifier | None = None,
    ) -> None:
        tree = typing.cast("LASTClassifier", tree)
        self.update_stats(y, w)
        if self.is_active():
            if tree.track_error:
                mc_pred = self.prediction(x)
                detector_input = max(mc_pred, key=mc_pred.__getitem__) != y
                self.change_detector.update(detector_input)
            else:
                self.change_detector.update(tree._change_detector_merit(self.stats))
            self.update_splitters(x, y, w, tree.nominal_attributes)


class LeafNaiveBayesWithDetector(LeafMajorityClassWithDetector):
    """Leaf that uses Naive Bayes models.

    Parameters
    ----------
    stats
        Initial class observations.
    depth
        The depth of the node.
    splitter
        The numeric attribute observer algorithm used to monitor target statistics
        and perform split attempts.
    change_detector
        Change detector that monitors the leaf error rate or class distribution and
        determines when the leaf will split.
    kwargs
        Other parameters passed to the learning node.
    """

    def __init__(
        self,
        stats: ClassDistribution,
        depth: int,
        splitter: Splitter,
        change_detector: typing.Any,
        **kwargs: typing.Any,
    ) -> None:
        super().__init__(stats, depth, splitter, change_detector, **kwargs)

    def learn_one(
        self,
        x: Features,
        y: ClfTarget,
        *,
        w: float = 1,
        tree: HoeffdingTreeClassifier | None = None,
    ) -> None:
        tree = typing.cast("LASTClassifier", tree)
        self.update_stats(y, w)
        if self.is_active():
            if tree.track_error:
                nb_pred = self.prediction(x, tree=tree)
                detector_input = max(nb_pred, key=nb_pred.__getitem__) == y
                self.change_detector.update(detector_input)
            else:
                self.change_detector.update(tree._change_detector_merit(self.stats))
            self.update_splitters(x, y, w, tree.nominal_attributes)

    def prediction(
        self, x: Features, *, tree: HoeffdingTreeClassifier | None = None
    ) -> dict[ClfTarget, float]:
        tree = typing.cast("LASTClassifier", tree)
        if self.is_active() and self.total_weight >= tree.nb_threshold:
            return do_naive_bayes_prediction(x, self.stats, self.splitters or {})
        else:
            return super().prediction(x)

    def disable_attribute(self, att_index: FeatureName) -> None:
        """Disable an attribute observer.

        Disabled in Nodes using Naive Bayes, since poor attributes are used in
        Naive Bayes calculation.

        Parameters
        ----------
        att_index
            Attribute index.
        """
        pass


class LeafNaiveBayesAdaptiveWithDetector(LeafMajorityClassWithDetector):
    """Learning node that uses Adaptive Naive Bayes models.

    Parameters
    ----------
    stats
        Initial class observations.
    depth
        The depth of the node.
    splitter
        The numeric attribute observer algorithm used to monitor target statistics
        and perform split attempts.
    change_detector
        Change detector that monitors the leaf error rate or class distribution and
        determines when the leaf will split.
    kwargs
        Other parameters passed to the learning node.
    """

    def __init__(
        self,
        stats: ClassDistribution,
        depth: int,
        splitter: Splitter,
        change_detector: typing.Any,
        **kwargs: typing.Any,
    ) -> None:
        super().__init__(stats, depth, splitter, change_detector, **kwargs)
        self._mc_correct_weight = 0.0
        self._nb_correct_weight = 0.0

    def learn_one(
        self,
        x: Features,
        y: ClfTarget,
        *,
        w: float = 1.0,
        tree: HoeffdingTreeClassifier | None = None,
    ) -> None:
        """Update the node with the provided instance.

        Parameters
        ----------
        x
            Instance attributes for updating the node.
        y
            Instance class.
        w
            The instance's weight.
        tree
            The tree to update.

        """
        tree = typing.cast("LASTClassifier", tree)
        detector_input_mc = 1
        detector_input_nb = 1
        if self.is_active():
            mc_pred = super().prediction(x)
            # Empty node (assume the majority class will be the best option) or majority
            # class prediction is correct
            if len(self.stats) == 0 or max(mc_pred, key=mc_pred.__getitem__) == y:
                self._mc_correct_weight += w
                detector_input_mc = 0
            nb_pred = do_naive_bayes_prediction(x, self.stats, self.splitters or {})
            if len(nb_pred) > 0 and max(nb_pred, key=nb_pred.__getitem__) == y:
                self._nb_correct_weight += w
                detector_input_nb = 0

        self.update_stats(y, w)
        if self.is_active():
            if tree.track_error:
                if self._nb_correct_weight >= self._mc_correct_weight:
                    self.change_detector.update(detector_input_nb)
                else:
                    self.change_detector.update(detector_input_mc)
            else:
                self.change_detector.update(tree._change_detector_merit(self.stats))
            self.update_splitters(x, y, w, tree.nominal_attributes)

    def prediction(
        self, x: Features, *, tree: HoeffdingTreeClassifier | None = None
    ) -> dict[ClfTarget, float]:
        """Get the probabilities per class for a given instance.

        Parameters
        ----------
        x
            Instance attributes.
        tree
            LAST Tree.

        Returns
        -------
        Class votes for the given instance.

        """
        if self.is_active() and self._nb_correct_weight >= self._mc_correct_weight:
            return do_naive_bayes_prediction(x, self.stats, self.splitters or {})
        else:
            return super().prediction(x)

    def disable_attribute(self, att_index: FeatureName) -> None:
        """Disable an attribute observer.

        Disabled in Nodes using Naive Bayes, since poor attributes are used in
        Naive Bayes calculation.

        Parameters
        ----------
        att_index
            Attribute index.
        """
        pass
