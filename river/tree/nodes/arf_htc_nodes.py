from __future__ import annotations

import random
import typing

from .htc_nodes import LeafMajorityClass, LeafNaiveBayes, LeafNaiveBayesAdaptive
from .leaf import HTLeaf

if typing.TYPE_CHECKING:
    from river.base.typing import FeatureName
    from river.stats import Var
    from river.tree.split_criterion.base import ClassDistribution
    from river.tree.splitter.base import Splitter
    from river.tree.utils import Features


class BaseRandomLeaf(HTLeaf):
    """The Random Learning Node changes the way in which the attribute observers
    are updated (by using subsets of features).

    Parameters
    ----------
    stats
        Initial class observations.
    depth
        The depth of the node.
    splitter
        The numeric attribute observer algorithm used to monitor target statistics
        and perform split attempts.
    max_features
        Number of attributes per subset for each node split.
    rng
        Random number generator.
    kwargs
        Other parameters passed to the learning node.
    """

    def __init__(
        self,
        stats: ClassDistribution | Var | None,
        depth: int,
        splitter: Splitter,
        max_features: int,
        rng: random.Random,
        **kwargs: typing.Any,
    ) -> None:
        super().__init__(stats, depth, splitter, **kwargs)
        self.max_features = max_features
        self.rng = rng
        self.feature_indices: list[FeatureName] = []

    def _iter_features(self, x: Features) -> typing.Iterable[tuple[FeatureName, typing.Any]]:
        # Only a random subset of the features is monitored
        if len(self.feature_indices) == 0:
            self.feature_indices = self._sample_features(x, self.max_features)

        for att_id in self.feature_indices:
            # First check if the feature is available
            if att_id in x:
                yield att_id, x[att_id]

    def _sample_features(self, x: Features, max_features: int) -> list[FeatureName]:
        if len(x) >= max_features:
            return self.rng.sample(sorted(x), k=max_features)
        return sorted(x)


class RandomLeafMajorityClass(BaseRandomLeaf, LeafMajorityClass):
    """ARF learning node that always predicts the majority class.

    Parameters
    ----------
    stats
        Initial class observations.
    depth
        The depth of the node.
    splitter
        The numeric attribute observer algorithm used to monitor target statistics
        and perform split attempts.
    max_features
        Number of attributes per subset for each node split.
    rng
        Random number generator.
    kwargs
        Other parameters passed to the learning node.

    """

    def __init__(
        self,
        stats: ClassDistribution,
        depth: int,
        splitter: Splitter,
        max_features: int,
        rng: random.Random,
        **kwargs: typing.Any,
    ) -> None:
        super().__init__(stats, depth, splitter, max_features, rng, **kwargs)


class RandomLeafNaiveBayes(BaseRandomLeaf, LeafNaiveBayes):
    """ARF Naive Bayes learning node class.

    Parameters
    ----------
    stats
        Initial class observations.
    depth
        The depth of the node.
    splitter
        The numeric attribute observer algorithm used to monitor target statistics
        and perform split attempts.
        Number of attributes per subset for each node split.
    max_features
        Number of attributes per subset for each node split.
    rng
        Random number generator.
    kwargs
        Other parameters passed to the learning node.
    """

    def __init__(
        self,
        stats: ClassDistribution,
        depth: int,
        splitter: Splitter,
        max_features: int,
        rng: random.Random,
        **kwargs: typing.Any,
    ) -> None:
        super().__init__(stats, depth, splitter, max_features, rng, **kwargs)


class RandomLeafNaiveBayesAdaptive(BaseRandomLeaf, LeafNaiveBayesAdaptive):
    """ARF Naive Bayes Adaptive learning node class.

    Parameters
    ----------
    stats
        Initial class observations.
    depth
        The depth of the node.
    splitter
        The numeric attribute observer algorithm used to monitor target statistics
        and perform split attempts.
    max_features
        Number of attributes per subset for each node split.
    rng
        Random number generator.
    kwargs
        Other parameters passed to the learning node.
    """

    def __init__(
        self,
        stats: ClassDistribution,
        depth: int,
        splitter: Splitter,
        max_features: int,
        rng: random.Random,
        **kwargs: typing.Any,
    ) -> None:
        super().__init__(stats, depth, splitter, max_features, rng, **kwargs)
