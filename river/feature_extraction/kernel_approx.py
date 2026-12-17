from __future__ import annotations

import collections
import functools
import math
import random
import typing
from collections.abc import Callable, Iterable

from river import base
from river.tree.padded import PaddedBranch, PaddedLeaf, make_padded_tree

__all__ = ["RBFSampler", "RandomTreesEmbedding"]


class RBFSampler(base.Transformer):
    """Extracts random features which approximate an RBF kernel.

    This is a powerful way to give non-linear capacity to linear classifiers. This method is also
    called "random Fourier features" in the literature.

    Parameters
    ----------
    gamma
        RBF kernel parameter in `(-gamma * x^2)`.
    n_components
        Number of samples per original feature. Equals the dimensionality of the computed feature
        space.
    seed
        Random number seed.

    Examples
    --------
    >>> from river import feature_extraction as fx
    >>> from river import linear_model as lm
    >>> from river import optim
    >>> from river import stream

    >>> # XOR function
    >>> X = [[0, 0], [1, 1], [1, 0], [0, 1]]
    >>> Y = [0, 0, 1, 1]

    >>> model = lm.LogisticRegression(optimizer=optim.SGD(.1))

    >>> for x, y in stream.iter_array(X, Y):
    ...     model.learn_one(x, y)
    ...     y_pred = model.predict_one(x)
    ...     print(y, int(y_pred))
    0 0
    0 0
    1 0
    1 1

    >>> model = (
    ...     fx.RBFSampler(seed=3) |
    ...     lm.LogisticRegression(optimizer=optim.SGD(.1))
    ... )

    >>> for x, y in stream.iter_array(X, Y):
    ...     model.learn_one(x, y)
    ...     y_pred = model.predict_one(x)
    ...     print(y, int(y_pred))
    0 0
    0 0
    1 1
    1 1

    References
    ----------
    [^1]: [Rahimi, A. and Recht, B., 2008. Random features for large-scale kernel machines. In Advances in neural information processing systems (pp. 1177-1184](https://people.eecs.berkeley.edu/~brecht/papers/07.rah.rec.nips.pdf)

    """

    def __init__(
        self, gamma: float = 1.0, n_components: int = 100, seed: int | None = None
    ) -> None:
        self.gamma = gamma
        self.n_components = n_components
        self.seed = seed
        self.rng = random.Random(seed)
        self.weights: collections.defaultdict[base.typing.FeatureName, list[float]] = (
            collections.defaultdict(self._random_weights)
        )
        self.offsets = [self.rng.uniform(0, 2 * math.pi) for _ in range(n_components)]

    def _random_weights(self) -> list[float]:
        return [
            math.sqrt(2 * self.gamma) * self.rng.gauss(mu=0, sigma=1)
            for _ in range(self.n_components)
        ]

    def _unit_test_skips(self) -> set[str]:
        # The per-feature weight vectors are lazily populated from a shared RNG
        # in the order features are first seen, so different feature orderings
        # produce different (but equally valid) embeddings.
        return {"check_shuffle_features_no_impact"}

    def transform_one(
        self, x: dict[base.typing.FeatureName, float], y: object = None
    ) -> dict[base.typing.FeatureName, float]:
        return {
            (i, j): math.cos(xi * wj + self.offsets[j])
            for i, xi in x.items()
            for j, wj in enumerate(self.weights[i])
        }


class RandomTreesEmbedding(base.Transformer):
    """Embed samples according to the leaves of random trees.

    This transformer builds an ensemble of totally random trees and encodes each sample with the
    leaf reached in every tree. The output is sparse: exactly one binary feature is active per tree.

    This is the online counterpart of feeding a linear model with random-tree leaf indicators.
    By default, this implementation assumes that each feature has values comprised between 0 and
    1. If this is not the case, then you can manually specify the limits via the `limits`
    argument. If you do not know the limits in advance, then you can use a
    `preprocessing.MinMaxScaler` as an initial preprocessing step.

    The trees are built lazily from the first sample that is observed, either via `transform_one`
    or `learn_one`. If new features appear later in the stream, then the forest is rebuilt so that
    future splits may use them. Unless specified in `limits`, newly observed features are also
    assumed to lie in the range `[0, 1]`.

    Parameters
    ----------
    n_trees
        Number of trees in the ensemble.
    height
        Height of each tree. A tree of height `h` contains `2 ** h` leaves.
    limits
        Specifies the range of each feature. By default each feature is assumed to be in
        range `[0, 1]`. If the feature ranges are unknown beforehand, then use a
        `preprocessing.MinMaxScaler` upstream.
    seed
        Random seed for reproducibility.

    Examples
    --------
    >>> from river import feature_extraction as fx
    >>> from river import linear_model as lm
    >>> from river import optim
    >>> from river import preprocessing

    >>> # The input values are already comprised between 0 and 1.
    >>> embedding = fx.RandomTreesEmbedding(n_trees=3, height=2, seed=42)
    >>> len(embedding.transform_one({'x': 0.3, 'y': 0.7}))
    3

    >>> model = (
    ...     preprocessing.MinMaxScaler() |
    ...     fx.RandomTreesEmbedding(n_trees=5, height=3, seed=42) |
    ...     lm.LogisticRegression(optimizer=optim.SGD(0.1))
    ... )

    References
    ----------
    [^1]: [Geurts, P., Ernst, D., and Wehenkel, L. (2006). Extremely randomized trees. Machine Learning, 63(1), 3-42.](https://link.springer.com/article/10.1007/s10994-006-6226-1)
    [^2]: [scikit-learn random trees embedding](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomTreesEmbedding.html)

    """

    def __init__(
        self,
        n_trees: int = 10,
        height: int = 8,
        limits: dict[base.typing.FeatureName, tuple[float, float]] | None = None,
        seed: int | None = None,
    ) -> None:
        self.n_trees = n_trees
        self.height = height
        self.limits: collections.defaultdict[base.typing.FeatureName, tuple[float, float]] = (
            collections.defaultdict(
                typing.cast(
                    "Callable[[], tuple[float, float]]", functools.partial(tuple, (0.0, 1.0))
                )
            )
        )
        if limits is not None:
            self.limits.update(limits)
        self.seed = seed
        self.rng = random.Random(seed)

        self.trees: list[PaddedBranch | PaddedLeaf] = []
        self._leaf_indices: list[dict[int, int]] = []
        self._features: set[base.typing.FeatureName] = set()

    def _make_trees(self) -> None:
        sort_features = typing.cast(
            "Callable[[Iterable[base.typing.FeatureName]], list[base.typing.FeatureName]]", sorted
        )
        self.trees = [
            make_padded_tree(
                limits={i: self.limits[i] for i in sort_features(self._features)},
                height=self.height,
                padding=0.15,
                rng=self.rng,
                # kwargs
                r_mass=0,
                l_mass=0,
            )
            for _ in range(self.n_trees)
        ]

        self._leaf_indices = []
        for tree in self.trees:
            self._leaf_indices.append({id(leaf): i for i, leaf in enumerate(tree.iter_leaves())})

    def _ensure_initialized(self, x: dict[base.typing.FeatureName, float]) -> None:
        new_features = set(x) - self._features
        if self.trees and not new_features:
            return

        self._features.update(x)
        if not self._features:
            return

        self._make_trees()

    def learn_one(self, x: dict[base.typing.FeatureName, float]) -> None:
        self._ensure_initialized(x)

        for tree in self.trees:
            for node in typing.cast("Iterable[PaddedBranch | PaddedLeaf]", tree.walk(x)):
                node.l_mass += 1

    def transform_one(
        self, x: dict[base.typing.FeatureName, float]
    ) -> dict[base.typing.FeatureName, float]:
        self._ensure_initialized(x)

        features: dict[base.typing.FeatureName, float] = {}
        for tree_id, tree in enumerate(self.trees):
            leaf = tree if isinstance(tree, PaddedLeaf) else tree.traverse(x)
            features[(tree_id, self._leaf_indices[tree_id][id(leaf)])] = 1.0

        return features
