from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Mapping
from typing import Any, cast

from river import base
from river.tree.padded import PaddedBranch, PaddedLeaf, make_padded_tree

__all__ = ["HalfSpaceTrees"]

_Node = PaddedBranch | PaddedLeaf
_Features = Mapping[Any, float]


def _default_limits() -> tuple[float, float]:
    return 0.0, 1.0


def _walk_learn(root: _Node, x: _Features) -> None:
    """Walk root-to-leaf along the path induced by x, incrementing l_mass at each node."""
    node = root
    while type(node) is PaddedBranch:
        node.l_mass += 1
        left, right = node.children
        try:
            go_left = x[node.feature] < node.threshold
        except KeyError:
            go_left = not left.l_mass < right.l_mass
        node = left if go_left else right
    node.l_mass += 1


def _walk_score(root: _Node, x: _Features, size_limit: float) -> float:
    """Walk root-to-leaf accumulating r_mass * 2**depth; stop early when r_mass < size_limit."""
    node = root
    depth_pow = 1
    score: float = 0
    while type(node) is PaddedBranch:
        r = node.r_mass
        score += r * depth_pow
        if r < size_limit:
            return score
        left, right = node.children
        try:
            go_left = x[node.feature] < node.threshold
        except KeyError:
            go_left = not left.l_mass < right.l_mass
        node = left if go_left else right
        depth_pow <<= 1
    score += node.r_mass * depth_pow
    return score


class HalfSpaceTrees(base.AnomalyDetector):
    """Half-Space Trees (HST).

    Half-space trees are an online variant of isolation forests. They work well when anomalies are
    spread out. However, they do not work well if anomalies are packed together in windows.

    By default, this implementation assumes that each feature has values that are comprised
    between 0 and 1. If this isn't the case, then you can manually specify the limits via the
    `limits` argument. If you do not know the limits in advance, then you can use a
    `preprocessing.MinMaxScaler` as an initial preprocessing step.

    The current implementation builds the trees the first time the `learn_one` method is called.
    Therefore, the first `learn_one` call might be slow, whereas subsequent calls will be very fast
    in comparison. In general, the computation time of both `learn_one` and `score_one` scales
    linearly with the number of trees, and exponentially with the height of each tree.

    Note that high scores indicate anomalies, whereas low scores indicate normal observations.

    Parameters
    ----------
    n_trees
        Number of trees to use.
    height
        Height of each tree. Note that a tree of height `h` is made up of `h + 1` levels and
        therefore contains `2 ** (h + 1) - 1` nodes.
    window_size
        Number of observations to use for calculating the mass at each node in each tree.
    limits
        Specifies the range of each feature. By default each feature is assumed to be in
        range `[0, 1]`.
    seed
        Random number seed.

    Examples
    --------
    >>> from river import anomaly

    >>> X = [0.5, 0.45, 0.43, 0.44, 0.445, 0.45, 0.0]
    >>> hst = anomaly.HalfSpaceTrees(
    ...     n_trees=5,
    ...     height=3,
    ...     window_size=3,
    ...     seed=42
    ... )

    >>> for x in X[:3]:
    ...     hst.learn_one({'x': x})  # Warming up

    >>> for x in X:
    ...     features = {'x': x}
    ...     hst.learn_one(features)
    ...     print(f'Anomaly score for x={x:.3f}: {hst.score_one(features):.3f}')
    Anomaly score for x=0.500: 0.107
    Anomaly score for x=0.450: 0.071
    Anomaly score for x=0.430: 0.107
    Anomaly score for x=0.440: 0.107
    Anomaly score for x=0.445: 0.107
    Anomaly score for x=0.450: 0.071
    Anomaly score for x=0.000: 0.853

    The feature values are all comprised between 0 and 1. This is what is assumed by the model
    by default. In the following example, we construct a pipeline that scales the data online
    and ensures that the values of each feature are comprised between 0 and 1.

    >>> from river import compose
    >>> from river import datasets
    >>> from river import metrics
    >>> from river import preprocessing

    >>> model = compose.Pipeline(
    ...     preprocessing.MinMaxScaler(),
    ...     anomaly.HalfSpaceTrees(seed=42)
    ... )

    >>> auc = metrics.ROCAUC()

    >>> for x, y in datasets.CreditCard().take(2500):
    ...     score = model.score_one(x)
    ...     model.learn_one(x)
    ...     auc.update(y, score)

    >>> auc
    ROCAUC: 95.60%

    You can also use the `evaluate.progressive_val_score` function to evaluate the model on a
    data stream.

    >>> from river import evaluate

    >>> model = model.clone()

    >>> evaluate.progressive_val_score(
    ...     dataset=datasets.CreditCard().take(2500),
    ...     model=model,
    ...     metric=metrics.ROCAUC(),
    ...     print_every=1000
    ... )
    [1,000] ROCAUC: 93.54%
    [2,000] ROCAUC: 94.59%
    [2,500] ROCAUC: 95.60%
    ROCAUC: 95.60%

    References
    ----------
    [^1]: [Tan, S.C., Ting, K.M. and Liu, T.F., 2011, June. Fast anomaly detection for streaming data. In Twenty-Second International Joint Conference on Artificial Intelligence.](https://www.ijcai.org/Proceedings/11/Papers/254.pdf)

    """

    def __init__(
        self,
        n_trees: int = 10,
        height: int = 8,
        window_size: int = 250,
        limits: dict[base.typing.FeatureName, tuple[float, float]] | None = None,
        seed: int | None = None,
    ) -> None:
        self.n_trees = n_trees
        self.window_size = window_size
        self.height = height
        self.limits: defaultdict[base.typing.FeatureName, tuple[float, float]] = defaultdict(
            _default_limits
        )
        if limits is not None:
            self.limits.update(limits)
        self.seed = seed
        self.rng = random.Random(seed)

        self.trees: list[_Node] = []
        self._tree_nodes: list[list[_Node]] = []
        self.counter = 0
        self._first_window = True

    @property
    def size_limit(self) -> float:
        """Threshold under which the node search stops during the scoring phase.

        The value .1 is a magic constant indicated in the original paper.

        """
        return 0.1 * self.window_size

    @property
    def _max_score(self) -> int:
        """The largest potential anomaly score."""
        return self.n_trees * self.window_size * ((1 << (self.height + 1)) - 1)

    def learn_one(self, x: _Features) -> None:
        # The trees are built when the first observation comes in
        if not self.trees:
            features = sorted(
                x, key=lambda feature: cast("base.typing.SupportsComparison", feature)
            )
            self.trees = [
                make_padded_tree(
                    limits={i: self.limits[i] for i in features},
                    height=self.height,
                    padding=0.15,
                    rng=self.rng,
                    # kwargs
                    r_mass=0,
                    l_mass=0,
                )
                for _ in range(self.n_trees)
            ]
            # Flat node list per tree, used for the window-pivot step
            self._tree_nodes = [cast("list[_Node]", list(t.iter_dfs())) for t in self.trees]

        # Update each tree
        for t in self.trees:
            _walk_learn(t, x)

        # Pivot the masses if necessary
        self.counter += 1
        if self.counter == self.window_size:
            for nodes in self._tree_nodes:
                for node in nodes:
                    node.r_mass = node.l_mass
                    node.l_mass = 0
            self._first_window = False
            self.counter = 0

    def score_one(self, x: _Features) -> float:
        if self._first_window:
            return 0

        size_limit = 0.1 * self.window_size
        score = 0.0
        for t in self.trees:
            score += _walk_score(t, x, size_limit)

        # Normalize the score between 0 and 1 and flip (high score -> anomaly)
        return 1 - score / self._max_score
