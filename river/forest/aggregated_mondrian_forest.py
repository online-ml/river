from __future__ import annotations

import abc
import copy
import random
import typing
from dataclasses import dataclass

from river import base
from river._river_rust.tree import NativeMondrianTreeClassifier, NativeMondrianTreeRegressor
from river.base.typing import ClfTarget
from river.tree.mondrian import MondrianTreeClassifier, MondrianTreeRegressor

if typing.TYPE_CHECKING:
    from river.tree.utils import Features


_TreeT = typing.TypeVar("_TreeT", bound=base.Estimator)
_NativeT = typing.TypeVar("_NativeT")


@dataclass
class _AMFMembers(typing.Generic[_TreeT, _NativeT]):
    trees: list[_TreeT]
    native: tuple[_NativeT, ...] | None = None


class AMFLearner(base.Ensemble[_TreeT], base.Estimator, typing.Generic[_TreeT, _NativeT], abc.ABC):
    """Base class for Aggregated Mondrian Forest classifier and regressors for online learning.

    Parameters
    ----------
    n_estimators
        The number of trees in the forest.
    step
         Step-size for the aggregation weights.
    loss
        The loss used for the computation of the aggregation weights.
    use_aggregation
        Controls if aggregation is used in the trees. It is highly recommended to
        leave it as `True`.
    split_pure
        Controls if nodes that contains only sample of the same class should be
        split ("pure" nodes). Default is `False`, namely pure nodes are not split,
        but `True` can be sometimes better.
    max_nodes
        Maximum number of nodes allowed per tree. No new splits will occur in a tree
        once this limit is reached. If `None`, trees grow without bound. Setting this
        limits memory usage at the cost of potentially less accurate predictions.
    seed
        Random seed for reproducibility.

    Note
    ----
    This class is not intended for end users but for development only.

    """

    def __init__(
        self,
        n_estimators: int = 10,
        step: float = 0.1,
        loss: str = "log",
        use_aggregation: bool = True,
        split_pure: bool = False,
        max_nodes: int | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(iter(()))

        self.n_estimators = n_estimators
        self.step = step
        self.loss = loss
        self.use_aggregation = use_aggregation
        self.split_pure = split_pure
        self.max_nodes = max_nodes
        self.seed = seed

        self._rng = random.Random(self.seed)

    _members: _AMFMembers[_TreeT, _NativeT]

    @property
    def data(self) -> list[_TreeT]:
        self._materialize_members()
        return self._members.trees

    @data.setter
    def data(self, models: list[_TreeT]) -> None:
        if hasattr(self, "_members"):
            self._materialize_members()
        self._members = _AMFMembers(models)

    def __len__(self) -> int:
        return len(self._members.trees)

    def __setstate__(self, state: typing.Any) -> None:
        super().__setstate__(state)
        if "data" in self.__dict__:
            self._members = _AMFMembers(self.__dict__.pop("data"))

    @abc.abstractmethod
    def _materialize_members(self) -> None:
        pass

    @property
    def _is_initialized(self) -> bool:
        """Indicate whether the model has been trained at least once before."""
        return len(self) > 0

    @abc.abstractmethod
    def _initialize_trees(self) -> None:
        """Initialize the forest members."""

    @property
    def _min_number_of_models(self) -> int:
        return 0


class AMFClassifier(
    AMFLearner[MondrianTreeClassifier, NativeMondrianTreeClassifier], base.Classifier
):
    r"""Aggregated Mondrian Forest classifier for online learning.

    This implementation is truly online[^1], in the sense that a single pass is performed, and that
    predictions can be produced anytime.

    Each node in a tree predicts according to the distribution of the labels
    it contains. This distribution is regularized using a "Jeffreys" prior
    with parameter `dirichlet`. For each class with `count` labels in the
    node and `n_samples` samples in it, the prediction of a node is given by

    $\frac{count + dirichlet}{n_{samples} + dirichlet \times n_{classes}}$.

    The prediction for a sample is computed as the aggregated predictions of all the
    subtrees along the path leading to the leaf node containing the sample. The
    aggregation weights are exponential weights with learning rate `step` and log-loss
    when `use_aggregation` is `True`.

    This computation is performed exactly thanks to a context tree weighting algorithm.
    More details can be found in the paper cited in the references below.

    The final predictions are the average class probabilities predicted by each of the
    `n_estimators` trees in the forest.

    By default, this implementation assumes that all feature values are scaled between 0 and 1.
    If you cannot assume the minimum and maximum values for each feature,
    you can use preprocessing.MinMaxScaler as an initial preprocessing step.
    This is important because Mondrian trees are highly sensitive to feature scaling, as
    the distance between a sample and the node's bounding box is calculated as the sum of the distances across all features.

    Parameters
    ----------
    n_estimators
        The number of trees in the forest.
    step
        Step-size for the aggregation weights. Default is 1 for classification with
        the log-loss, which is usually the best choice.
    use_aggregation
        Controls if aggregation is used in the trees. It is highly recommended to
        leave it as `True`.
    dirichlet
        Regularization level of the class frequencies used for predictions in each node. A rule of
        thumb is to set this to `1 / n_classes`, where `n_classes` is the expected number of
        classes which might appear. Default is `dirichlet = 0.5`, which works well for binary
        classification problems.
    split_pure
        Controls if nodes that contains only sample of the same class should be
        split ("pure" nodes). Default is `False`, namely pure nodes are not split,
        but `True` can be sometimes better.
    max_nodes
        Maximum number of nodes allowed per tree. No new splits will occur in a tree
        once this limit is reached. If `None`, trees grow without bound. Setting this
        limits memory usage at the cost of potentially less accurate predictions.
    seed
        Random seed for reproducibility.

    Notes
    -----
    Only log_loss used for the computation of the aggregation weights is supported for now, namely
    the log-loss for multi-class classification.

    Examples
    --------
    >>> from river import datasets
    >>> from river import evaluate
    >>> from river import forest
    >>> from river import metrics
    >>> from river import preprocessing

    >>> dataset = datasets.Bananas()

    >>> model = (
    ...     preprocessing.MinMaxScaler() |
    ...     forest.AMFClassifier(
    ...         n_estimators=10,
    ...         use_aggregation=True,
    ...         dirichlet=0.5,
    ...         seed=1
    ...     )
    ... )

    >>> metric = metrics.Accuracy()

    >>> evaluate.progressive_val_score(dataset, model, metric)
    Accuracy: 84.41%

    References
    ----------
    [^1]: Mourtada, J., Gaïffas, S., & Scornet, E. (2021). AMF: Aggregated Mondrian forests for online
    learning. Journal of the Royal Statistical Society Series B: Statistical Methodology, 83(3), 505-533.

    """

    def __init__(
        self,
        n_estimators: int = 10,
        step: float = 1.0,
        use_aggregation: bool = True,
        dirichlet: float = 0.5,
        split_pure: bool = False,
        max_nodes: int | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            step=step,
            loss="log",
            use_aggregation=use_aggregation,
            split_pure=split_pure,
            max_nodes=max_nodes,
            seed=seed,
        )
        self.dirichlet = dirichlet
        # memory of the classes
        self._classes: set[ClfTarget] = set()

    def _initialize_trees(self) -> None:
        self.data = []
        for _ in range(self.n_estimators):
            tree = MondrianTreeClassifier(
                self.step,
                self.use_aggregation,
                self.dirichlet,
                self.split_pure,
                iteration=0,
                max_nodes=self.max_nodes,
                # We don't want to have the same stochastic scheme for each tree, or it'll break the randomness
                # Hence we introduce a new seed for each, that is derived of the given seed by a deterministic process
                seed=self._rng.randint(0, 9999999),
            )
            self.data.append(tree)

    def _materialize_members(self) -> None:
        if self._members.native is None:
            return

        first = self._members.trees[0]
        assert first._native_adapter is not None
        for tree in self._members.trees:
            tree.iteration = first.iteration
            assert tree._native_model is not None
            tree._n_nodes = tree._native_model.n_nodes()
            tree._classes = self._classes.copy()
            adapter = first._native_adapter if tree is first else copy.copy(first._native_adapter)
            tree._native_adapter = adapter
            tree._class_to_idx = adapter.labels
            tree._idx_to_class = adapter.classes
            tree._native_class_indices = list(range(len(tree._idx_to_class)))
        self._members.native = None

    def learn_one(self, x: Features, y: ClfTarget) -> None:
        self._classes.add(y)
        initialize = not self._is_initialized
        if initialize:
            self._initialize_trees()

        members = self._members.native
        if members is not None:
            tree = self._members.trees[0]
            adapter = tree._native_adapter
            native = tree._native_model
            assert adapter is not None and native is not None
            y_index, _ = adapter.add_label(y)
            native.learn_forest(
                members,
                x,
                adapter.features,
                adapter.feature_names,
                y_index,
                tree.iteration,
                tree.step,
                tree.use_aggregation,
                tree.dirichlet,
                tree.split_pure,
                tree.max_nodes,
            )
            tree.iteration += 1
        else:
            for tree in self:
                tree.learn_one(x, y)
            if initialize and type(self) is AMFClassifier and len(self) > 1:
                native_members = []
                for tree in self._members.trees[1:]:
                    assert tree._native_model is not None
                    native_members.append(tree._native_model)
                self._members.native = tuple(native_members)

    def predict_proba_one(self, x: Features, **kwargs: typing.Any) -> dict[ClfTarget, float]:
        if not self._is_initialized:
            return {}

        members = self._members.native
        if members is not None:
            tree = self._members.trees[0]
            adapter = tree._native_adapter
            native = tree._native_model
            assert adapter is not None and native is not None
            return native.predict_forest(
                members,
                x,
                adapter.features,
                self._classes,
                adapter.labels,
                tree.dirichlet,
                tree.use_aggregation,
                self.n_estimators,
            )

        # initialize the scores
        scores: dict[ClfTarget, float] = {c: 0 for c in self._classes}

        # Simply computes the prediction for each tree and average it
        for tree in self:
            predictions = tree.predict_proba_one(x)
            for c in self._classes:
                scores[c] += predictions[c] / self.n_estimators

        return scores

    @property
    def _multiclass(self) -> bool:
        return True

    @classmethod
    def _unit_test_params(cls) -> typing.Iterator[dict[str, typing.Any]]:
        yield {"n_estimators": 3}
        yield {"n_estimators": 3, "use_aggregation": False}
        yield {"n_estimators": 3, "split_pure": True}


class AMFRegressor(AMFLearner[MondrianTreeRegressor, NativeMondrianTreeRegressor], base.Regressor):
    """Aggregated Mondrian Forest regressor for online learning.

    This algorithm is truly online, in the sense that a single pass is performed, and that
    predictions can be produced anytime.

    Each node in a tree predicts according to the average of the labels it contains.
    The prediction for a sample is computed as the aggregated predictions of all the subtrees
    along the path leading to the leaf node containing the sample. The aggregation weights are
    exponential weights with learning rate `step` using a squared loss when `use_aggregation`
    is `True`.

    This computation is performed exactly thanks to a context tree weighting algorithm.
    More details can be found in the original paper[^1].

    The final predictions are the average of the predictions of each of the
    ``n_estimators`` trees in the forest.

    By default, this implementation assumes that all feature values are scaled between 0 and 1.
    If you cannot assume the minimum and maximum values for each feature,
    you can use preprocessing.MinMaxScaler as an initial preprocessing step.
    This is important because Mondrian trees are highly sensitive to feature scaling, as
    the distance between a sample and the node's bounding box is calculated as the sum of the distances across all features.

    Parameters
    ----------
    n_estimators
        The number of trees in the forest.
    step
        Step-size for the aggregation weights.
    use_aggregation
        Controls if aggregation is used in the trees. It is highly recommended to
        leave it as `True`.
    max_nodes
        Maximum number of nodes allowed per tree. No new splits will occur in a tree
        once this limit is reached. If `None`, trees grow without bound. Setting this
        limits memory usage at the cost of potentially less accurate predictions.
    seed
        Random seed for reproducibility.

    Examples
    --------
    >>> from river import datasets
    >>> from river import evaluate
    >>> from river import forest
    >>> from river import metrics
    >>> from river import preprocessing

    >>> dataset = datasets.TrumpApproval()

    >>> model = (
    ...     preprocessing.MinMaxScaler() |
    ...     forest.AMFRegressor(seed=42)
    ... )

    >>> metric = metrics.MAE()
    >>> evaluate.progressive_val_score(dataset, model, metric)
    MAE: 0.474481

    References
    ----------
    [^1]: Mourtada, J., Gaïffas, S., & Scornet, E. (2021). AMF: Aggregated Mondrian forests for online
    learning. Journal of the Royal Statistical Society Series B: Statistical Methodology, 83(3), 505-533.

    """

    def __init__(
        self,
        n_estimators: int = 10,
        step: float = 1.0,
        use_aggregation: bool = True,
        max_nodes: int | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            step=step,
            loss="least-squares",
            use_aggregation=use_aggregation,
            max_nodes=max_nodes,
            seed=seed,
        )

        self.iteration = 0

    def _initialize_trees(self) -> None:
        """Initialize the forest."""
        self.data = []
        for _ in range(self.n_estimators):
            # We don't want to have the same stochastic scheme for each tree, or it'll break the randomness
            # Hence we introduce a new seed for each, that is derived of the given seed by a deterministic process
            seed = self._rng.randint(0, 9999999)

            tree = MondrianTreeRegressor(
                self.step,
                self.use_aggregation,
                self.iteration,
                max_nodes=self.max_nodes,
                seed=seed,
            )
            self.data.append(tree)

    def _materialize_members(self) -> None:
        if self._members.native is None:
            return

        first = self._members.trees[0]
        assert first._native_adapter is not None
        for tree in self._members.trees:
            tree.iteration = first.iteration
            tree.use_aggregation = first.use_aggregation
            assert tree._native_model is not None
            tree._n_nodes = tree._native_model.n_nodes()
            if tree is not first:
                tree._native_adapter = copy.copy(first._native_adapter)
        self._members.native = None

    def learn_one(self, x: Features, y: float) -> None:
        initialize = not self._is_initialized
        if initialize:
            self._initialize_trees()

        members = self._members.native
        if members is not None:
            tree = self._members.trees[0]
            adapter = tree._native_adapter
            native = tree._native_model
            assert adapter is not None and native is not None
            native.learn_forest(
                members,
                x,
                adapter.features,
                adapter.feature_names,
                y,
                tree.iteration,
                tree.step,
                tree.use_aggregation,
                tree.max_nodes,
            )
            tree.iteration += 1
        else:
            for tree in self:
                tree.learn_one(x, y)
            if initialize and type(self) is AMFRegressor and len(self) > 1:
                native_members = []
                for tree in self._members.trees[1:]:
                    assert tree._native_model is not None
                    native_members.append(tree._native_model)
                self._members.native = tuple(native_members)
        self.iteration += 1

    def predict_one(self, x: Features) -> float:
        if not self._is_initialized:
            return 0.0

        members = self._members.native
        if members is not None:
            tree = self._members.trees[0]
            adapter = tree._native_adapter
            native = tree._native_model
            assert adapter is not None and native is not None
            tree.use_aggregation = self.use_aggregation
            return native.predict_forest(
                members,
                x,
                adapter.features,
                tree.use_aggregation,
                self.n_estimators,
            )

        prediction: float = 0
        for tree in self:
            tree.use_aggregation = self.use_aggregation
            prediction += tree.predict_one(x)
        prediction = prediction / self.n_estimators

        return prediction

    @classmethod
    def _unit_test_params(cls) -> typing.Iterator[dict[str, typing.Any]]:
        yield {"n_estimators": 3}
        yield {"n_estimators": 3, "use_aggregation": False}
