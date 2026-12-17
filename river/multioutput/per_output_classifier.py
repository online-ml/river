from __future__ import annotations

import collections
import copy
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from river import base, linear_model
from river.base.typing import ClfTarget, FeatureName

if TYPE_CHECKING:
    from river import compose

__all__ = ["PerOutputClassifier"]


class PerOutputClassifier(  # type: ignore[misc]
    base.Wrapper["base.Classifier | compose.Pipeline"],
    base.MultiLabelClassifier,
    collections.UserDict[FeatureName, "base.Classifier | compose.Pipeline"],
):
    """A multi-output model that trains one independent classifier per output.

    This model does not use the prediction of one output as a feature for the next. Each output is
    modelled by its own copy of the base classifier, trained independently. (This is the streaming
    equivalent of scikit-learn's `MultiOutputClassifier`).

    The set of outputs isn't known from the start in a streaming setting, new classifiers are
    instantiated on the fly, one per output key encountered in `y`.

    Parameters
    ----------
    classifier
        A classifier model used for each label.

    Examples
    --------
    >>> import random

    >>> from river import datasets
    >>> from river import feature_selection
    >>> from river import linear_model
    >>> from river import metrics
    >>> from river import multioutput
    >>> from river import preprocessing

    >>> dataset = list(datasets.Yeast())
    >>> random.Random(42).shuffle(dataset)

    >>> model = feature_selection.VarianceThreshold(threshold=0.01)
    >>> model |= preprocessing.StandardScaler()
    >>> model |= multioutput.PerOutputClassifier(
    ...     classifier=linear_model.LogisticRegression(),
    ... )

    >>> metric = metrics.multioutput.MicroAverage(metrics.Jaccard())

    >>> for x, y in dataset:
    ...     y_pred = model.predict_one(x)
    ...     y_pred = {k: y_pred.get(k, False) for k in y}
    ...     metric.update(y, y_pred)
    ...     model.learn_one(x, y)

    >>> metric
    MicroAverage(Jaccard): 41.82%

    """

    def __init__(self, classifier: base.Classifier | compose.Pipeline):
        super().__init__()
        self.classifier = classifier

    @property
    def _wrapped_model(self) -> base.Classifier | compose.Pipeline:
        return self.classifier

    def __getitem__(self, key: FeatureName) -> base.Classifier | compose.Pipeline:
        try:
            return collections.UserDict.__getitem__(self, key)
        except KeyError:
            collections.UserDict.__setitem__(self, key, copy.deepcopy(self.classifier))
            return self[key]

    @classmethod
    def _unit_test_params(cls) -> Iterator[dict[str, Any]]:
        yield {"classifier": linear_model.LogisticRegression()}

    @property
    def _multiclass(self) -> bool:
        return self.classifier._multiclass

    def learn_one(
        self, x: dict[FeatureName, Any], y: dict[FeatureName, bool], **kwargs: Any
    ) -> None:
        for o, y_o in y.items():
            self[o].learn_one(x, y_o, **kwargs)

    def predict_one(
        self, x: dict[FeatureName, Any], **kwargs: Any
    ) -> dict[FeatureName, ClfTarget | None]:
        return {o: clf.predict_one(x, **kwargs) for o, clf in self.items()}

    def predict_proba_one(
        self, x: dict[FeatureName, Any], **kwargs: Any
    ) -> dict[FeatureName, dict[ClfTarget, float]]:
        return {o: clf.predict_proba_one(x, **kwargs) for o, clf in self.items()}
