from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

class _ClassifierTags:
    multi_class: bool

class _Tags:
    classifier_tags: _ClassifierTags | None

class BaseEstimator:
    def get_params(self, deep: bool = True) -> dict[str, object]: ...
    def set_params(self, **params: object) -> Self: ...
    def __sklearn_tags__(self) -> object: ...

class ClassifierMixin:
    def score(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> float: ...

class RegressorMixin:
    def score(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> float: ...

class ClusterMixin:
    def fit_predict(
        self, X: ArrayLike, y: ArrayLike | None = None, **kwargs: object
    ) -> NDArray[np.int32]: ...

class TransformerMixin:
    def fit_transform(
        self, X: ArrayLike, y: ArrayLike | None = None, **fit_params: object
    ) -> NDArray[Any]: ...
