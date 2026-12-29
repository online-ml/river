from __future__ import annotations

import typing
from collections.abc import Iterable, Iterator, Mapping

if typing.TYPE_CHECKING:
    from narwhals.stable.v2.typing import IntoDataFrame, IntoSeries

FeatureName = typing.Hashable
RegTarget = float
ClfTarget = bool | str | int
Target = ClfTarget | RegTarget
ClusterPoint: typing.TypeAlias = dict[FeatureName, float]
ClusterCenters: typing.TypeAlias = Mapping[int, ClusterPoint]
LearnTarget = typing.TypeVar("LearnTarget", contravariant=True)
_FeatureDict = typing.TypeVar("_FeatureDict")
_Target = typing.TypeVar("_Target")
_Kwarg = typing.TypeVar("_Kwarg")
Sample: typing.TypeAlias = tuple[_FeatureDict, _Target]
SampleWithKwargs: typing.TypeAlias = tuple[_FeatureDict, _Target, dict[str, _Kwarg]]
Dataset = Iterable[Sample[dict[FeatureName, typing.Any], typing.Any]]
Stream = Iterator[Sample[dict[FeatureName, typing.Any], typing.Any]]


@typing.runtime_checkable
class Transformer(typing.Protocol):
    @property
    def _supervised(self) -> bool: ...

    def transform_one(self, x: dict[FeatureName, typing.Any]) -> dict[FeatureName, typing.Any]: ...


@typing.runtime_checkable
class MiniBatchTransformer(typing.Protocol):
    @property
    def _supervised(self) -> bool: ...

    def transform_many(self, X: IntoDataFrame) -> IntoDataFrame: ...


@typing.runtime_checkable
class UnsupervisedLearner(typing.Protocol):
    def learn_one(self, x: dict[FeatureName, typing.Any]) -> None: ...


@typing.runtime_checkable
class Learner(typing.Protocol[LearnTarget]):
    def learn_one(self, x: dict[FeatureName, typing.Any], y: LearnTarget) -> None: ...


@typing.runtime_checkable
class MiniBatchUnsupervisedLearner(typing.Protocol):
    def learn_many(self, X: IntoDataFrame) -> None: ...


@typing.runtime_checkable
class MiniBatchLearner(typing.Protocol):
    def learn_many(self, X: IntoDataFrame, y: IntoSeries) -> None: ...


@typing.runtime_checkable
class Predictor(typing.Protocol):
    def predict_one(self, x: dict[FeatureName, typing.Any]) -> Target | None: ...


class CentroidClusterer(typing.Protocol):
    @property
    def centers(self) -> ClusterCenters | None: ...

    def predict_one(self, x: dict[FeatureName, typing.Any]) -> int: ...


@typing.runtime_checkable
class ProbabilisticPredictor(typing.Protocol):
    def predict_proba_one(self, x: dict[FeatureName, typing.Any]) -> dict[ClfTarget, float]: ...


@typing.runtime_checkable
class MiniBatchPredictor(typing.Protocol):
    def predict_many(self, X: IntoDataFrame) -> IntoSeries: ...


@typing.runtime_checkable
class MiniBatchProbabilisticPredictor(typing.Protocol):
    def predict_proba_many(self, X: IntoDataFrame) -> IntoDataFrame: ...


# The following protocols enable us to request that objects can be ordered.
# They are equivalent to typeshed's SupportsRichComparison.
class SupportsComparisonGreater(typing.Protocol):
    def __gt__(self, other: typing.Any, /) -> bool: ...


class SupportsComparisonLesser(typing.Protocol):
    def __lt__(self, other: typing.Any, /) -> bool: ...


SupportsComparison = SupportsComparisonGreater | SupportsComparisonLesser
