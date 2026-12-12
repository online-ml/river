from __future__ import annotations

from collections.abc import Iterator
from typing import Generic, Literal, TypeVar, cast, overload

from river import stream
from river.base.typing import FeatureName, Sample, SampleWithKwargs

from . import base

_Features = dict[FeatureName, object]
_Rating = Sample[_Features, float]
_UnpackedRating = SampleWithKwargs[_Features, float, str]
_Unpack = TypeVar("_Unpack", bound=bool)


class MovieLens100K(base.RemoteDataset[_Rating | _UnpackedRating], Generic[_Unpack]):
    """MovieLens 100K dataset.

    MovieLens datasets were collected by the GroupLens Research Project at the University of
    Minnesota. This dataset consists of 100,000 ratings (1-5) from 943 users on 1682 movies. Each
    user has rated at least 20 movies. User and movie information are provided. The data was
    collected through the MovieLens web site (movielens.umn.edu) during the seven-month period from
    September 19th, 1997 through April 22nd, 1998.

    Parameters
    ----------
    unpack_user_and_item
        Whether or not the user and item should be extracted from the context and included as extra
        keyword arguments.

    References
    ----------
    [^1]: [The MovieLens Datasets: History and Context](http://dx.doi.org/10.1145/2827872)

    """

    @overload
    def __init__(
        self: MovieLens100K[Literal[False]], unpack_user_and_item: Literal[False] = False
    ) -> None: ...

    @overload
    def __init__(
        self: MovieLens100K[Literal[True]], unpack_user_and_item: Literal[True]
    ) -> None: ...

    @overload
    def __init__(self: MovieLens100K[bool], unpack_user_and_item: bool) -> None: ...

    def __init__(self, unpack_user_and_item: bool = False) -> None:
        super().__init__(
            n_samples=100_000,
            n_features=10,
            task=base.REG,
            url="https://maxhalford.github.io/files/datasets/ml_100k.zip",
            size=11_057_876,
            filename="ml_100k.csv",
        )
        self.unpack_user_and_item = cast(_Unpack, unpack_user_and_item)

    @overload
    def __iter__(self: MovieLens100K[Literal[False]]) -> Iterator[_Rating]: ...

    @overload
    def __iter__(self: MovieLens100K[Literal[True]]) -> Iterator[_UnpackedRating]: ...

    @overload
    def __iter__(self) -> Iterator[_Rating | _UnpackedRating]: ...

    def __iter__(self) -> Iterator[_Rating | _UnpackedRating]:
        return super().__iter__()

    @overload
    def take(self: MovieLens100K[Literal[False]], k: int) -> Iterator[_Rating]: ...

    @overload
    def take(self: MovieLens100K[Literal[True]], k: int) -> Iterator[_UnpackedRating]: ...

    @overload
    def take(self, k: int) -> Iterator[_Rating | _UnpackedRating]: ...

    def take(self, k: int) -> Iterator[_Rating | _UnpackedRating]:
        return super().take(k)

    def _iter(self) -> Iterator[_Rating | _UnpackedRating]:
        X_y = stream.iter_csv(
            self.path,
            target="rating",
            converters={
                "timestamp": int,
                "release_date": int,
                "age": float,
                "rating": float,
            },
            delimiter="\t",
        )
        if self.unpack_user_and_item:
            for x, y in X_y:
                user = x.pop("user")
                item = x.pop("item")
                yield x, y, {"user": user, "item": item}
        else:
            yield from X_y
