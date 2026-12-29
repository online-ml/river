from collections.abc import Hashable
from typing import TypeVar

_K = TypeVar("_K", bound=Hashable)
_V = TypeVar("_V", bound=str | int)

def feature_hash(
    x: dict[_K, _V],
    n_features: int,
    seed: int,
    alternate_sign: bool,
) -> dict[int, int]: ...
