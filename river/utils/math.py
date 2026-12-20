"""Mathematical utility functions (intended for internal purposes).

A lot of this is experimental and has a high probability of changing in the future.

"""

from __future__ import annotations

import functools
import itertools
import math
import operator
from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import scipy as sp

from river import base
from river.utils.vectordict import VectorDict
from river.utils.vectordict import euclidean_distance_dict as _euclidean_distance

__all__ = [
    "argmax",
    "chain_dot",
    "clamp",
    "dot",
    "dotvecmat",
    "mahalanobis_distance",
    "matmul2d",
    "minkowski_distance",
    "norm",
    "norm_pdf",
    "norm_cdf",
    "outer",
    "prod",
    "sigmoid",
    "sign",
    "sherman_morrison",
    "softmax",
    "woodbury_matrix",
    "log_sum_2_exp",
]


def dotvecmat(x: Mapping[Any, float], A: Mapping[tuple[Any, Any], float]) -> dict[Any, float]:
    """Vector times matrix from left side, i.e. transpose(x)A.

    Parameters
    ----------
    x
    A

    Examples
    --------
    >>> from river import utils

    >>> x = {0: 4, 1: 5}

    >>> A = {
    ...     (0, 0): 0, (0, 1): 1,
    ...     (1, 0): 2, (1, 1): 3
    ... }

    >>> C = utils.math.dotvecmat(x, A)
    >>> print(C)
    {0: 10.0, 1: 19.0}

    """
    C: dict[Any, float] = {}

    for (i, xi), ((j, k), ai) in itertools.product(x.items(), A.items()):
        if i != j:
            continue

        C[k] = C.get(k, 0.0) + xi * ai

    return C


def matmul2d(
    A: Mapping[tuple[Any, Any], float], B: Mapping[tuple[Any, Any], float]
) -> dict[tuple[Any, Any], float]:
    """Multiplication for 2D matrices.

    Parameters
    ----------
    A
    B

    Examples
    --------
    >>> import pprint
    >>> from river import utils

    >>> A = {
    ...     (0, 0): 2, (0, 1): 0, (0, 2): 4,
    ...     (1, 0): 5, (1, 1): 6, (1, 2): 0
    ... }

    >>> B = {
    ...     (0, 0): 1, (0, 1): 1, (0, 2): 0, (0, 3): 0,
    ...     (1, 0): 2, (1, 1): 0, (1, 2): 1, (1, 3): 3,
    ...     (2, 0): 4, (2, 1): 0, (2, 2): 0, (2, 3): 0
    ... }

    >>> C = utils.math.matmul2d(A, B)
    >>> pprint.pprint(C)
    {(0, 0): 18.0,
        (0, 1): 2.0,
        (0, 2): 0.0,
        (0, 3): 0.0,
        (1, 0): 17.0,
        (1, 1): 5.0,
        (1, 2): 6.0,
        (1, 3): 18.0}

    """
    C: dict[tuple[Any, Any], float] = {}

    for ((i, k1), x), ((k2, j), y) in itertools.product(A.items(), B.items()):
        if k1 != k2:
            continue
        C[i, j] = C.get((i, j), 0.0) + x * y

    return C


def outer(u: Mapping[Any, float], v: Mapping[Any, float]) -> dict[tuple[Any, Any], float]:
    """Outer-product between two vectors.

    Parameters
    ----------
    u
    v

    Examples
    --------
    >>> import pprint
    >>> from river import utils

    >>> u = dict(enumerate((1, 2, 3)))
    >>> v = dict(enumerate((2, 4, 8)))

    >>> uTv = utils.math.outer(u, v)
    >>> pprint.pprint(uTv)
    {(0, 0): 2,
        (0, 1): 4,
        (0, 2): 8,
        (1, 0): 4,
        (1, 1): 8,
        (1, 2): 16,
        (2, 0): 6,
        (2, 1): 12,
        (2, 2): 24}

    """
    return {(ki, kj): vi * vj for (ki, vi), (kj, vj) in itertools.product(u.items(), v.items())}


def minkowski_distance(a: Mapping[Any, float], b: Mapping[Any, float], p: int) -> float:
    """Minkowski distance.

    Parameters
    ----------
    a
    b
    p
        Parameter for the Minkowski distance. When `p=1`, this is equivalent to using the
        Manhattan distance. When `p=2`, this is equivalent to using the Euclidean distance.

    """
    if p == 2:
        return _euclidean_distance(a, b)
    if p == 1:
        return _manhattan_distance(a, b)
    return sum((abs(a.get(k, 0.0) - b.get(k, 0.0))) ** p for k in {*a.keys(), *b.keys()}) ** (1 / p)  # type: ignore[no-any-return] # If the values are numbers, the return value should always be a number


def _manhattan_distance(a: Mapping[Any, float], b: Mapping[Any, float]) -> float:
    """Fast Manhattan distance between two sparse dicts."""
    total = 0.0
    for k, v in a.items():
        total += abs(v - b.get(k, 0.0))
    for k, v in b.items():
        if k not in a:
            total += abs(v)
    return total


def mahalanobis_distance(
    a: Mapping[Any, float] | np.ndarray,
    b: Mapping[Any, float] | np.ndarray,
    inv_cov: Any,
    features: Iterable[Any] | None = None,
) -> float:
    """Mahalanobis distance between two feature vectors.

    Parameters
    ----------
    a
        First vector, either a `dict` mapping feature names to values or a 1D `numpy.ndarray`.
    b
        Second vector, same representation as `a`.
    inv_cov
        Precision matrix (inverse covariance), either a 2D `numpy.ndarray`, a
        `river.covariance.SymmetricMatrix`, or a dict keyed by `(feature_i, feature_j)`.
    features
        Optional ordered sequence of feature keys when `a` and `b` are dicts. If omitted,
        uses the sorted union of keys in `a` and `b`.

    Examples
    --------
    >>> import numpy as np
    >>> from river.utils.math import mahalanobis_distance
    >>> inv_cov = np.diag([1.0, 4.0])
    >>> mahalanobis_distance({"x": 1.0, "y": 2.0}, {"x": 1.0, "y": 3.0}, inv_cov)
    2.0

    """
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        diff = a - b
        return float(np.sqrt(np.maximum(0.0, diff @ inv_cov @ diff)))

    if not isinstance(a, Mapping) or not isinstance(b, Mapping):
        raise TypeError("a and b must both be numpy arrays or both be mappings")

    keys = list(features) if features is not None else sorted({*a.keys(), *b.keys()})
    diff = np.array([a.get(k, 0.0) - b.get(k, 0.0) for k in keys], dtype=np.float64)
    if isinstance(inv_cov, np.ndarray):
        mat = inv_cov
    elif hasattr(inv_cov, "to_numpy"):
        mat = inv_cov.to_numpy(keys)
    else:
        mat = np.array(
            [[inv_cov.get((ki, kj), inv_cov.get((kj, ki), 0.0)) for kj in keys] for ki in keys],
            dtype=np.float64,
        )
    return float(np.sqrt(np.maximum(0.0, diff @ mat @ diff)))


def softmax(y_pred: MutableMapping[Any, float]) -> MutableMapping[Any, float]:
    """Normalize a dictionary of predicted probabilities, in-place.

    Parameters
    ----------
    y_pred

    """
    if not y_pred:
        return y_pred

    maximum = max(y_pred.values())
    total = 0.0

    for c, p in y_pred.items():
        y_pred[c] = math.exp(p - maximum)
        total += y_pred[c]

    for c in y_pred:
        y_pred[c] /= total

    return y_pred


def prod(iterable: Iterable[Any]) -> Any:
    """Product function.

    Parameters
    ----------
    iterable

    """
    return functools.reduce(operator.mul, iterable, 1)


def dot(
    x: Mapping[Any, float] | VectorDict[Any, float],
    y: Mapping[Any, float] | VectorDict[Any, float],
) -> float:
    """Return the dot product of two vectors represented as dicts.

    Parameters
    ----------
    x
    y

    Examples
    --------
    >>> from river import utils

    >>> x = {'x0': 1, 'x1': 2}
    >>> y = {'x1': 21, 'x2': 3}

    >>> utils.math.dot(x, y)
    42

    """
    if len(x) < len(y):
        return sum(xi * y[i] for i, xi in x.items() if i in y)
    return sum(x[i] * yi for i, yi in y.items() if i in x)


def chain_dot(*xs: Mapping[Any, float]) -> float:
    """Return the dot product of multiple vectors represented as dicts.

    Parameters
    ----------
    xs

    Examples
    --------
    >>> from river import utils

    >>> x = {'x0': 1, 'x1': 2, 'x2': 1}
    >>> y = {'x1': 21, 'x2': 3}
    >>> z = {'x1': 2, 'x2': 1 / 3}

    >>> utils.math.chain_dot(x, y, z)
    85.0

    """
    keys = min(xs, key=len)
    return sum(prod(x.get(i, 0) for x in xs) for i in keys)  # type: ignore[no-any-return] # If the values are numbers, the return value should always be a number


def sigmoid(x: float) -> float:
    """Sigmoid function.

    Parameters
    ----------
    x

    """
    if x < -30:
        return 0
    if x > 30:
        return 1
    return 1 / (1 + math.exp(-x))


def norm_cdf(x: float) -> float:
    """Cumulative distribution function of the standard normal distribution.

    Parameters
    ----------
    x

    Examples
    --------
    >>> from river import utils
    >>> utils.math.norm_cdf(0.0)
    0.5

    """
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_pdf(x: float) -> float:
    """Probability density function of the standard normal distribution.

    Parameters
    ----------
    x

    Examples
    --------
    >>> from river import utils
    >>> utils.math.norm_pdf(0.0)
    0.3989422804014327

    """
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def clamp(x: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    """Clamp a number.

    This is a synonym of clipping.

    Parameters
    ----------
    x
    minimum
    maximum

    """
    return max(min(x, maximum), minimum)


def norm(x: Mapping[Any, float], order: Literal["fro", "nuc"] | float | None = None) -> float:
    """Compute the norm of a dictionaries values.

    Parameters
    ----------
    x
    order

    """
    return np.linalg.norm(list(x.values()), ord=order).item()


def sign(x: float) -> int:
    """Sign function.

    Parameters
    ----------
    x

    """
    return -1 if x < 0 else (1 if x > 0 else 0)


def argmax(lst: Sequence[base.typing.SupportsComparison]) -> int:
    """Argmax function.

    Parameters
    ----------
    lst

    """
    return max(range(len(lst)), key=lst.__getitem__)


def sherman_morrison(A: npt.NDArray[Any], u: npt.NDArray[Any], v: npt.NDArray[Any]) -> None:
    """Sherman-Morrison formula.

    This is an inplace function.

    Parameters
    ----------
    A
    u
    v

    References
    ----------
    [^1]: [Fast rank-one updates to matrix inverse? — Tim Vieira](https://timvieira.github.io/blog/post/2021/03/25/fast-rank-one-updates-to-matrix-inverse/)

    """
    Au = A @ u
    alpha = -1 / (1 + v.T @ Au)
    sp.linalg.blas.dger(alpha, Au, v.T @ A, a=A, overwrite_a=1)


def woodbury_matrix(A: npt.NDArray[Any], U: npt.NDArray[Any], V: npt.NDArray[Any]) -> None:
    """Woodbury matrix identity.

    This is an inplace function.

    Parameters
    ----------
    A
    U
    V

    References
    ----------
    [^1]: [Matrix inverse mini-batch updates — Max Halford](https://maxhalford.github.io/blog/matrix-inverse-mini-batch/)

    """
    eye = np.eye(len(V))
    Au = A @ U
    A -= Au @ np.linalg.inv(eye + V @ Au) @ V @ A


def log_sum_2_exp(a: float, b: float) -> float:
    """Compute log( (e^a + e^b) / 2) in an overflow-proof way.

    Parameters
    ----------
    a
        First number

    b
        Second number
    """
    # Use math.log1p for better numerical stability and performance
    if a > b:
        return a + _LOG_HALF + math.log1p(math.exp(b - a))
    else:
        return b + _LOG_HALF + math.log1p(math.exp(a - b))


_LOG_HALF = math.log(0.5)
