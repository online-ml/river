from __future__ import annotations

import typing

import numpy as np

from river import base

if typing.TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray


def _flip_signs(U: NDArray[np.float64]) -> NDArray[np.float64]:
    pivots = U[np.abs(U).argmax(axis=0), np.arange(U.shape[1])]
    return U * np.where(pivots < 0, -1.0, 1.0)


class OnlinePCA(base.Transformer):
    """Online Principal Component Analysis (PCA).

    Tracks an `n_components`-dimensional subspace from a stream with missing
    values, using SNIPE. Observations are collected into blocks of size `b`
    and each full block updates the subspace, so memory does not grow with
    the stream. Use it when batch PCA does not fit in memory, or when the
    subspace drifts over time.

    Parameters
    ----------
    n_components
        Desired dimensionality of output data. The default value is useful for visualisation.
    b
        Size of the blocks, by default `max(50, 10 * n_components)`. Must be greater than or
        equal to n_components. Each update uses only the latest block, so a larger block gives
        a more accurate subspace but updates less often.
    lambda_
        tuning parameter
    sigma
        reject threshold
    tau
        reject threshold

    Attributes
    ----------
    feature_names_in_
        List of input features.
    n_seen
        Number of samples seen.
    Y_k
        Block of received data of size (b, n_features_in_).
    S_hat
        R-dimensional subspace with orthonormal basis (n_features_in_, n_components)

    Examples
    --------
    Learn a 2-dimensional subspace from 3 correlated features, two of whose
    rows are missing.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from river import decomposition

    >>> rng = np.random.default_rng(0)
    >>> mean = [5, 10, 15]
    >>> covariance_matrix = [[1, 0.5, 0.3],
    ...                      [0.5, 1, 0.2],
    ...                      [0.3, 0.2, 1]]
    >>> X = rng.multivariate_normal(mean, covariance_matrix, 100)
    >>> X[rng.choice(len(X), size=2, replace=False)] = np.nan
    >>> X = pd.DataFrame(X)

    >>> pca = decomposition.OnlinePCA(n_components=2)
    >>> for _, x in X.iloc[:50].iterrows():
    ...     pca.learn_one(x.to_dict())
    >>> {k: round(v, 4) for k, v in pca.transform_one(X.iloc[-1].to_dict()).items()}
    {0: 18.085, 1: 0.408}

    A smaller block updates more often, but each update uses fewer
    observations.

    >>> pca = decomposition.OnlinePCA(n_components=2, b=10)
    >>> for _, x in X.iloc[:50].iterrows():
    ...     pca.learn_one(x.to_dict())
    >>> {k: round(v, 4) for k, v in pca.transform_one(X.iloc[-1].to_dict()).items()}
    {0: 18.0686, 1: 0.3762}

    References
    ----------
    [^1]: Eftekhari, A., Ongie, G., Balzano, L., Wakin, M. B. (2019). Streaming Principal Component Analysis From Incomplete Data. Journal of Machine Learning Research, 20(86), pp.1-62. url:http://jmlr.org/papers/v20/16-627.html.

    """

    def __init__(
        self,
        n_components: int = 2,
        b: int | None = None,
        lambda_: float = 0.0,
        sigma: float = 0.0,
        tau: float = 0.0,
    ):
        if n_components < 1:
            raise ValueError("n_components must be >= 1")
        if b is not None and b < n_components:
            raise ValueError("b must be >= n_components")
        if lambda_ < 0:
            raise ValueError("lambda_ must be >= 0")
        if sigma < 0:
            raise ValueError("sigma must be >= 0")
        if tau < 0:
            raise ValueError("tau must be >= 0")
        self.n_components = n_components
        self.b = b
        self.lambda_ = lambda_
        self.sigma = sigma
        self.tau = tau

        self._block_size = max(50, 10 * n_components) if b is None else b
        self.feature_names_in_: list[base.typing.FeatureName] = []
        self.n_seen = 0
        self.Y_k: NDArray[np.float64] | None = None
        self.S_hat: NDArray[np.float64] | None = None

    @classmethod
    def _unit_test_params(cls) -> Iterator[dict[str, typing.Any]]:
        yield {}
        yield {"n_components": 2, "b": 5, "lambda_": 0.1}

    def learn_one(self, x: dict[base.typing.FeatureName, typing.Any]) -> None:
        if self.Y_k is None:
            if len(x) < self.n_components:
                raise ValueError(
                    f"n_components={self.n_components} exceeds the {len(x)} features of the first sample"
                )
            self.feature_names_in_ = sorted(x, key=str)
            n_features = len(self.feature_names_in_)
            self.Y_k = np.empty((self._block_size, n_features))

        position = self.n_seen % self._block_size
        self.Y_k[position] = np.fromiter(
            (x.get(k, np.nan) for k in self.feature_names_in_),
            dtype=float,
            count=len(self.feature_names_in_),
        )
        self.n_seen += 1
        if position == self._block_size - 1:
            self._update_subspace(self.Y_k.T)

    def _update_subspace(self, block: NDArray[np.float64]) -> None:
        r = self.n_components
        observed = np.isfinite(block)
        Y = np.where(observed, block, 0.0)
        S = self.S_hat

        if S is None:
            U, _, _ = np.linalg.svd(Y, full_matrices=False)
            self.S_hat = _flip_signs(U[:, :r])
            return

        R = Y.copy()
        incomplete = np.flatnonzero(~observed.all(axis=0))
        if incomplete.size:
            observed_cols = observed[:, incomplete].T
            M = observed_cols[..., None] * S
            Mt = M.transpose(0, 2, 1)
            A = Mt @ M + self.lambda_ * np.identity(r)
            coef = np.linalg.pinv(A) @ (Mt @ Y[:, incomplete].T[..., None])
            R[:, incomplete] = np.where(observed_cols, Y[:, incomplete].T, (S @ coef)[..., 0]).T

        U, sigmas, _ = np.linalg.svd(R, full_matrices=False)
        sigma_next = sigmas[r] if len(sigmas) > r else 0.0
        if sigmas[r - 1] < self.sigma or sigmas[r - 1] <= (1 + self.tau) * sigma_next:
            return
        self.S_hat = _flip_signs(U[:, :r])

    def transform_one(
        self, x: dict[base.typing.FeatureName, typing.Any]
    ) -> dict[base.typing.FeatureName, typing.Any]:
        if self.S_hat is None:
            return dict.fromkeys(range(self.n_components), 0.0)
        x_arr = np.fromiter(
            (x.get(k, np.nan) for k in self.feature_names_in_),
            dtype=float,
            count=len(self.feature_names_in_),
        )
        observed = np.isfinite(x_arr)
        if observed.all():
            return dict(enumerate((x_arr @ self.S_hat).tolist()))
        coef = np.linalg.lstsq(self.S_hat[observed], x_arr[observed], rcond=None)[0]
        return dict(enumerate(coef.tolist()))
