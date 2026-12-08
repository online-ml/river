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

    Parameters
    ----------
    n_components
        Desired dimensionality of output data. The default value is useful for visualisation.
    b
        size of the blocks. Must be greater than or equal to n_components.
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
    **Parameter validation:**

    >>> OnlinePCA(lambda_=-1)
    Traceback (most recent call last):
        ...
    ValueError: lambda_ must be >= 0
    >>> OnlinePCA(sigma=-1)
    Traceback (most recent call last):
        ...
    ValueError: sigma must be >= 0
    >>> OnlinePCA(tau=-1)
    Traceback (most recent call last):
        ...
    ValueError: tau must be >= 0

    **Transform before learning returns zeros:**

    >>> pca = OnlinePCA(n_components=2)
    >>> pca.transform_one({"a": 1.0, "b": 2.0, "c": 3.0})
    {0: 0.0, 1: 0.0}

    **Basic usage with default b (b == n_components):**

    >>> import pandas as pd
    >>> np.random.seed(0)
    >>> mean = [5, 10, 15]
    >>> covariance_matrix = [[1, 0.5, 0.3],
    ...                      [0.5, 1, 0.2],
    ...                      [0.3, 0.2, 1]]
    >>> num_samples = 100
    >>> X = np.random.multivariate_normal(mean, covariance_matrix, num_samples)
    >>> n_nans = 2
    >>> nan_indices = np.random.choice(range(X.shape[0]), size=n_nans, replace=False)
    >>> X[nan_indices] = np.nan
    >>> X = pd.DataFrame(X)
    >>> pca = OnlinePCA(n_components=2)
    >>> for _, x in X.iloc[:50].iterrows():
    ...     pca.learn_one(x.to_dict())
    >>> result = pca.transform_one(X.iloc[-1, :].to_dict())
    >>> len(result) == 2
    True

    **Usage with b > n_components (activates sigma ratio check):**

    >>> np.random.seed(0)
    >>> X2 = np.random.multivariate_normal(mean, covariance_matrix, num_samples)
    >>> X2[nan_indices] = np.nan
    >>> X2 = pd.DataFrame(X2)
    >>> pca = OnlinePCA(n_components=2, b=4)
    >>> for _, x in X2.iloc[:50].iterrows():
    ...     pca.learn_one(x.to_dict())
    >>> result = pca.transform_one(X2.iloc[-1, :].to_dict())
    >>> len(result) == 2
    True

    **Sigma threshold rejection: high sigma prevents S_hat updates after init:**

    >>> pca = OnlinePCA(n_components=2, sigma=1e10)
    >>> data = [{"a": float(i), "b": float(i * 2), "c": float(i * 3)} for i in range(10)]
    >>> for x in data:
    ...     pca.learn_one(x)
    >>> result = pca.transform_one(data[-1])
    >>> bool(np.allclose(np.abs(list(result.values())), [9 * np.sqrt(14), 0.0]))
    True

    **With b > n_components the sigma ratio branch is exercised:**

    >>> pca = OnlinePCA(n_components=1, b=3, sigma=0, tau=0)
    >>> data = [{"a": float(i), "b": float(i * 0.1)} for i in range(1, 13)]
    >>> for x in data:
    ...     pca.learn_one(x)
    >>> abs(pca.transform_one(data[-1])[0])
    12.06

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

        self._block_size = n_components if b is None else b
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
        observed = ~np.isnan(block)
        Y = np.where(observed, block, 0.0)
        S = self.S_hat

        if S is None:
            U, _, _ = np.linalg.svd(Y, full_matrices=False)
            self.S_hat = _flip_signs(U[:, :r])
            return

        R = Y.copy()
        for t in np.flatnonzero(~observed.all(axis=0)):
            mask = observed[:, t]
            S_obs = S[mask]
            coef = np.linalg.pinv(S_obs.T @ S_obs + self.lambda_ * np.identity(r)) @ (
                S_obs.T @ Y[mask, t]
            )
            R[~mask, t] += S[~mask] @ coef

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
            (x.get(k, 0.0) for k in self.feature_names_in_),
            dtype=float,
            count=len(self.feature_names_in_),
        )
        return dict(enumerate((np.nan_to_num(x_arr) @ self.S_hat).tolist()))
