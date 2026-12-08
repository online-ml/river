from __future__ import annotations

import typing

import numpy as np

from river import base

if typing.TYPE_CHECKING:
    from numpy.typing import NDArray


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
    {'a': ...0.0..., 'b': ...0.0..., 'c': ...0.0...}

    **Auto-detect n_components from first sample (n_components=0):**

    >>> np.random.seed(42)
    >>> pca = OnlinePCA(n_components=0, seed=42)
    >>> pca.learn_one({"a": 1.0, "b": 2.0, "c": 3.0})
    >>> pca.n_components
    3

    **Feature mismatch raises an error:**

    >>> np.random.seed(42)
    >>> pca = OnlinePCA(n_components=2, seed=42)
    >>> pca.learn_one({"a": 1.0, "b": 2.0, "c": 3.0})
    >>> pca.learn_one({"a": 1.0, "d": 2.0})
    Traceback (most recent call last):
        ...
    ValueError: Input features do not match the features seen during training.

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
    >>> len(result) == 3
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
    >>> len(result) == 3
    True

    **Sigma threshold rejection: high sigma prevents S_hat updates after init:**

    >>> np.random.seed(42)
    >>> pca = OnlinePCA(n_components=2, sigma=1e10, seed=42)
    >>> data = [{"a": float(i), "b": float(i * 2), "c": float(i * 3)} for i in range(10)]
    >>> for x in data:
    ...     pca.learn_one(x)
    >>> result = pca.transform_one(data[-1])
    >>> bool(np.allclose(list(result.values()), [9.0, 18.0, 27.0]))
    True

    **With b > n_components the sigma ratio branch is exercised:**

    >>> np.random.seed(42)
    >>> pca = OnlinePCA(n_components=1, b=3, sigma=0, tau=0, seed=42)
    >>> data = [{"a": float(i), "b": float(i * 0.1)} for i in range(1, 13)]
    >>> for x in data:
    ...     pca.learn_one(x)
    >>> pca.transform_one(data[-1])
    {'a': ...12.0..., 'b': ...1.2...}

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
        seed: int | None = None,
    ):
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
        self.seed = seed

        self._block_size = n_components if b is None else b
        self.feature_names_in_: list[str] = []
        self.n_seen = 0
        self.Y_k: NDArray[np.float64] | None = None
        self.S_hat: NDArray[np.float64] | None = None
        np.random.seed(self.seed)

    def learn_one(self, x: dict[base.typing.FeatureName, typing.Any]) -> None:
        if self.Y_k is None:
            self.feature_names_in_ = [str(k) for k in x]
            n_features = len(self.feature_names_in_)
            if self.n_components == 0:
                self.n_components = n_features
                self._block_size = self.b or n_features
            self.Y_k = np.empty((self._block_size, n_features))
            self.S_hat, _ = np.linalg.qr(np.random.randn(n_features, self.n_components))
        elif set(self.feature_names_in_).difference(str(k) for k in x):
            raise ValueError("Input features do not match the features seen during training.")

        position = self.n_seen % self._block_size
        self.Y_k[position] = np.fromiter(x.values(), dtype=float, count=len(x))
        self.n_seen += 1
        if position == self._block_size - 1:
            self._update_subspace(self.Y_k.T)

    def _update_subspace(self, block: NDArray[np.float64]) -> None:
        r = self.n_components
        observed = ~np.isnan(block)
        Y = np.where(observed, block, 0.0)
        S = self.S_hat

        if S is None or self.n_seen == self._block_size:
            _, _, Vt = np.linalg.svd(Y.T, full_matrices=False)
            self.S_hat = Vt.T[:, :r]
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
        ratio_rejected = self._block_size <= r or sigmas[r] <= (1 + self.tau) * sigmas[1]
        if sigmas[r - 1] < self.sigma or ratio_rejected:
            return
        self.S_hat = U[:, :r]

    def transform_one(
        self, x: dict[base.typing.FeatureName, typing.Any]
    ) -> dict[base.typing.FeatureName, typing.Any]:
        keys = list(x)
        if self.S_hat is None:
            return dict.fromkeys(keys, 0.0)
        x_arr = np.fromiter(x.values(), dtype=float, count=len(x))
        return dict(zip(keys, (self.S_hat @ (self.S_hat.T @ x_arr)).tolist()))
