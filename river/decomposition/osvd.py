"""Online Singular Value Decomposition (SVD) in [River API](riverml.xyz).

This module contains the implementation of the Online SVD algorithm.
It is based on the paper by Brand et al. [^1]

References
----------
[^1]: Brand, M. (2006). Fast low-rank modifications of the thin singular value decomposition. Linear Algebra and its Applications, 415(1), pp.20-30. doi:[10.1016/j.laa.2005.07.021](https://doi.org/10.1016/j.laa.2005.07.021).
[^2]: Zhang, Y. (2022). A note on incremental SVD: reorthogonalization. doi:[10.48550/arXiv.2204.05398](https://doi.org/10.48550/arXiv.2204.05398).

"""

from __future__ import annotations

import typing
from typing import Any

import numpy as np
import scipy as sp

from river import base, utils

if typing.TYPE_CHECKING:
    import narwhals.stable.v2 as nw
    from narwhals.stable.v2.typing import IntoDataFrame, IntoDataFrameT

__all__ = [
    "OnlineSVD",
]


def _frame_to_array(X: nw.DataFrame[Any], names: list[base.typing.FeatureName]) -> np.ndarray:
    X_np: np.ndarray = np.nan_to_num(utils.dataframe.to_numpy(X))
    if X.columns == names:
        return X_np
    positions: dict[base.typing.FeatureName, int] = {c: i for i, c in enumerate(X.columns)}
    if all(name in positions for name in names):
        return X_np[:, [positions[name] for name in names]]
    X_aligned = np.zeros((X_np.shape[0], len(names)))
    for j, name in enumerate(names):
        if name in positions:
            X_aligned[:, j] = X_np[:, positions[name]]
    return X_aligned


def _orthogonalize(
    U: np.ndarray,
    S: np.ndarray,
    Vt: np.ndarray,
    tol: float = 1e-12,
    solver: str = "arpack",
    random_state: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthogonalize the singular value decomposition.

    This function orthogonalizes the singular value decomposition by performing
    a QR decomposition on the left and right singular vectors.

    Orthogonalization approach based on Zhang, Y. (2022).
    [^2]: Zhang, Y. (2022). A note on incremental SVD: reorthogonalization. doi:[10.48550/arXiv.2204.05398](https://doi.org/10.48550/arXiv.2204.05398).

    When columns are already orthogonal, the function is a no-op:

    >>> import numpy as np
    >>> U = np.eye(3, 2)
    >>> S = np.array([3.0, 1.0])
    >>> Vt = np.eye(2)
    >>> U_o, S_o, Vt_o = _orthogonalize(U, S, Vt)
    >>> np.allclose(U_o, U)
    True

    When columns are not orthogonal, the function reorthogonalizes U
    (requires 3+ components for the inner loop to execute):

    >>> np.random.seed(42)
    >>> U2 = np.random.rand(5, 3)
    >>> U2[:, 0] /= np.linalg.norm(U2[:, 0])
    >>> U2[:, 1] = U2[:, 1] + 0.3 * U2[:, 0]
    >>> U2[:, 1] /= np.linalg.norm(U2[:, 1])
    >>> U2[:, 2] = U2[:, 2] + 0.5 * U2[:, 0]
    >>> U2[:, 2] /= np.linalg.norm(U2[:, 2])
    >>> S2 = np.array([3.0, 2.0, 1.0])
    >>> Vt2 = np.eye(3)
    >>> U2_o, _, _ = _orthogonalize(U2, S2, Vt2, tol=1e-12)
    >>> bool(abs(U2_o[:, -1] @ U2_o[:, 0]) < 1e-10)
    True
    """
    n_components = S.shape[0]
    # In house implementation of full reorthogonalization
    # UQ, UR = np.linalg.qr(U, mode="complete")
    # VQ, VR = np.linalg.qr(Vt, mode="complete")
    # A = UR @ np.diag(S) @ VR
    # tU, tS, tV = _svd(A, 0, None, solver, random_state)
    # return UQ @ tU_, tSigma_, VQ @ tV_

    # Zhang, Y. (2022)
    if (U[:, -1].T @ U[:, 0] > tol).any():
        for i in range(n_components):
            alpha = U[:, i : i + 1]  # m x 1
            for j in range(i - 1):
                beta = U[:, j]  # m x 1
                U[:, i] = U[:, i] - (alpha.T @ beta) * beta
            norm = np.linalg.norm(U[:, i])
            U[:, i] = U[:, i] / norm
    return U, S, Vt


def _sort_svd(
    U: np.ndarray, S: np.ndarray, Vt: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort the singular value decomposition in descending order.

    As sparse SVD does not guarantee the order of the singular values, we
    need to sort the singular value decomposition in descending order.

    >>> import numpy as np
    >>> U = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
    >>> S = np.array([1.0, 3.0, 2.0])
    >>> Vt = np.array([[7, 8], [9, 10], [11, 12]], dtype=float)
    >>> U_s, S_s, Vt_s = _sort_svd(U, S, Vt)
    >>> S_s
    array([3., 2., 1.])
    >>> U_s
    array([[2., 3., 1.],
           [5., 6., 4.]])
    >>> Vt_s
    array([[ 9., 10.],
           [11., 12.],
           [ 7.,  8.]])

    Already sorted input is returned unchanged:

    >>> U2 = np.array([[1, 2], [3, 4]], dtype=float)
    >>> S2 = np.array([5.0, 2.0])
    >>> Vt2 = np.array([[1, 0], [0, 1]], dtype=float)
    >>> U2_s, S2_s, Vt2_s = _sort_svd(U2, S2, Vt2)
    >>> S2_s
    array([5., 2.])
    """
    sort_idx = np.argsort(S)[::-1]
    if not np.array_equal(sort_idx, range(len(S))):
        S = S[sort_idx]
        U = U[:, sort_idx]
        Vt = Vt[sort_idx, :]
    return U, S, Vt


def _truncate_svd(
    U: np.ndarray, S: np.ndarray, Vt: np.ndarray, n_components: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Truncate the singular value decomposition to the n components.

    Full SVD returns the full matrices U, S, and V in correct order. If the
    result acqisition is faster than sparse SVD, we combine the results of
    full SVD with truncation.

    >>> import numpy as np
    >>> U = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
    >>> S = np.array([9.0, 5.0, 1.0])
    >>> Vt = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)
    >>> U_t, S_t, Vt_t = _truncate_svd(U, S, Vt, 2)
    >>> S_t
    array([9., 5.])
    >>> U_t.shape
    (2, 2)
    >>> Vt_t.shape
    (2, 2)
    """
    U = U[:, :n_components]
    S = S[:n_components]
    Vt = Vt[:n_components, :]
    return U, S, Vt


def _svd(
    A: np.ndarray,
    n_components: int,
    tol: float = 0.0,
    v0: np.ndarray | None = None,
    solver: str | None = None,
    random_state: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the singular value decomposition of a matrix.

    This function computes the singular value decomposition of a matrix A.
    If n_components < min(A.shape), the function uses sparse SVD for speed up.

    Sparse path (0 < n_components < min(A.shape)):

    >>> import numpy as np
    >>> np.random.seed(42)
    >>> A = np.random.rand(6, 4)
    >>> U, S, Vt = _svd(A, 2, solver="arpack", random_state=42)
    >>> U.shape, S.shape, Vt.shape
    ((6, 2), (2,), (2, 4))
    >>> bool(np.all(S[:-1] >= S[1:]))
    True

    Dense path (n_components == 0 falls through to full SVD + truncate):

    >>> U2, S2, Vt2 = _svd(A, 0)
    >>> S2.shape
    (0,)

    Dense path with n_components >= min(A.shape):

    >>> U3, S3, Vt3 = _svd(A, 4)
    >>> S3.shape
    (4,)
    """
    # Sparse SVD is slow if not n_components << min(A.shape)
    if 0 < n_components and n_components < min(A.shape):
        U, S, Vt = sp.sparse.linalg.svds(
            A,
            k=n_components,
            tol=tol,
            v0=v0,
            solver=solver,
            random_state=random_state,
        )
        U, S, Vt = _sort_svd(U, S, Vt)
    else:
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        U, S, Vt = _truncate_svd(U, S, Vt, n_components)
    return U, S, Vt


class OnlineSVD(base.Transformer):
    """Online Singular Value Decomposition (SVD).

    Parameters
    ----------
    n_components
        Desired dimensionality of output data. The default value is useful for visualisation.
    initialize
        Number of initial samples to use for the initialization of the algorithm. The value must be greater than `n_components`.
    force_orth
        If True, the algorithm will force the singular vectors to be orthogonal. *Note*: Significantly increases the computational cost.
    solver
        Solver passed to `scipy.sparse.linalg.svds`.
    seed
        Random seed.

    Attributes
    ----------
    feature_names_in_
        List of input features.
    _U
        Left singular vectors (n_features_in_, n_components).
    _S
        Singular values (n_components,).
    _Vt
        Right singular vectors (transposed) (n_components, n_seen).

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from river import decomposition

    >>> np.random.seed(0)
    >>> r = 3
    >>> m = 4
    >>> n = 80
    >>> X = pd.DataFrame(np.linalg.qr(np.random.rand(n, m))[0])
    >>> svd = decomposition.OnlineSVD(n_components=r, force_orth=False)
    >>> svd.learn_many(X.iloc[: r * 2])
    >>> svd._U.shape == (m, r), svd._Vt.shape == (r, r * 2)
    (True, True)

    >>> result = svd.transform_one(X.iloc[10].to_dict())
    >>> len(result) == m
    True

    >>> for _, x in X.iloc[10:-1].iterrows():
    ...     svd.learn_one(x.to_dict())
    >>> result = svd.transform_one(X.iloc[0].to_dict())
    >>> len(result) == m
    True

    >>> svd.update(X.iloc[-1].to_dict())
    >>> result = svd.transform_one(X.iloc[0].to_dict())
    >>> len(result) == m
    True

    For higher dimensional data and forced orthogonality, revert may not return us to the original state.

    >>> svd.revert(X.iloc[-1].to_dict(), idx=-1)
    >>> result = svd.transform_one(X.iloc[0].to_dict())
    >>> len(result) == m
    True

    >>> svd = decomposition.OnlineSVD(n_components=0, initialize=3, force_orth=True)
    >>> svd.learn_many(X.iloc[:30])

    >>> svd.learn_many(X.iloc[30:60])
    >>> svd.transform_many(X.iloc[60:62]).abs().shape == (2, m)
    True

    transform_one before learning returns zeros:

    >>> svd3 = decomposition.OnlineSVD(n_components=2)
    >>> svd3.transform_one({0: 1.0, 1: 2.0})
    {0: ...0.0..., 1: ...0.0...}

    transform_many before learning returns a copy:

    >>> X_test = pd.DataFrame(np.ones((2, 3)))
    >>> svd3.transform_many(X_test).shape == (2, 3)
    True

    learn_many raises ValueError when rank(X) < n_components:

    >>> svd_r = decomposition.OnlineSVD(n_components=3, force_orth=False)
    >>> svd_r.learn_many(pd.DataFrame(np.ones((4, 3))))
    Traceback (most recent call last):
        ...
    ValueError: rank(X) must be >= n_components (3)

    Revert with positive index:

    >>> np.random.seed(0)
    >>> X_rev = pd.DataFrame(np.linalg.qr(np.random.rand(10, 3))[0])
    >>> svd_rev = decomposition.OnlineSVD(n_components=2, force_orth=False)
    >>> svd_rev.learn_many(X_rev.iloc[:6])
    >>> for _, row in X_rev.iloc[6:].iterrows():
    ...     svd_rev.update(row.to_dict())
    >>> svd_rev.revert(X_rev.iloc[0].to_dict(), idx=0)
    >>> svd_rev.n_seen
    9

    Revert with negative index (not -1):

    >>> svd_rev2 = decomposition.OnlineSVD(n_components=2, force_orth=False)
    >>> svd_rev2.learn_many(X_rev.iloc[:6])
    >>> for _, row in X_rev.iloc[6:].iterrows():
    ...     svd_rev2.update(row.to_dict())
    >>> svd_rev2.revert(X_rev.iloc[-2].to_dict(), idx=-2)
    >>> svd_rev2.n_seen
    9

    learn_many with large batch triggers chunked update:

    >>> svd_ch = decomposition.OnlineSVD(n_components=2, force_orth=False)
    >>> svd_ch.learn_many(pd.DataFrame(np.eye(4, 3)))
    >>> svd_ch.learn_many(pd.DataFrame(np.random.rand(6, 3)))
    >>> svd_ch.n_seen
    10

    Initialization via learn_one with n_components=0:

    >>> svd_l1 = decomposition.OnlineSVD(n_components=0, initialize=0, force_orth=False)
    >>> x_dict = {0: 1.0, 1: 0.5, 2: 0.3}
    >>> svd_l1.learn_one(x_dict)
    >>> svd_l1._initialize
    3

    Initialization completes when enough samples accumulated via learn_one:

    >>> np.random.seed(0)
    >>> X_init = pd.DataFrame(np.linalg.qr(np.random.rand(10, 3))[0])
    >>> svd_init = decomposition.OnlineSVD(n_components=2, initialize=3, force_orth=False)
    >>> for _, row in X_init.iloc[:3].iterrows():
    ...     svd_init.learn_one(row.to_dict())
    >>> svd_init.n_seen
    3
    >>> hasattr(svd_init, '_U')
    True

    Revert with force_orth=True:

    >>> svd_fo = decomposition.OnlineSVD(n_components=2, force_orth=True)
    >>> svd_fo.learn_many(X_init.iloc[:6])
    >>> for _, row in X_init.iloc[6:].iterrows():
    ...     svd_fo.update(row.to_dict())
    >>> svd_fo.revert(X_init.iloc[-1].to_dict(), idx=-1)
    >>> svd_fo.n_seen
    9

    learn_many with small batch (X.shape[0] <= n_features):

    >>> svd_sm = decomposition.OnlineSVD(n_components=2, force_orth=False)
    >>> svd_sm.learn_many(pd.DataFrame(np.eye(4, 3)))
    >>> svd_sm.learn_many(pd.DataFrame(np.random.rand(3, 3)))
    >>> svd_sm.n_seen
    7

    References
    ----------
    [^1]: Brand, M. (2006). Fast low-rank modifications of the thin singular value decomposition. Linear Algebra and its Applications, 415(1), pp.20-30. doi:[10.1016/j.laa.2005.07.021](https://doi.org/10.1016/j.laa.2005.07.021).

    """

    def __init__(
        self,
        n_components: int = 2,
        initialize: int = 0,
        force_orth: bool = True,
        solver: str = "arpack",
        seed: int | None = None,
    ):
        """Initialize the OnlineSVD model."""
        self.n_components = n_components
        self.initialize = initialize
        self.force_orth = force_orth
        self.solver = solver
        self.seed = seed

        self._rng = np.random.default_rng(seed)
        self._n_components = n_components
        self._initialize = initialize

        self.n_features_in_: int
        self.feature_names_in_: list[base.typing.FeatureName]
        self.n_seen: int = 0

        self._U: np.ndarray
        self._S: np.ndarray
        self._Vt: np.ndarray

    def _unit_test_skips(self) -> set[str]:
        return {"check_learn_many_matches_learn_one"}

    def _dict_to_array(self, x: dict[base.typing.FeatureName, Any]) -> np.ndarray:
        if not hasattr(self, "feature_names_in_"):
            self.feature_names_in_ = sorted(x, key=str)
        return np.array([x.get(k, 0.0) for k in self.feature_names_in_], dtype=float)

    def _frame_to_array(self, X: nw.DataFrame[Any]) -> np.ndarray:
        if not hasattr(self, "feature_names_in_"):
            self.feature_names_in_ = sorted(X.columns, key=str)
        return _frame_to_array(X, self.feature_names_in_)

    def _init_first_pass(self, x: np.ndarray) -> None:
        self.n_features_in_ = x.shape[1]
        if not hasattr(self, "feature_names_in_"):
            self.feature_names_in_ = list(range(self.n_features_in_))
        if self._n_components == 0:
            self._n_components = self.n_features_in_
        self._X_init = np.empty((0, self.n_features_in_))
        if x.shape[0] == 1:
            # Make initialize feasible if not set and learn_one is called first
            if not self._initialize:
                self._initialize = self._n_components
            # Initialize _U with random orthonormal matrix for transform_one
            r_mat = self._rng.standard_normal((self.n_features_in_, self._n_components))
            self._U, _ = np.linalg.qr(r_mat)

    def update(self, x: dict[base.typing.FeatureName, Any] | np.ndarray) -> None:
        """Update the OnlineSVD model.

        Parameters
        ----------
        x
            The input to update the model.

        """
        if not isinstance(x, np.ndarray):
            x = self._dict_to_array(x)
        if len(x.shape) == 1:
            x = x.reshape(1, -1)  # 1 x m

        if self.n_seen == 0:
            self._init_first_pass(x)

        # Initialize if called without learn_many
        if bool(self._initialize) and self.n_seen < self._initialize:
            self._X_init = np.vstack((self._X_init, x))
            if len(self._X_init) == self._initialize:
                self._learn_many(self._X_init)
                # learn many updated seen, we need to revert last sample which
                #  will be accounted for again at the end of update
                self.n_seen -= x.shape[0]
        else:
            A = x.T  # m x c
            c = A.shape[1]

            Ut = self._U.T  # r x m
            M = Ut @ A  # r x c
            P = A - self._U @ M  # m x c
            #  Results seems to be the same for non rank-increasing updates.
            Po = np.linalg.qr(P)[0]
            Pot = Po.T  # c x m or m x m if m < c
            R_A = Pot @ P  # c x c

            # pad V with zeros to create place for new singular vector
            #  (could be omitted to preserve size of V)
            _Vt = np.pad(self._Vt, ((0, 0), (0, c)))  # r x n + c
            nc = _Vt.shape[1]
            B = np.zeros((nc, c))  # n + c x c
            B[-c:, :] = 1.0
            N = _Vt @ B  # r x c
            V = _Vt.T  # n + c x r
            # Might be less numerically stable
            # VVT = V @ _Vt  # n + c x n + c
            # Q = (np.eye(nc) - VVT) @ B  # n + c x c
            Q = B - V @ N  # n + c x c
            Qot = np.linalg.qr(Q)[0].T  # c x n + c
            # R_B = Q.T @ Q  # c x c

            Z = np.zeros((c, self._n_components))  # c x r
            K = np.block([[np.diag(self._S), M], [Z, R_A]])  # r + c x r + c

            U_, S_, Vt_ = _svd(
                K,
                self._n_components,
                # v0=np.column_stack((self._U, Pot.T))[0,:],  # N > M
                v0=np.vstack((_Vt, Qot))[:, 0],  # N <= M
                solver=self.solver,
                random_state=self.seed,
            )  # r + c x r; ...; r x r + c

            U_ = np.column_stack((self._U, Po)) @ U_  # m x r
            Vt_ = Vt_ @ np.vstack((_Vt, Qot))  # r x n + c

            if self.force_orth:
                U_, S_, Vt_ = _orthogonalize(U_, S_, Vt_)

            self._U, self._S, self._Vt = U_, S_, Vt_

        self.n_seen += x.shape[0]

    def revert(self, x: dict[base.typing.FeatureName, Any] | np.ndarray, idx: int = 0) -> None:
        """Revert the OnlineSVD model.

        Parameters
        ----------
        x
            The input to revert the model.
        idx
            The index to revert the model.

        """
        c = 1 if isinstance(x, dict) else x.shape[0]
        nc = self._Vt.shape[1]
        B = np.zeros((nc, c))  # n + c x c
        B[-c:] = np.identity(c)
        # Schmid takes first c columns of Vt
        # N = _Vt @ B  # r x c
        if idx >= 0:
            N = self._Vt[:, idx : idx + c]  # r x c
        elif idx == -1:
            N = self._Vt[:, -c:]  # r x c
        else:
            N = self._Vt[:, -c + idx + 1 : idx + 1]  # r x c
        V = self._Vt.T  # n + c x r
        Q = B - V @ N  # n + c x c
        Qot = np.linalg.qr(Q)[0].T  # c x n + c; Orthonormal basis of column space of q

        S_ = np.pad(np.diag(self._S), ((0, c), (0, c)))  # r + c x r + c
        # For full-rank SVD, this results in nn == 1.
        NtN = N.T @ N  # c x c
        norm_n = np.sqrt(1.0 - NtN)  # c x c
        norm_n[np.isnan(norm_n)] = 0.0
        K = S_ @ (
            np.identity(S_.shape[0]) - np.vstack((N, np.zeros((c, c)))) @ np.vstack((N, norm_n)).T
        )  # r + c x r + c
        U_, S_, Vt_ = _svd(
            K,
            self._n_components,
            # Seems like this converges to different results
            v0=np.vstack((self._Vt, Qot))[:, 0],
            solver=self.solver,
            random_state=self.seed,
        )  # r + c x r; ...; r x r + c

        # Since the update is not rank-increasing, we can skip computation of P
        #  otherwise we do U_ = np.column_stack((self._U, P)) @ U_
        U_ = self._U @ U_[: self._n_components, :]  # m x r

        Vt_ = Vt_ @ np.vstack((self._Vt, Qot))[:, :-c]  # r x n
        # Vt_ = Vt_[:, : self.n_components] @ self._Vt[:, :-c]

        if self.force_orth:
            U_, S_, Vt_ = _orthogonalize(U_, S_, Vt_)

        self._U, self._S, self._Vt = U_, S_, Vt_
        self.n_seen -= c

    def learn_one(self, x: dict[base.typing.FeatureName, Any]) -> None:
        """Alias for update method."""
        self.update(self._dict_to_array(x))

    def _learn_many(self, X: np.ndarray) -> None:
        if self.n_seen == 0:
            self._init_first_pass(X)

        if hasattr(self, "_S"):
            if X.shape[0] <= self.n_features_in_:
                self.update(X)
            else:
                for X_part in [
                    X[i : i + self.n_features_in_]
                    for i in range(0, X.shape[0], self.n_features_in_)
                ]:
                    self.update(X_part)

        else:
            if np.linalg.matrix_rank(X.T) < self._n_components:
                raise ValueError(f"rank(X) must be >= n_components ({self._n_components})")
            self._U, self._S, self._Vt = _svd(
                X.T,
                self._n_components,
                solver=self.solver,
                random_state=self.seed,
            )

            self.n_seen = X.shape[0]

    def learn_many(self, X: IntoDataFrame) -> None:
        """Learn many samples from the data.

        Parameters
        ----------
        X
            The input to learn many samples from.

        """
        self._learn_many(self._frame_to_array(utils.dataframe.into_frame(X)))

    def transform_one(
        self, x: dict[base.typing.FeatureName, Any]
    ) -> dict[base.typing.FeatureName, Any]:
        r"""Reconstruct x via SVD subspace: :math:`\hat{x} = U U^T x`.

        Parameters
        ----------
        x
            The input to transform.

        Returns
        -------
        The reconstructed sample in original space.

        """
        # If transform one is called before any learning has been done
        if not hasattr(self, "_U"):
            return dict.fromkeys(x, 0.0)

        x_arr = self._dict_to_array(x)
        return dict(zip(self.feature_names_in_, (self._U @ (self._U.T @ x_arr)).tolist()))

    def transform_many(self, X: IntoDataFrameT) -> IntoDataFrameT:
        r"""Reconstruct X via SVD subspace: :math:`\hat{X} = U U^T X`.

        Parameters
        ----------
        X
            The input to transform.

        Returns
        -------
        The reconstructed samples in original space.

        """
        Xnw = utils.dataframe.into_frame(X)
        if not hasattr(self, "_U"):
            return Xnw.clone().to_native()
        Xt = self._frame_to_array(Xnw) @ self._U @ self._U.T
        return typing.cast(
            "IntoDataFrameT",
            utils.dataframe.to_native_frame(Xt, like=Xnw, columns=self.feature_names_in_),
        )
