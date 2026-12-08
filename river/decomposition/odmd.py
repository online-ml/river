"""Online Dynamic Mode Decomposition (DMD) in [River API](riverml.xyz).

This module contains the implementation of the Online DMD, Weighted Online DMD,
and DMD with Control algorithms. It is based on the paper by Zhang et al. [^1]
and implementation of authors available at
[GitHub](https://github.com/haozhg/odmd). However, this implementation provides
a more flexible interface aligned with River API covers and separates update
and revert methods to operate with Rolling and TimeRolling wrapers.

References
----------
[^1]: Zhang, H., Clarence Worth Rowley, Deem, E.A. and Cattafesta, L.N.
(2019). Online Dynamic Mode Decomposition for Time-Varying Systems. Siam
Journal on Applied Dynamical Systems, 18(3), pp.1586-1609.
doi:[10.1137/18m1192329](https://doi.org/10.1137/18m1192329).

"""

from __future__ import annotations

import typing
from typing import Any, Literal

import numpy as np
import scipy as sp

from river import base, utils

from .osvd import OnlineSVD, _frame_to_array

if typing.TYPE_CHECKING:
    import narwhals.stable.v2 as nw
    from narwhals.stable.v2.typing import IntoDataFrame, IntoDataFrameT

__all__ = [
    "OnlineDMD",
    "OnlineDMDwC",
]


class OnlineDMD(base.MultiTargetRegressor, base.Transformer):
    r"""Online Dynamic Mode Decomposition (DMD).

    This regressor is a class that implements online dynamic mode decomposition
    The time complexity (multiply-add operation for one iteration) is O(4n^2),
    and space complexity is O(2n^2), where n is the state dimension.

    This estimator supports learning with mini-batches with same time and space
    complexity as the online learning. It can be used as Rolling or TimeRolling
    estimator when all modes are kept.

    OnlineDMD implements `transform_one` and `transform_many` methods like
    unsupervised MiniBatchTransformer. In such case, we may use `learn_one`
    without `y` and `learn_many` without `Y` to learn the model.
    In that case OnlineDMD preserves previous snapshot and uses it as x while
    current snapshot is used as y, therefore, being delayed by one sample.

    At time step t, define two matrices X(t) = [x(1),x(2),...,x(t)],
    Y(t) = [y(1),y(2),...,y(t)], that contain all the past snapshot pairs,
    where x(t), y(t) are the n dimensional state vector, y(t) = f(x(t)) is
    the image of x(t), f() is the dynamics.

    Here, if the (discrete-time) dynamics are given by z(t) = f(z(t-1)),
    then x(t), y(t) should be measurements correponding to consecutive
    states z(t-1) and z(t).

    An exponential weighting factor can be used to place more weight on
    recent data.

    The keys of the first `x` fix the state variables, and `y` is matched to
    them by name. Keys that are missing later count as 0, and new keys are
    ignored.

    Parameters
    ----------
    r
        Number of modes to keep. If 0 (default), all modes are kept.
    w
        Weighting factor in (0,1]. Smaller value allows more adpative
        learning, but too small weighting may result in model identification
        instability (relies only on limited recent snapshots).
    initialize
        Number of snapshot pairs used to initialize A and P with a batch
        least-squares fit. If smaller than the number of modes kept, it is
        raised to that number. If 0, A starts as the identity matrix and P as
        a large multiple of the identity. Defaults to 1.
    exponential_weighting
        Whether to use exponential weighting in revert. Required to revert
        when w < 1.
    eig_rtol
        Relative tolerance for reusing the last eigendecomposition. Eigenvalues
        and modes are recomputed only when A has changed by more than this.
        None recomputes after every update.
    seed
        Random seed for the sparse SVD used when `r` truncates the modes.

    Attributes
    ----------
    m
        state dimension x(t) as in z(t) = f(z(t-1)) or y(t) = f(t, x(t))
    n_seen
        number of seen samples (read-only), reverted if windowed
    feature_names_in_
        list of feature names. Used for dict inputs.
    A
        DMD matrix, size n by n (non-Hermitian)
    _P
        inverse of covariance matrix of X (symmetric)

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from river import decomposition

    >>> n = 101; freq = 2.; tspan = np.linspace(0, 10, n); dt = 0.1
    >>> a1 = 1; a2 = 1; phase1 = -np.pi; phase2 = np.pi / 2
    >>> w1 = np.cos(np.pi * freq * tspan)
    >>> w2 = -np.sin(np.pi * freq * tspan)
    >>> df = pd.DataFrame({'w1': w1[:-1], 'w2': w2[:-1]})

    >>> model = decomposition.OnlineDMD(r=2, w=0.1, initialize=0)
    >>> X, Y = df.iloc[:-1], df.shift(-1).iloc[:-1]

    >>> for (_, x), (_, y) in zip(X.iterrows(), Y.iterrows()):
    ...     x, y = x.to_dict(), y.to_dict()
    ...     model.learn_one(x, y)
    >>> eig, _ =  np.log(model.eig[0]) / dt
    >>> r, i = eig.real, eig.imag
    >>> bool(np.isclose(eig.real, 0.))
    True
    >>> bool(np.isclose(eig.imag, np.pi * freq))
    True

    >>> model.xi  # doctest: +SKIP
    array([0.54244, 0.54244])

    >>> from river.utils import Rolling
    >>> model = Rolling(decomposition.OnlineDMD, window_size=10, r=2, w=1.)
    >>> X, Y = df.iloc[:-1], df.shift(-1).iloc[:-1]

    >>> for (_, x), (_, y) in zip(X.iterrows(), Y.iterrows()):
    ...     x, y = x.to_dict(), y.to_dict()
    ...     model.update(x, y)

    >>> eig, _ =  np.log(model.eig[0]) / dt
    >>> r, i = eig.real, eig.imag
    >>> bool(np.isclose(eig.real, 0.))
    True
    >>> bool(np.isclose(eig.imag, np.pi * freq))
    True

    >>> bool(np.isclose(model.truncation_error(X.values, Y.values), 0))
    True

    >>> w_pred = model.predict_one({'w1': w1[-2], 'w2': w2[-2]})
    >>> bool(np.allclose(list(w_pred.values()), [w1[-1], w2[-1]]))
    True

    >>> w_pred = model.predict_horizon({'w1': 1, 'w2': 0}, 10)
    >>> bool(np.allclose(w_pred.T, [w1[1:11], w2[1:11]]))
    True

    Error when w is out of range:
    >>> decomposition.OnlineDMD(w=0)
    Traceback (most recent call last):
        ...
    ValueError: w must be in (0, 1]
    >>> decomposition.OnlineDMD(w=2)
    Traceback (most recent call last):
        ...
    ValueError: w must be in (0, 1]

    Error when eig_rtol is out of range:
    >>> decomposition.OnlineDMD(eig_rtol=1.5)
    Traceback (most recent call last):
        ...
    ValueError: eig_rtol must be in [0.0, 1.0) or None

    Unsupervised learning (learn_one without y):
    >>> model_u = decomposition.OnlineDMD(r=2, w=0.1, initialize=0)
    >>> for _, row in df.iterrows():
    ...     model_u.learn_one(row.to_dict())
    >>> eig_u, _ = np.log(model_u.eig[0]) / dt
    >>> bool(np.isclose(eig_u.imag, np.pi * freq))
    True

    Exponential weighting:
    >>> model_ew = decomposition.OnlineDMD(r=2, w=0.95, exponential_weighting=True, initialize=0)
    >>> for (_, x_), (_, y_) in zip(X.iterrows(), Y.iterrows()):
    ...     model_ew.learn_one(x_.to_dict(), y_.to_dict())
    >>> bool(np.isfinite(model_ew.eig[0]).all())
    True

    a_allclose property with eig_rtol:
    >>> model_ac = decomposition.OnlineDMD(r=2, w=1.0, eig_rtol=0.1, initialize=0)
    >>> for (_, x_), (_, y_) in zip(X.iterrows(), Y.iterrows()):
    ...     model_ac.learn_one(x_.to_dict(), y_.to_dict())
    >>> isinstance(model_ac.a_allclose, bool)
    True

    a_allclose returns False when eig_rtol is None:
    >>> model_no_rtol = decomposition.OnlineDMD(r=2, w=1.0, initialize=0)
    >>> for (_, x_), (_, y_) in zip(X.iterrows(), Y.iterrows()):
    ...     model_no_rtol.learn_one(x_.to_dict(), y_.to_dict())
    >>> model_no_rtol.a_allclose
    False

    Predict one:
    >>> w_pred = model.predict_one({'w1': w1[-2], 'w2': w2[-2]})
    >>> bool(np.allclose(list(w_pred.values()), [w1[-1], w2[-1]]))
    True

    Revert before initialization raises RuntimeError:
    >>> model_rv = decomposition.OnlineDMD(r=2, w=1.0, initialize=10)
    >>> model_rv.learn_one({'w1': 1.0, 'w2': 0.0}, {'w1': 0.0, 'w2': 1.0})
    >>> model_rv.revert({'w1': 1.0, 'w2': 0.0}, {'w1': 0.0, 'w2': 1.0})
    Traceback (most recent call last):
        ...
    RuntimeError: Cannot revert OnlineDMD before initialization...

    learn_many without Y (unsupervised):
    >>> model_um = decomposition.OnlineDMD(r=2, w=1.0, initialize=0)
    >>> model_um.learn_many(df)
    >>> bool(np.isfinite(model_um.eig[0]).all())
    True

    update_many with Y=None and numpy array:
    >>> model_um2 = decomposition.OnlineDMD(r=2, w=1.0, initialize=0)
    >>> model_um2.update_many(df.values)
    >>> bool(np.isfinite(model_um2.eig[0]).all())
    True

    Truncated DMD (r < m): modes property
    >>> model_tr = decomposition.OnlineDMD(r=1, w=1.0, initialize=10)
    >>> for (_, x_), (_, y_) in zip(X.iterrows(), Y.iterrows()):
    ...     model_tr.learn_one(x_.to_dict(), y_.to_dict())
    >>> model_tr.modes.shape
    (2, 1)

    xi property:
    >>> model.xi.shape
    (2,)

    transform_one before learning returns zeros:
    >>> model_tf = decomposition.OnlineDMD(r=2, w=1.0, initialize=0)
    >>> all(v == 0.0 for v in model_tf.transform_one({'w1': 1.0, 'w2': 0.0}).values())
    True

    transform_one after learning projects via modes:
    >>> result = model.transform_one({'w1': 1.0, 'w2': 0.0})
    >>> len(result) == 2
    True

    transform_many projects batch via modes:
    >>> Xt = model.transform_many(df.iloc[:5])
    >>> Xt.shape
    (5, 2)

    forecast method uses _x_last from unsupervised mode:
    >>> model_fc = decomposition.OnlineDMD(r=2, w=1.0, initialize=0)
    >>> for _, row in df.iterrows():
    ...     model_fc.learn_one(row.to_dict())
    >>> preds = model_fc.forecast(3)
    >>> len(preds)
    3

    forecast when SVD not initialized returns zeros:
    >>> model_fc0 = decomposition.OnlineDMD(r=1, w=1.0, initialize=0)
    >>> model_fc0._x_last = np.array([1.0, 0.0])
    >>> model_fc0.forecast(2)
    [0.0, 0.0]

    update_many rank check ValueError:
    >>> model_rk = decomposition.OnlineDMD(r=2, w=1.0, initialize=0)
    >>> model_rk.update_many(np.ones((5, 2)), np.ones((5, 2)))
    Traceback (most recent call last):
        ...
    ValueError: Failed rank(X) [1] >= n_modes [2]...

    References
    ----------
    [^1]: Zhang, H., Clarence Worth Rowley, Deem, E.A. and Cattafesta, L.N.
    (2019). Online Dynamic Mode Decomposition for Time-Varying Systems.
    Siam Journal on Applied Dynamical Systems, 18(3), pp.1586-1609.
    doi:[10.1137/18m1192329](https://doi.org/10.1137/18m1192329).

    """

    def __init__(
        self,
        r: int = 0,
        w: float = 1.0,
        initialize: int = 1,
        exponential_weighting: bool = False,
        eig_rtol: float | None = None,
        seed: int | None = None,
    ) -> None:
        self.r = r
        self._r = int(r)
        if self._r != 0:
            # Forcing orthogonality makes the results more unstable
            self._svd = OnlineSVD(
                n_components=self._r,
                seed=seed,
            )
        self.w = w
        if not (0 < self.w <= 1):
            raise ValueError("w must be in (0, 1]")
        self.initialize = initialize
        self._initialize = int(initialize)
        self.exponential_weighting = exponential_weighting
        self.eig_rtol = eig_rtol
        if self.eig_rtol is not None and not (0.0 <= self.eig_rtol < 1.0):
            raise ValueError("eig_rtol must be in [0.0, 1.0) or None")
        self.seed = seed

        self.m: int
        self.n_seen: int = 0
        self.feature_names_in_: list[base.typing.FeatureName]
        self.A: np.ndarray
        self._P: np.ndarray
        self._Y: np.ndarray  # for xi and modes computation
        self._x_last: np.ndarray
        self._x_first: np.ndarray

        self._A_last: np.ndarray
        self._a_allclose: bool = False

        # Properties to be reset at each update
        self._eig: tuple[np.ndarray, np.ndarray] | None = None
        self._modes: np.ndarray | None = None
        self._xi: np.ndarray | None = None

    @property
    def _supervised(self) -> bool:
        return False

    def _unit_test_skips(self) -> set[str]:
        return {"check_learn_many_matches_learn_one"}

    def _to_array(self, x: dict[base.typing.FeatureName, Any] | np.ndarray) -> np.ndarray:
        if isinstance(x, np.ndarray):
            x = np.ravel(x)
            if not hasattr(self, "feature_names_in_"):
                self.feature_names_in_ = list(range(x.shape[0]))
            return x
        if not hasattr(self, "feature_names_in_"):
            self.feature_names_in_ = sorted(x, key=str)
        return np.array([x.get(k, 0.0) for k in self.feature_names_in_], dtype=float)

    def _frame_to_array(self, X: nw.DataFrame[Any]) -> np.ndarray:
        if not hasattr(self, "feature_names_in_"):
            self.feature_names_in_ = sorted(X.columns, key=str)
        return _frame_to_array(X, self.feature_names_in_)

    @property
    def eig(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute DMD eigenvalues and DMD modes at current step."""
        if self._eig is None:
            # Need to check if SVD is initialized in case r < m. Otherwise, transformation will fail.
            # Explore faster ways to compute eig
            # Find out whether Phi should have imaginary part
            Lambda, Phi = sp.linalg.eig(self.A, check_finite=False)
            # Find out if I should sort this
            sort_idx = np.argsort(Lambda)[::-1]
            if not np.array_equal(sort_idx, range(len(Lambda))):
                Lambda = Lambda[sort_idx]
                Phi = Phi[:, sort_idx]
            self._eig = Lambda, Phi
        return self._eig

    @property
    def modes(self) -> np.ndarray:
        """Reconstruct high dimensional discrete-time DMD modes."""
        if self._modes is None:
            _, Phi_comp = self.eig
            if self._r < self.m:
                self._modes = self._svd._U @ np.diag(1 / self._svd._S) @ Phi_comp
            else:
                self._modes = Phi_comp
        return self._modes

    @property
    def xi(self) -> np.ndarray:
        """Amlitudes of the singular values of the input matrix."""
        if self._xi is None:
            Lambda, Phi = self.eig
            # Compute Discrete temporal dynamics matrix (Vandermonde matrix).
            C = np.vander(Lambda, self.n_seen, increasing=True)

            from scipy.optimize import minimize

            def objective_function(x: np.ndarray) -> float:
                return float(
                    np.linalg.norm(self._Y[:, : self._r].T - Phi @ np.diag(x) @ C, "fro")
                    + 0.5 * np.linalg.norm(x, 1)
                )

            # Minimize the objective function
            xi = minimize(objective_function, np.ones(self._r)).x
            self._xi = xi
        return self._xi

    @property
    def a_allclose(self) -> bool:
        """Check if A has changed since last update of eigenvalues."""
        if self.eig_rtol is None:
            return False
        return bool(
            np.allclose(
                np.abs(self._A_last[: self.A.shape[0], : self.A.shape[1]]),
                np.abs(self.A),
                rtol=self.eig_rtol,
            )
        )

    def _init_update(self) -> None:
        if self._r == 0:
            self._r = self.m
        if self._initialize > 0 and self._initialize < self._r:
            self._initialize = self._r

        self.A = np.eye(self._r)
        self._A_last = self.A.copy()
        self._X_init = np.empty((self._initialize, self.m))
        self._Y_init = np.empty((self._initialize, self.m))
        self._Y = np.empty((0, self.m))

    def _truncate_w_svd(
        self,
        x: np.ndarray,
        y: np.ndarray,
        svd_modify: Literal["update", "revert"] | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        U_prev = getattr(self._svd, "_U", None)
        # We can update svd on x now without leaking new sample which is in y
        if svd_modify == "update":
            if x.shape[0] > 1:
                self._svd._learn_many(x)
            else:
                self._svd.update(x)
        elif svd_modify == "revert":
            self._svd.revert(x)
        if not hasattr(self._svd, "_U"):
            return None
        _U = self._svd._U
        _UU = np.eye(_U.shape[1]) if U_prev is None else _U.T @ U_prev
        x = x @ _U
        # p != self.m and p == self.A.shape[0] in case of DMDwC
        p = self.A.shape[0]
        y = y @ _U[: y.shape[1], :p]
        # Check if A is square
        if self.A.shape[0] == self.A.shape[1]:
            self.A = _UU @ self.A @ _UU.T
        # If A is not square, it is called by DMDwC
        else:
            _UUp = _UU[:p, :p]
            self.A = _UUp @ self.A @ _UU.T
        self._P = np.linalg.inv(_UU @ np.linalg.inv(self._P) @ _UU.T)

        return x, y

    def _truncate(
        self, x: np.ndarray, y: np.ndarray, svd_modify: Literal["update", "revert"]
    ) -> tuple[np.ndarray, np.ndarray] | None:
        if self._r < self.m:
            return self._truncate_w_svd(x, y, svd_modify=svd_modify)
        return x, y

    @property
    def _has_basis(self) -> bool:
        return hasattr(self, "_P") and (self._r >= self.m or hasattr(self._svd, "_U"))

    def _update_a_p(
        self, X: np.ndarray, Y: np.ndarray, W: float | np.ndarray, forget: float
    ) -> None:
        Xt = X.T
        AX = self.A.dot(Xt)
        PX = self._P.dot(Xt)
        PXt = PX.T
        Gamma = np.linalg.inv(W + X.dot(PX))
        # update A on new data
        self.A += (Y.T - AX).dot(Gamma).dot(PXt)
        # update P, group Px*Px' to ensure positive definite
        self._P = (self._P - PX.dot(Gamma).dot(PXt)) / forget
        # Symmetrize P to ensure positive definiteness
        # Any matrix congruent to a symmetric matrix is again symmetric: if X
        #  is a symmetric matrix, then so is A@X@A.T for any matrix A.
        self._P = (self._P + self._P.T) / 2

        # Reset properties
        if not self.a_allclose:
            self._eig = None
            self._A_last = self.A.copy()
        self._modes = None

    def update(
        self,
        x: dict[base.typing.FeatureName, Any] | np.ndarray,
        y: dict[base.typing.FeatureName, Any] | np.ndarray | None = None,
    ) -> None:
        """Update the DMD computation with a new pair of snapshots (x, y).

        Here, if the (discrete-time) dynamics are given by z(t) = f(z(t-1)),
        then (x,y) should be measurements correponding to consecutive states
        z(t-1) and z(t).

        Parameters
        ----------
        x
            1D array, shape (m, ), x(t) as in y(t) = f(t, x(t))
        y
            1D array, shape (m, ), y(t) as in y(t) = f(t, x(t))

        """
        x_arr = self._to_array(x)
        # If Hankelizer is used, we need to use DMD without y
        if y is None:
            if not hasattr(self, "_x_last"):
                self._x_last = x_arr
                return
            y_arr = x_arr
            x_arr = self._x_last
            self._x_last = y_arr
        else:
            y_arr = self._to_array(y)
        x_ = x_arr.reshape(1, -1)
        y_ = y_arr.reshape(1, -1)

        # Initialize properties which depend on the shape of x
        if self.n_seen == 0:
            self.m = x_.shape[1]
            self._init_update()

        # Collect buffer of past snapshots to compute modes and xi
        if self._Y.shape[0] <= self.n_seen + 1:
            self._Y = np.vstack([self._Y, y_])
        if self._Y.shape[0] > self.n_seen + 1:
            self._Y = self._Y[-(self.n_seen + 1) :, :]

        # Initialize A and P with first self.initialize snapshot pairs
        if bool(self._initialize) and self.n_seen < self._initialize:
            self._X_init[self.n_seen, :] = x_
            self._Y_init[self.n_seen, :] = y_
            if self.n_seen == self._initialize - 1:
                if np.linalg.matrix_rank(self._X_init) < self._r:
                    self._replay_without_initialization()
                    return
                self.update_many(self._X_init, self._Y_init)
                # revert the number of seen samples to avoid doubling
                self.n_seen -= self._X_init.shape[0]
                del self._X_init, self._Y_init
        # Update incrementally if initialized
        else:
            if self.n_seen == 0:
                epsilon = 1e-15
                alpha = 1.0 / epsilon
                self._P = alpha * np.identity(self._r)
            truncated = self._truncate(x_, y_, "update")
            if truncated is not None:
                self._update_a_p(*truncated, 1.0, self.w)

        self.n_seen += 1

    def _replay_without_initialization(self) -> None:
        X_init, Y_init = self._X_init, self._Y_init
        self._initialize = 0
        self.n_seen = 0
        for x, y in zip(X_init, Y_init):
            OnlineDMD.update(self, x, y)

    def learn_one(
        self,
        x: dict[base.typing.FeatureName, Any],
        y: dict[base.typing.FeatureName, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Alias for update method."""
        if not x and not hasattr(self, "feature_names_in_"):
            return
        self.update(x, y)

    def _check_revert(self, y: Any) -> None:
        if hasattr(self, "m") and self._r < self.m:
            raise NotImplementedError(
                f"Reverting a truncated {self.__class__.__name__} (fewer modes than "
                "features) is not implemented. Keep all modes to use Rolling or TimeRolling."
            )
        if self.n_seen < self._initialize:
            raise RuntimeError(
                f"Cannot revert {self.__class__.__name__} before "
                "initialization. If used with Rolling or TimeRolling, window "
                f"size should be increased to {self._initialize + 1 if y is None else 0}."
            )
        if self.w < 1 and not self.exponential_weighting:
            raise ValueError(
                f"Cannot revert {self.__class__.__name__} with w < 1 unless "
                "exponential_weighting=True."
            )

    def revert(
        self,
        x: dict[base.typing.FeatureName, Any] | np.ndarray,
        y: dict[base.typing.FeatureName, Any] | np.ndarray | None = None,
    ) -> None:
        """Gradually forget the older snapshots and revert the DMD computation.

        Compatible with Rolling and TimeRolling wrappers. Raises
        NotImplementedError for a truncated model (r < m).

        Note:
            On long time-varying sequences with small dt, accumulated numerical
            noise from repeated rank-1 downdates can degrade eigenvalue
            estimates (e.g. losing small imaginary components). This is
            platform-dependent (different BLAS backends accumulate errors
            differently). For better accuracy, prefer exponential weighting
            (``w < 1``) over Rolling when the system is strongly time-varying.

        Parameters
        ----------
        x
            1D array, shape (1, m), x(t) as in y(t) = f(t, x(t))
        y
            1D array, shape (1, m), y(t) as in y(t) = f(t, x(t))

        """
        self._check_revert(y)
        x_arr = self._to_array(x)
        if y is None:
            if not hasattr(self, "_x_first"):
                self._x_first = x_arr
                return
            y_arr = x_arr
            x_arr = self._x_first
            self._x_first = y_arr
        else:
            y_arr = self._to_array(y)
        x_ = x_arr.reshape(1, -1)
        y_ = y_arr.reshape(1, -1)

        truncated = self._truncate(x_, y_, "revert")

        # Apply exponential weighting factor
        if self.exponential_weighting:
            weight = 1.0 / -(self.w**self.n_seen)
        else:
            weight = -1.0

        if truncated is not None:
            self._update_a_p(*truncated, weight, 1.0)

        self.n_seen -= 1

    def _update_many(self, X: np.ndarray, Y: np.ndarray) -> None:
        """Update the DMD computation with a new batch of snapshots (X,Y).

        This method brings no change in theoretical time and space complexity.
        However, it allows parallel computing by vectorizing update in loop.

        Parameters
        ----------
        X
            The input snapshot matrix of shape (p, m), where p is the number of snapshots and m is the number of features.
        Y
            The output snapshot matrix of shape (p, m), where p is the number of snapshots and m is the number of features.

        """
        p = X.shape[0]
        # Zhang (2019): Gamma = (C^{-1}  U^T P U )^{-1} )
        C_inv = np.diag(self.w ** np.arange(p))

        truncated = self._truncate(X, Y, "update")
        if truncated is not None:
            self._update_a_p(*truncated, C_inv, self.w**p)

    def update_many(self, X: np.ndarray, Y: np.ndarray | None = None) -> None:
        """Learn the OnlineDMD model using multiple snapshot pairs.

        Useful for initializing the model with a batch of snapshot pairs.
        Otherwise, it is equivalent to calling update method in a loop.

        Parameters
        ----------
        X
            The input snapshot matrix of shape (p, m), where p is the number of snapshots and m is the number of features.
        Y
            The output snapshot matrix of shape (p, m), where p is the number of snapshots and m is the number of features.

        """
        if Y is None:
            if hasattr(self, "_x_last"):
                X = np.vstack([self._x_last, X])
            self._x_last = X[-1]
            Y = X[1:]
            X = X[:-1]
        if not hasattr(self, "feature_names_in_"):
            self.feature_names_in_ = list(range(X.shape[1]))

        # necessary condition for over-constrained initialization
        n = X.shape[0]

        self.n_seen += n

        # Initialize A and P with first p snapshot pairs
        if not hasattr(self, "_P"):
            # Exponential weighting factor - older snapshots are weighted less
            if self.exponential_weighting:
                weights = (np.sqrt(self.w) ** np.arange(n - 1, -1, -1))[:, np.newaxis]
            else:
                weights = np.ones((n, 1))
            Xqhat, Yqhat = weights * X, weights * Y

            self.m = X.shape[1]
            if self._r == 0:
                self._r = self.m

            _rank_X = np.linalg.matrix_rank(X)
            if not _rank_X >= self._r:
                raise ValueError(
                    f"Failed rank(X) [{_rank_X}] >= n_modes [{self._r}].\n"
                    "Increase the number of snapshots (increase initialize "
                    f"[{self._initialize}] if learn_many was not called "
                    "directly) or reduce the number of modes."
                )
            XX = Xqhat.T @ Xqhat
            # Perform truncated DMD
            if self._r < self.m:
                self._svd._learn_many(Xqhat)
                _U, _S, _V = self._svd._U, self._svd._S, self._svd._Vt

                _m = Yqhat.shape[1]
                _l = self.m - _m

                # DMDwC, A = U.T @ K @ U; B = U.T @ K [Proctor (2016)]
                if _l != 0:
                    _UU = _U.T @ np.vstack([_U[:_m], np.eye(_l, self._r)])
                # DMD, A = U.T @ K @ U
                else:
                    _UU = np.eye(self._r)

                # Verify if equivalent to Proctor (2016). They compute U_hat from SVD(Y), we select the first r columns of U
                self.A = (_U.T[:, : Yqhat.shape[1]] @ Yqhat.T @ _V.T @ np.diag(1 / _S)) @ _UU
                self._P = np.linalg.inv(_U.T @ XX @ _U) / self.w
            # Perform exact DMD
            else:
                self.A = Yqhat.T.dot(np.linalg.pinv(Xqhat.T))
                self._P = np.linalg.inv(XX) / self.w

            self._A_last = self.A.copy()
            # Store the last p snapshots for xi computation
            self._Y = Yqhat
            self._initialize = 0
        # Update incrementally if initialized
        # Zhang (2019): "single rank-s update is roughly the same as applying
        #  the rank-1 formula s times"
        else:
            self._update_many(X, Y)
            if self._Y.shape[0] <= self.n_seen:
                self._Y = np.vstack([self._Y, Y])
            if self._Y.shape[0] > self.n_seen:
                self._Y = self._Y[-(self.n_seen) :, :]

    def learn_many(self, X: IntoDataFrame, Y: IntoDataFrame | None = None) -> None:
        """Allias for update_many method."""
        X_np = self._frame_to_array(utils.dataframe.into_frame(X))
        Y_np = None if Y is None else self._frame_to_array(utils.dataframe.into_frame(Y))
        self.update_many(X_np, Y_np)

    def _reconstruct_a(self) -> np.ndarray:
        # Map A back to original space
        A: np.ndarray = self.A
        if self._r < self.m:
            A = self._svd._U @ self.A @ self._svd._U.T
        return A

    def predict_one(
        self, x: dict[base.typing.FeatureName, Any]
    ) -> dict[base.typing.FeatureName, Any]:
        """Predicts the next state given the current state.

        Parameters
        ----------
        x
            The current state as a dictionary.

        Returns
        -------
        The predicted next state.

        """
        if not self._has_basis:
            return dict.fromkeys(x, 0.0)
        result = (self._reconstruct_a() @ self._to_array(x)).real
        return dict(zip(self.feature_names_in_, result.tolist()))

    def predict_horizon(
        self, x: dict[base.typing.FeatureName, Any] | np.ndarray, horizon: int
    ) -> np.ndarray:
        """Predicts multiple future values based on the given initial value.

        Parameters
        ----------
        x
            The initial value.
        horizon
            The number of future values to predict.

        Returns
        -------
        An array containing the predicted future values.

        """
        A = self._reconstruct_a()
        mat = np.zeros((horizon + 1, self.m))
        mat[0, :] = self._to_array(x)
        for s in range(1, horizon + 1):
            mat[s, :] = (A @ mat[s - 1, :]).real
        return mat[1:, :]

    def forecast(self, horizon: int) -> list[float]:
        """Forecast the next state given the current state.

        Parameters
        ----------
        horizon
            The number of future values to predict.

        Returns
        -------
        The predicted future values.

        """
        x = self._x_last
        if not hasattr(self, "m"):
            self.m = len(x)
        # Map A back to original space
        if self._r < self.m:
            if hasattr(self._svd, "_U"):
                A = self._svd._U @ self.A @ self._svd._U.T
            else:
                return [0.0] * horizon
        else:
            A = self.A
        mat = np.zeros((horizon + 1, self.m))
        mat[0, :] = x
        for s in range(1, horizon + 1):
            mat[s, :] = (A @ mat[s - 1, :]).real
        return list(mat[1:, -1].flatten())

    def truncation_error(self, X: np.ndarray, Y: np.ndarray) -> float:
        """Compute the truncation error of the DMD model on the given data.

        Since this implementation computes exact DMD, the truncation error is relevant only for initialization.

        Parameters
        ----------
        X
            2D array, shape (p, m), matrix [x(1),x(2),...x(p)]
        Y
            2D array, shape (p, m), matrix [y(1),y(2),...y(p)]

        Returns
        -------
        Truncation error of the DMD model

        """
        Y_hat = self.A @ X.T
        return float(np.linalg.norm(Y - Y_hat.T) / np.linalg.norm(Y))

    def transform_one(
        self, x: dict[base.typing.FeatureName, Any]
    ) -> dict[base.typing.FeatureName, Any]:
        r"""Reconstruct x via DMD mode subspace: :math:`\hat{x} = \Phi \Phi^T x`.

        Parameters
        ----------
        x
            The input to transform.

        Returns
        -------
        The reconstructed input in original space.

        """
        if not hasattr(self, "A") or (hasattr(self, "_svd") and not hasattr(self._svd, "_U")):
            return dict.fromkeys(x, 0.0)
        M = self.modes
        x_hat = (M @ (M.T @ self._to_array(x))).real
        return dict(zip(self.feature_names_in_, x_hat.tolist()))

    def transform_many(self, X: IntoDataFrameT) -> IntoDataFrameT:
        r"""Reconstruct X via DMD mode subspace: :math:`\hat{X} = \Phi \Phi^T X`.

        Parameters
        ----------
        X
            The input to transform.

        Returns
        -------
        The reconstructed input in original space.

        """
        Xnw = utils.dataframe.into_frame(X)
        if not hasattr(self, "A") or (hasattr(self, "_svd") and not hasattr(self._svd, "_U")):
            return Xnw.clone().to_native()
        M = self.modes
        # Φ Φᵀ X  (reconstruction via mode subspace)
        X_hat = (self._frame_to_array(Xnw) @ M @ M.T).real
        return typing.cast(
            "IntoDataFrameT",
            utils.dataframe.to_native_frame(X_hat, like=Xnw, columns=self.feature_names_in_),
        )


class OnlineDMDwC(OnlineDMD):
    r"""Online Dynamic Mode Decomposition (DMD) with Control.

    This regressor is a class that implements online dynamic mode decomposition
    The time complexity (multiply-add operation for one iteration) is O(4n^2),
    and space complexity is O(2n^2), where n is the state dimension.

    This estimator supports learning with mini-batches with same time and space
    complexity as the online learning.

    At time step t, define three matrices X(t) = [x(1),x(2),...,x(t)],
    Y(t) = [y(1),y(2),...,y(t)], U(t) = [U(1),U(2),...,U(t)] that contain all
    the past snapshot pairs, where x(t), y(t) are the n dimensional state
    vectors, and u(t) is m dimensional control input vector, given by
    y(t) = f(x(t), u(t)).

    x(t), y(t) should be measurements correponding to consecutive states z(t-1)
    and z(t).

    An exponential weighting factor can be used to place more weight on
    recent data.

    Parameters
    ----------
    B
        control matrix, size n by m. If None, the control matrix will be
        identified from the snapshots. Defaults to None.
    p
        truncation of states. If 0 (default), compute exact DMD. Values below
        the number of states need a known B.
    q
        truncation of control. If 0 (default), compute exact DMD. Values below
        the number of controls are not implemented.
    w
        weighting factor in (0,1]. Smaller value allows more adpative
        learning, but too small weighting may result in model identification
        instability (relies only on limited recent snapshots).
    initialize
        number of snapshot pairs used to initialize A, B and P with a batch
        least-squares fit. If smaller than the number of modes kept (p + q,
        or p when B is known), it is raised to that number. If 0, A starts as
        the identity matrix and P as a large multiple of the identity.
        Defaults to 1.
    exponential_weighting
        whether to use exponential weighting in revert. Required to revert
        when w < 1.
    eig_rtol
        Relative tolerance for reusing the last eigendecomposition. Eigenvalues
        and modes are recomputed only when A has changed by more than this.
        None recomputes after every update.
    seed
        Random seed for the sparse SVD used when the states or control are truncated.

    Attributes
    ----------
    m
        augumented state dimension. if B is None, m = x.shape[1], else m = x.shape[1] + u.shape[1]
    n_seen
        number of seen samples (read-only), reverted if windowed
    A
        DMD matrix, size n by n
    _P
        inverse of covariance matrix of X

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from river import decomposition

    >>> n = 101
    >>> freq = 2.0
    >>> tspan = np.linspace(0, 10, n)
    >>> dt = 0.1
    >>> a1 = 1
    >>> a2 = 1
    >>> phase1 = -np.pi
    >>> phase2 = np.pi / 2
    >>> w1 = np.cos(np.pi * freq * tspan)
    >>> w2 = -np.sin(np.pi * freq * tspan)
    >>> u_ = np.ones(n)
    >>> u_[tspan > 5] *= 2
    >>> w1[tspan > 5] *= 2
    >>> w2[tspan > 5] *= 2
    >>> df = pd.DataFrame({"w1": w1[:-1], "w2": w2[:-1]})
    >>> U = pd.DataFrame({"u": u_[:-2]})

    >>> model = decomposition.OnlineDMDwC(p=2, q=1, w=0.1, initialize=4)
    >>> X, Y = df.iloc[:-1], df.shift(-1).iloc[:-1]

    >>> for (_, x), (_, y), (_, u) in zip(X.iterrows(), Y.iterrows(), U.iterrows()):
    ...     x, y, u = x.to_dict(), y.to_dict(), u.to_dict()
    ...     model.learn_one(x, y, u)
    >>> eig, _ = np.log(model.eig[0]) / dt
    >>> r, i = eig.real, eig.imag
    >>> bool(np.isclose(eig.real, 0.0))
    True
    >>> bool(np.isclose(eig.imag, np.pi * freq))
    True

    Supports mini-batch learning:

    >>> from river.utils import Rolling

    >>> model = Rolling(decomposition.OnlineDMDwC, window_size=10, p=2, q=1, w=1.0)
    >>> X, Y = df.iloc[:-1], df.shift(-1).iloc[:-1]

    >>> for (_, x), (_, y), (_, u) in zip(X.iterrows(), Y.iterrows(), U.iterrows()):
    ...     x, y, u = x.to_dict(), y.to_dict(), u.to_dict()
    ...     model.update(x, y, u)

    >>> eig, _ = np.log(model.eig[0]) / dt
    >>> r, i = eig.real, eig.imag
    >>> bool(np.isclose(eig.real, 0.0))
    True
    >>> bool(np.isclose(eig.imag, np.pi * freq))
    True

    >>> w_pred = model.predict_one(
    ...     {'w1': w1[-2], 'w2': w2[-2]},
    ...     u={'u': u_[-2]},
    ... )
    >>> bool(np.allclose(list(w_pred.values()), [w1[-1], w2[-1]]))
    True

    >>> w_pred = model.predict_horizon({'w1': 1, 'w2': 0}, 10, np.ones((10, 1)))
    >>> bool(np.allclose(w_pred.T, [w1[1:11], w2[1:11]]))
    True

    predict_one without control uses the state dynamics only:
    >>> w_pred_nc = model.predict_one({'w1': w1[-2], 'w2': w2[-2]})
    >>> len(w_pred_nc) == 2
    True

    predict_horizon without U uses the state dynamics only (known B variant):
    >>> B_ph = np.array([[1.0], [0.0]])
    >>> model_ph = decomposition.OnlineDMDwC(B=B_ph, p=2, q=1, w=0.1, initialize=4)
    >>> for (_, x_r), (_, y_r), (_, u_r) in zip(
    ...     X.iterrows(), Y.iterrows(), U.iterrows()
    ... ):
    ...     model_ph.learn_one(x_r.to_dict(), y_r.to_dict(), u_r.to_dict())
    >>> w_pred_nc_h = model_ph.predict_horizon({'w1': 1, 'w2': 0}, 3)
    >>> w_pred_nc_h.shape
    (3, 2)

    truncation_error with control:
    >>> err = model.truncation_error(X.values, Y.values, U.values)
    >>> bool(np.isfinite(err))
    True

    truncation_error without U falls back to parent:
    >>> err_nc = model.truncation_error(X.values, Y.values)
    >>> bool(np.isfinite(err_nc))
    True

    learn_many with control:
    >>> model_lm = decomposition.OnlineDMDwC(p=2, q=1, w=1.0, initialize=0)
    >>> model_lm.learn_many(X, Y, U)
    >>> bool(np.isfinite(model_lm.eig[0]).all())
    True

    Unsupervised with control (learn_one without y):
    >>> model_uc = decomposition.OnlineDMDwC(p=2, q=1, w=1.0, initialize=0)
    >>> for (_, x_r), (_, u_r) in zip(df.iterrows(), U.iterrows()):
    ...     model_uc.learn_one(x_r.to_dict(), u=u_r.to_dict())
    >>> bool(np.isfinite(model_uc.eig[0]).all())
    True

    Revert with control input (via Rolling):
    >>> model_rev = Rolling(decomposition.OnlineDMDwC, window_size=10, p=2, q=1, w=1.0)
    >>> for (_, x_r), (_, y_r), (_, u_r) in zip(
    ...     X.iterrows(), Y.iterrows(), U.iterrows()
    ... ):
    ...     model_rev.update(x_r.to_dict(), y_r.to_dict(), u_r.to_dict())
    >>> bool(np.isfinite(model_rev.eig[0]).all())
    True

    Known B variant:
    >>> B_known = np.array([[1.0], [0.0]])
    >>> model_kb = decomposition.OnlineDMDwC(B=B_known, p=2, q=1, w=1.0, initialize=4)
    >>> for (_, x_r), (_, y_r), (_, u_r) in zip(
    ...     X.iterrows(), Y.iterrows(), U.iterrows()
    ... ):
    ...     model_kb.learn_one(x_r.to_dict(), y_r.to_dict(), u_r.to_dict())
    >>> bool(np.isfinite(model_kb.eig[0]).all())
    True

    modes property:
    >>> model.modes.shape[0] == 2
    True

    xi property (requires _x_first set via unsupervised revert):
    >>> model_xi = Rolling(decomposition.OnlineDMDwC, window_size=10, p=2, q=1, w=1.0)
    >>> for (_, x_r), (_, u_r) in zip(df.iterrows(), U.iterrows()):
    ...     model_xi.update(x_r.to_dict(), u=u_r.to_dict())
    >>> model_xi.xi.shape
    (2,)

    References
    ----------
    [^1]: Zhang, H., Clarence Worth Rowley, Deem, E.A. and Cattafesta, L.N.
    (2019). Online Dynamic Mode Decomposition for Time-Varying Systems.
    Siam Journal on Applied Dynamical Systems, 18(3), pp.1586-1609.
    doi:[10.1137/18m1192329](https://doi.org/10.1137/18m1192329).

    """

    def __init__(
        self,
        B: np.ndarray | None = None,
        p: int = 0,
        q: int = 0,
        w: float = 1.0,
        initialize: int = 1,
        exponential_weighting: bool = False,
        eig_rtol: float | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            p + q,
            w,
            initialize,
            exponential_weighting,
            eig_rtol,
            seed,
        )
        self.p = p
        self.q = q
        self.B = B
        self._p = p
        self._q = q
        self._B = B
        self.known_B = B is not None
        self.l: int
        self._u_names: list[base.typing.FeatureName]
        self._u_last: np.ndarray | None
        self._u_first: np.ndarray | None

    def _u_to_array(self, u: dict[base.typing.FeatureName, Any] | np.ndarray) -> np.ndarray:
        if isinstance(u, np.ndarray):
            return np.ravel(u)
        if not hasattr(self, "_u_names"):
            self._u_names = sorted(u, key=str)
        return np.array([u.get(k, 0.0) for k in self._u_names], dtype=float)

    @property
    def xi(self) -> np.ndarray:
        """Amplitudes of the singular values of the input matrix."""
        result: np.ndarray = np.linalg.pinv(self.modes) @ self._x_first
        return result

    def _init_update(self) -> None:
        if not hasattr(self, "l"):
            super()._init_update()
            return
        if hasattr(self, "_U_init"):
            return
        self._p = min(self._p or self.m, self.m)
        self._q = min(self._q or self.l, self.l)
        if not self.known_B and (self._p < self.m or self._q < self.l):
            raise NotImplementedError(
                "Truncated OnlineDMDwC with an unknown B (p smaller than the number of "
                "states or q smaller than the number of controls) is not implemented. "
                "Keep p=0 and q=0, or pass a known B."
            )
        if self.known_B:
            self._r = self._p
        else:
            self._r = self._p + self._q
        # If p or q == 0 in __init__, we need to reinitialize SVD
        self._svd = OnlineSVD(
            n_components=self._r,
            seed=self.seed,
        )
        if 0 < self._initialize < self._r:
            self._initialize = self._r

        self.A = np.eye(self._p)
        self._A_last = self.A.copy()
        if not self.known_B:
            self._B = np.eye(self._p, self._q)
            self._A_last = np.column_stack((self.A, self._B))
        self._U_init = np.zeros((self._initialize, self.l))
        self._X_init = np.empty((self._initialize, self.m))
        self._Y_init = np.empty((self._initialize, self.m))
        self._Y = np.empty((0, self.m))

    def _reconstruct_ab(self) -> tuple[np.ndarray, np.ndarray]:
        assert self._B is not None
        return self._reconstruct_a(), self._B

    def _replay_with_control(self) -> None:
        X_init, Y_init, U_init = self._X_init, self._Y_init, self._U_init
        self._initialize = 0
        self.n_seen = 0
        for x, y, u in zip(X_init, Y_init, U_init):
            self.update(x, y, u)

    def update(
        self,
        x: dict[base.typing.FeatureName, Any] | np.ndarray,
        y: dict[base.typing.FeatureName, Any] | np.ndarray | None = None,
        u: dict[base.typing.FeatureName, Any] | np.ndarray | None = None,
    ) -> None:
        """Update the DMD computation with a new pair of snapshots (x, y).

        Here, if the (discrete-time) dynamics are given by z(t) = f(z(t-1)),
        then (x,y) should be measurements correponding to consecutive states
        z(t-1) and z(t).

        Parameters
        ----------
        x
            1D array, shape (n, ), x(t) as in y(t) = f(t, x(t))
        y
            1D array, shape (n, ), y(t) as in y(t) = f(t, x(t))
        u
            1D array, shape (m, ), u(t) as in y(t) = f(t, x(t), u(t))

        """
        if u is None and hasattr(self, "l"):
            raise ValueError("u is required once OnlineDMDwC has learned with control inputs.")
        x_arr = self._to_array(x)
        u_arr = None if u is None else self._u_to_array(u)
        if y is None:
            if not hasattr(self, "_x_last"):
                self._x_last = x_arr
                self._u_last = u_arr
                return
            y_arr = x_arr
            x_arr = self._x_last
            self._x_last = y_arr
            u_arr, self._u_last = self._u_last, u_arr
        else:
            y_arr = self._to_array(y)

        x_ = x_arr.reshape(1, -1)
        y_ = y_arr.reshape(1, -1)
        # Needed in case of recursive call from learn_many within parent class
        if u_arr is None:
            super().update(x_, y_)
            return
        u_ = u_arr.reshape(1, -1)
        if not hasattr(self, "l"):
            self.m = x_.shape[1]
            self.l = u_.shape[1]
            self._init_update()
            self.m += 0 if self.known_B else u_.shape[1]

        if self._initialize and self.n_seen <= self._initialize - 1:
            # Accumulate buffer of past snapshots for initialization
            self._X_init[self.n_seen, :] = x_
            self._Y_init[self.n_seen, :] = y_
            self._U_init[self.n_seen, :] = u_
            # Run the initialization after collecting enough snapshots
            if self.n_seen == self._initialize - 1:
                X_init = self._X_init
                if not self.known_B:
                    X_init = np.column_stack((X_init, self._U_init))
                if np.linalg.matrix_rank(X_init) < self._r:
                    self._replay_with_control()
                    return
                self.update_many(self._X_init, self._Y_init, self._U_init)
                # Subtract the number of seen samples to avoid doubling
                self.n_seen -= self._X_init.shape[0]
            self.n_seen += 1

        else:
            assert self._B is not None
            if self.known_B:
                y_ = y_ - u_ @ self._B.T
            else:
                x_ = np.column_stack((x_, u_))
                self.A = np.column_stack((self.A, self._B))
            super().update(x_, y_)

        # In case that learn_many was called, A is already square
        if self.A.shape[0] < self.A.shape[1]:
            self._B = self.A[: self._p, -self._q :]
            self.A = self.A[: self._p, : -self._q]

    def learn_one(
        self,
        x: dict[base.typing.FeatureName, Any],
        y: dict[base.typing.FeatureName, Any] | None = None,
        u: dict[base.typing.FeatureName, Any] | np.ndarray | None = None,
        **kwargs: Any,
    ) -> None:
        """Alias for OnlineDMDwC.update method."""
        if not x and not hasattr(self, "feature_names_in_"):
            return
        self.update(x, y, u)

    def revert(
        self,
        x: dict[base.typing.FeatureName, Any] | np.ndarray,
        y: dict[base.typing.FeatureName, Any] | np.ndarray | None = None,
        u: dict[base.typing.FeatureName, Any] | np.ndarray | None = None,
    ) -> None:
        """Gradually forget the older snapshots and revert the DMD computation.

        Compatible with Rolling and TimeRolling wrappers.

        Note:
            Inherits the numerical precision limitation from
            :meth:`OnlineDMD.revert`. See its docstring for details.

        Parameters
        ----------
        x
            1D array, shape (n, ), x(t)
        y
            1D array, shape (n, ), y(t)
        u
            1D array, shape (m, ), u(t)

        """
        if u is None and hasattr(self, "l"):
            raise ValueError("u is required once OnlineDMDwC has learned with control inputs.")
        self._check_revert(y)
        if u is None:
            super().revert(x, y)
            return

        x_arr = self._to_array(x)
        u_arr: np.ndarray | None = self._u_to_array(u)
        if y is None:
            if not hasattr(self, "_x_first"):
                self._x_first = x_arr
                self._u_first = u_arr
                return
            y_arr = x_arr
            x_arr = self._x_first
            self._x_first = y_arr
            u_arr, self._u_first = self._u_first, u_arr
        else:
            y_arr = self._to_array(y)
        assert u_arr is not None

        x_ = x_arr.reshape(1, -1)
        y_ = y_arr.reshape(1, -1)
        u_ = u_arr.reshape(1, -1)
        assert self._B is not None
        if self.known_B:
            y_ = y_ - u_ @ self._B.T
        else:
            x_ = np.column_stack((x_, u_))
            self.A = np.column_stack((self.A, self._B))

        super().revert(x_, y_)

        if not self.known_B:
            self._B = self.A[: self._p, -self._q :]
            self.A = self.A[: self._p, : -self._q]

    def _update_many(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        U: np.ndarray | None = None,
    ) -> None:
        """Update the DMD computation with a new batch of snapshots (X,Y).

        This method brings no change in theoretical time and space complexity.
        However, it allows parallel computing by vectorizing update in loop.

        Parameters
        ----------
        X
            The input snapshot matrix of shape (p, m), where p is the number of snapshots and m is the number of features.
        Y
            The output snapshot matrix of shape (p, m), where p is the number of snapshots and m is the number of features.
        U
            The control input snapshot matrix of shape (p, l), where p is the number of snapshots and p is the number of control inputs.

        """
        if U is None:
            super()._update_many(X, Y)
        else:
            if self.n_seen == 0:
                self.m = X.shape[1]
                self.l = U.shape[1]
                self._init_update()
                self.m += 0 if self.known_B else self.l
            if self.known_B:
                assert self._B is not None
                Y = Y - U @ self._B.T
            else:
                X = np.column_stack((X, U))
            if not self.known_B and self._B is not None:
                self.A = np.column_stack((self.A, self._B))
            self.l = U.shape[1]
            super()._update_many(X, Y)

            if not self.known_B:
                self._B = self.A[:, -self._q :]
                self.A = self.A[:, : -self._q]

    def update_many(
        self,
        X: np.ndarray,
        Y: np.ndarray | None = None,
        U: np.ndarray | None = None,
    ) -> None:
        """Learn the OnlineDMDwC model using multiple snapshot pairs.

        Useful for initializing the model with a batch of snapshot pairs.
        Otherwise, it is equivalent to calling update method in a loop.

        Parameters
        ----------
        X
            The input snapshot matrix of shape (p, m), where p is the number of snapshots and m is the number of features.
        Y
            The output snapshot matrix of shape (p, m), where p is the number of snapshots and m is the number of features.
        U
            The output snapshot matrix of shape (p, l), where p is the number of snapshots and l is the number of control inputs.

        """
        if U is None:
            if hasattr(self, "l"):
                raise ValueError("U is required once OnlineDMDwC has learned with control inputs.")
            super().update_many(X, Y)
            return

        if Y is None:
            if hasattr(self, "_x_last") and self._u_last is not None:
                X = np.vstack([self._x_last, X])
                U = np.vstack([self._u_last, U])
            self._x_last, self._u_last = X[-1], U[-1]
            Y = X[1:]
            X = X[:-1]
            U = U[:-1]

        self.m = X.shape[1]
        self.l = U.shape[1]
        self._init_update()
        self.m += 0 if self.known_B else U.shape[1]

        if self.known_B and self._B is not None:
            Y = Y - U @ self._B.T
        else:
            X = np.column_stack((X, U))
            if self._B is not None:  # If learn_many is not called first
                self.A = np.column_stack((self.A, self._B))

        self.l = U.shape[1]
        super().update_many(X, Y)

        if self._p == 0:
            self._p = self.m
        if self._q == 0:
            self._q = self.l
        if not self.known_B:
            self._B = self.A[: self._p, -self._q :]
            self.A = self.A[: self._p, : -self._q]

    def learn_many(
        self,
        X: IntoDataFrame,
        Y: IntoDataFrame | None = None,
        U: IntoDataFrame | None = None,
    ) -> None:
        """Learn the OnlineDMDwC model using multiple snapshot pairs.

        Useful for initializing the model with a batch of snapshot pairs.
        Otherwise, it is equivalent to calling update method in a loop.

        Parameters
        ----------
        X
            The input snapshot matrix of shape (p, m), where p is the number of snapshots and m is the number of features.
        Y
            The output snapshot matrix of shape (p, m), where p is the number of snapshots and m is the number of features.
        U
            The output snapshot matrix of shape (p, l), where p is the number of snapshots and l is the number of control inputs.

        """
        X_np = self._frame_to_array(utils.dataframe.into_frame(X))
        Y_np = None if Y is None else self._frame_to_array(utils.dataframe.into_frame(Y))
        U_np = None
        if U is not None:
            Unw = utils.dataframe.into_frame(U)
            if not hasattr(self, "_u_names"):
                self._u_names = sorted(Unw.columns, key=str)
            U_np = _frame_to_array(Unw, self._u_names)
        self.update_many(X_np, Y_np, U_np)

    def predict_one(
        self,
        x: dict[base.typing.FeatureName, Any],
        u: dict[base.typing.FeatureName, Any] | np.ndarray | None = None,
    ) -> dict[base.typing.FeatureName, Any]:
        """Predicts the next state given the current state.

        Parameters
        ----------
        x
            The current state as a dictionary.
        u
            The control input.

        Returns
        -------
        The predicted next state.

        """
        if not hasattr(self, "l") or not self._has_basis:
            return super().predict_one(x)
        A, B = self._reconstruct_ab()
        result = A @ self._to_array(x)
        if u is not None:
            result = result + B @ self._u_to_array(u)
        return dict(zip(self.feature_names_in_, result.real.tolist()))

    def predict_horizon(
        self,
        x: dict[base.typing.FeatureName, Any] | np.ndarray,
        horizon: int,
        U: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predicts multiple future values based on the given initial value.

        Parameters
        ----------
        x
            The initial value.
        horizon
            The number of future values to predict.
        U
            The control input matrix of shape (horizon, l), where l is the number of control inputs.

        Returns
        -------
        An array containing the predicted future values.

        """
        if not hasattr(self, "l") or not self._has_basis:
            return super().predict_horizon(x, horizon)
        x_arr = self._to_array(x)
        A, B = self._reconstruct_ab()
        mat = np.zeros((horizon + 1, x_arr.shape[0]))
        mat[0, :] = x_arr
        for s in range(1, horizon + 1):
            mat[s, :] = (A @ mat[s - 1, :]).real
            if U is not None:
                mat[s, :] += (B @ U[s - 1, :]).real
        return mat[1:, :]

    def truncation_error(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        U: np.ndarray | None = None,
    ) -> float:
        """Compute the truncation error of the DMD model on the given data.

        Parameters
        ----------
        X
            2D array, shape (n, m), matrix [x(1),x(2),...x(n)]
        Y
            2D array, shape (n, m), matrix [y(1),y(2),...y(n)]
        U
            2D array, shape (n, l), matrix [u(1),u(2),...u(n)]

        Returns
        -------
        Truncation error of the DMD model

        """
        if U is None:
            return super().truncation_error(X, Y)
        A, B = self._reconstruct_ab()
        Y_hat = A @ X.T + B @ U.T
        return float(np.linalg.norm(Y - Y_hat.T) / np.linalg.norm(Y))
