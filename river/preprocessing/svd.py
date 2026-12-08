"""Online Singular Value Decomposition (SVD) in [River API](riverml.xyz).

This module contains the implementation of the Online SVD algorithm.
It is based on the paper by Brand et al. [^1]

References
----------
[^1]: Brand, M. (2006). Fast low-rank modifications of the thin singular value decomposition. Linear Algebra and its Applications, 415(1), pp.20-30. doi:[10.1016/j.laa.2005.07.021](https://doi.org/10.1016/j.laa.2005.07.021).
[^2]: Zhang, Y. (2022). A note on incremental SVD: reorthogonalization. doi:[10.48550/arXiv.2204.05398](https://doi.org/10.48550/arXiv.2204.05398).

"""

from __future__ import annotations

import collections.abc
import typing
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg.blas import dnrm2
from scipy.sparse.linalg import svds

from river import base, utils

if typing.TYPE_CHECKING:
    import narwhals.stable.v2 as nw
    from narwhals.stable.v2.typing import IntoDataFrame, IntoDataFrameT

__all__ = [
    "SVD",
]

_FloatArray = NDArray[np.float64]
_Factors = tuple[_FloatArray, _FloatArray, _FloatArray]
_EPSILON = np.finfo(np.float64).eps


def _frame_to_array(
    frame: nw.DataFrame[Any], feature_names: list[base.typing.FeatureName]
) -> _FloatArray:
    values: _FloatArray = np.nan_to_num(utils.dataframe.to_numpy(frame))
    columns = frame.columns
    if columns == feature_names:
        return values

    feature_index: dict[base.typing.FeatureName, int] = {name: i for i, name in enumerate(columns)}
    if all(name in feature_index for name in feature_names):
        return values[:, [feature_index[name] for name in feature_names]]

    aligned = np.zeros((len(values), len(feature_names)))
    for i, name in enumerate(feature_names):
        column = feature_index.get(name)
        if column is not None:
            aligned[:, i] = values[:, column]
    return aligned


def _orthogonalize(
    left: _FloatArray, singular_values: _FloatArray, right_t: _FloatArray, tol: float = 1e-12
) -> _Factors:
    """Orthogonalize the singular value decomposition.

    If the left singular vectors are no longer orthonormal, they are replaced
    by a QR basis and the small factor is decomposed again, so that the
    product U S Vt stays the same.

    Orthogonalization approach based on Zhang, Y. (2022).
    [^2]: Zhang, Y. (2022). A note on incremental SVD: reorthogonalization. doi:[10.48550/arXiv.2204.05398](https://doi.org/10.48550/arXiv.2204.05398).
    """
    if np.abs(left.T @ left - np.eye(left.shape[1])).max() <= tol:
        return left, singular_values, right_t

    basis, triangular = np.linalg.qr(left)
    left_rotation, singular_values, right_rotation = np.linalg.svd(
        triangular * singular_values, full_matrices=False
    )
    return basis @ left_rotation, singular_values, right_rotation @ right_t


def _dense_svd(matrix: _FloatArray, rank: int) -> _Factors:
    left, singular_values, right_t = np.linalg.svd(matrix, full_matrices=False)
    return left[:, :rank], singular_values[:rank], right_t[:rank]


def _initialize_svd(matrix: _FloatArray, rank: int, solver: str, seed: int | None) -> _Factors:
    if rank < min(matrix.shape) and matrix.any():
        left, singular_values, right_t = svds(matrix, k=rank, solver=solver, random_state=seed)
        order = singular_values.argsort()[::-1]
        return left[:, order], singular_values[order], right_t[order]

    return _dense_svd(matrix, rank)


class SVD(base.Transformer):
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
        Solver passed to `scipy.sparse.linalg.svds` for the initial
        decomposition when `n_components` is smaller than the data. Later
        updates use a dense SVD.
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
    >>> from river import preprocessing

    >>> np.random.seed(0)
    >>> r = 3
    >>> m = 4
    >>> n = 80
    >>> X = pd.DataFrame(np.linalg.qr(np.random.rand(n, m))[0])
    >>> svd = preprocessing.SVD(n_components=r, force_orth=False)
    >>> svd.learn_many(X.iloc[: r * 2])
    >>> svd._U.shape == (m, r), svd._Vt.shape == (r, r * 2)
    (True, True)

    >>> svd.transform_one(X.iloc[10].to_dict())
    {0: ...0.0494..., 1: ...0.0030..., 2: ...0.0111...}

    >>> for _, x in X.iloc[10:-1].iterrows():
    ...     svd.learn_one(x.to_dict())
    >>> svd.transform_one(X.iloc[0].to_dict())
    {0: ...0.0488..., 1: ...0.0613..., 2: ...0.1150...}

    >>> svd.update(X.iloc[-1].to_dict())
    >>> svd.transform_one(X.iloc[0].to_dict())
    {0: ...0.0409..., 1: ...0.0336..., 2: ...0.1287...}

    For higher dimensional data and forced orthogonality, revert may not return us to the original state.

    >>> svd.revert(X.iloc[-1].to_dict(), idx=-1)
    >>> svd.transform_one(X.iloc[0].to_dict())
    {0: ...0.0488..., 1: ...0.0613..., 2: ...0.1150...}

    >>> svd = preprocessing.SVD(n_components=0, initialize=3, force_orth=True)
    >>> svd.learn_many(X.iloc[:30])

    >>> svd.learn_many(X.iloc[30:60])
    >>> svd.transform_many(X.iloc[60:62]).abs()
               0         1         2         3
    60  0.103403   0.134656  0.108399  0.125872
    61  0.063485   0.023943  0.120235  0.088502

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
    ) -> None:
        if n_components < 0:
            raise ValueError("n_components must be non-negative")
        if initialize < 0:
            raise ValueError("initialize must be non-negative")
        if initialize and n_components and initialize <= n_components:
            raise ValueError(
                f"initialize must be greater than n_components, got initialize={initialize} "
                f"and n_components={n_components}"
            )
        self.n_components = n_components
        self.initialize = initialize
        self.force_orth = force_orth
        self.solver = solver
        self.seed = seed

        self.n_features_in_ = 0
        self.feature_names_in_: list[base.typing.FeatureName] = []
        self.n_seen = 0

        self._feature_index: dict[base.typing.FeatureName, int] = {}
        self._target_rank = 0
        self._buffer: _FloatArray = np.empty((0, 0))
        self._U: _FloatArray
        self._S: _FloatArray
        self._Vt: _FloatArray

    def _unit_test_skips(self) -> set[str]:
        return {"check_learn_many_matches_learn_one"}

    def _register_features(
        self, names: collections.abc.Collection[base.typing.FeatureName]
    ) -> None:
        new_names = set(names).difference(self._feature_index)
        if not new_names:
            return

        self._append_features(
            sorted(
                new_names,
                key=lambda name: (
                    str(name),
                    type(name).__module__,
                    type(name).__qualname__,
                    repr(name),
                ),
            )
        )

    def _append_features(self, names: collections.abc.Collection[base.typing.FeatureName]) -> None:
        self._feature_index.update((name, self.n_features_in_ + i) for i, name in enumerate(names))
        self.feature_names_in_.extend(names)
        self.n_features_in_ += len(names)
        self._target_rank = min(self.n_components or self.n_features_in_, self.n_features_in_)

        if hasattr(self, "_U"):
            self._U = np.pad(self._U, ((0, len(names)), (0, 0)))
        else:
            self._buffer = np.pad(self._buffer, ((0, 0), (0, len(names))))

    def _dict_to_array(self, x: dict[base.typing.FeatureName, Any]) -> _FloatArray:
        if len(x) < self.n_features_in_:
            values = np.zeros(self.n_features_in_)
            get_index = self._feature_index.get
            for name, value in x.items():
                index = get_index(name)
                if index is not None:
                    values[index] = value
        else:
            values = np.array(
                [x.get(name, 0.0) for name in self.feature_names_in_], dtype=np.float64
            )

        if not np.isfinite(values).all():
            np.nan_to_num(values, copy=False)
        return values

    def _output_width(self, n_features: int) -> int:
        if self.n_features_in_:
            return self._target_rank
        return min(self.n_components or n_features, n_features)

    def _update_factors(self, rows: _FloatArray) -> None:
        observations = rows.T
        rank = len(self._S)
        n_new = len(rows)
        projection = self._U.T @ observations
        basis = self._U
        residual_coordinates = np.empty((0, n_new))

        if rank < self.n_features_in_:
            residual = observations - self._U @ projection
            if n_new == 1:
                correction = self._U.T @ residual
                residual -= self._U @ correction
                projection += correction
                norm = dnrm2(residual[:, 0])
                if norm > _EPSILON * dnrm2(rows[0]):
                    basis = np.column_stack((self._U, residual / norm))
                    residual_coordinates = np.array([[norm]])
            else:
                extended_basis, _ = np.linalg.qr(np.column_stack((self._U, residual)))
                residual_basis = extended_basis[:, rank:]
                basis = np.column_stack((self._U, residual_basis))
                residual_coordinates = residual_basis.T @ residual

        core = np.zeros((basis.shape[1], rank + n_new))
        core[np.diag_indices(rank)] = self._S
        core[:rank, rank:] = projection
        core[rank:, rank:] = residual_coordinates

        left_rotation, singular_values, right_rotation = _dense_svd(core, self._target_rank)
        left = basis @ left_rotation
        right_t = np.empty((len(singular_values), self.n_seen + n_new))
        np.matmul(right_rotation[:, :rank], self._Vt, out=right_t[:, : self.n_seen])
        right_t[:, self.n_seen :] = right_rotation[:, rank:]

        if self.force_orth:
            left, singular_values, right_t = _orthogonalize(left, singular_values, right_t)
        self._U, self._S, self._Vt = left, singular_values, right_t

    def _update_array(self, rows: _FloatArray) -> None:
        if hasattr(self, "_S"):
            self._update_factors(rows)
        else:
            buffer = np.vstack((self._buffer, rows))
            if self._target_rank and len(buffer) >= max(self.initialize, self._target_rank):
                self._U, self._S, self._Vt = _initialize_svd(
                    buffer.T, self._target_rank, self.solver, self.seed
                )
                del self._buffer
            else:
                self._buffer = buffer

        self.n_seen += len(rows)

    def update(self, x: dict[base.typing.FeatureName, Any] | NDArray[Any]) -> None:
        """Update the SVD model.

        Parameters
        ----------
        x
            The input to update the model.

        """
        if isinstance(x, dict):
            if not x.keys() <= self._feature_index.keys():
                self._register_features(x.keys())
            self._update_array(self._dict_to_array(x)[None, :])
            return

        rows = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if not len(rows):
            return
        if not self.n_features_in_:
            self._append_features(range(rows.shape[1]))
        elif rows.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {rows.shape[1]}")

        self._update_array(rows)

    def revert(self, x: dict[base.typing.FeatureName, Any] | NDArray[Any], idx: int = 0) -> None:
        """Revert the SVD model.

        Parameters
        ----------
        x
            The input to revert the model.
        idx
            The index to revert the model.

        """
        n_removed = 1 if isinstance(x, dict) or x.ndim == 1 else x.shape[0]
        if not n_removed:
            return

        stop = self.n_seen + idx + 1 if idx < 0 else idx + n_removed
        start = stop - n_removed
        if not 0 <= start < stop <= self.n_seen:
            raise IndexError("Revert indices are outside the learned observations")

        remaining = self.n_seen - n_removed
        if not hasattr(self, "_S"):
            self._buffer = np.delete(self._buffer, slice(start, stop), axis=0)
        elif remaining:
            self._revert_factors(start, stop)
        else:
            self._buffer = np.empty((0, self.n_features_in_))
            del self._U, self._S, self._Vt

        self.n_seen = remaining

    def _revert_factors(self, start: int, stop: int) -> None:
        if start == 0:
            retained_right_t = self._Vt[:, stop:]
        elif stop == self.n_seen:
            retained_right_t = self._Vt[:, :start]
        else:
            retained_right_t = np.delete(self._Vt, slice(start, stop), axis=1)

        removed = self._Vt[:, start] if stop == start + 1 else None
        leverage = float(removed @ removed) if removed is not None else 1.0
        if removed is not None and leverage <= 0.5:
            scale = np.sqrt(1.0 - leverage)
            normalization = 1.0 + scale
            sqrt_gram = np.eye(len(self._S)) - np.outer(removed, removed) / normalization
            core = self._S[:, None] * sqrt_gram
            left_rotation, singular_values, right_rotation = np.linalg.svd(
                core, full_matrices=False
            )
            correction = (right_rotation @ removed[:, None]) * removed / (scale * normalization)
            right_t = (right_rotation + correction) @ retained_right_t
        else:
            right_basis, right_triangular = np.linalg.qr(retained_right_t.T)
            core = self._S[:, None] * right_triangular.T
            left_rotation, singular_values, right_rotation = np.linalg.svd(
                core, full_matrices=False
            )
            right_t = right_rotation @ right_basis.T

        left = self._U @ left_rotation

        if self.force_orth:
            left, singular_values, right_t = _orthogonalize(left, singular_values, right_t)
        self._U, self._S, self._Vt = left, singular_values, right_t

    def learn_one(self, x: dict[base.typing.FeatureName, Any]) -> None:
        """Alias for update method."""
        self.update(x)

    def learn_many(self, X: IntoDataFrame) -> None:
        """Learn many samples from the data.

        Parameters
        ----------
        X
            The input to learn many samples from.

        """
        frame = utils.dataframe.into_frame(X)
        if len(frame):
            self._register_features(frame.columns)
            self._update_array(_frame_to_array(frame, self.feature_names_in_))

    def transform_one(
        self, x: dict[base.typing.FeatureName, Any]
    ) -> dict[base.typing.FeatureName, Any]:
        """Transform one sample from the data.

        Parameters
        ----------
        x
            The input to transform.

        Returns
        -------
        The transformed sample.

        """
        if not hasattr(self, "_U"):
            return dict.fromkeys(range(self._output_width(len(x))), 0.0)

        scores: list[float] = (self._dict_to_array(x) @ self._U).tolist()
        if len(scores) < self._target_rank:
            scores.extend([0.0] * (self._target_rank - len(scores)))
        return dict(enumerate(scores))

    def transform_many(self, X: IntoDataFrameT) -> IntoDataFrameT:
        """Transform many samples from the data.

        Parameters
        ----------
        X
            The input to transform.

        Returns
        -------
        The transformed samples.

        """
        frame = utils.dataframe.into_frame(X)
        if not hasattr(self, "_U"):
            scores = np.zeros((len(frame), self._output_width(len(frame.columns))))
        else:
            scores = _frame_to_array(frame, self.feature_names_in_) @ self._U
            if scores.shape[1] < self._target_rank:
                scores = np.pad(scores, ((0, 0), (0, self._target_rank - scores.shape[1])))
        return typing.cast(
            "IntoDataFrameT",
            utils.dataframe.to_native_frame(scores, like=frame, columns=range(scores.shape[1])),
        )
