from __future__ import annotations

import collections.abc
import typing
from typing import Any

import narwhals.stable.v2 as nw
import numpy as np
from numpy.typing import NDArray
from scipy.linalg.blas import dnrm2
from scipy.sparse.linalg import svds

from river import base, utils

if typing.TYPE_CHECKING:
    from narwhals.stable.v2.typing import IntoDataFrame, IntoDataFrameT

__all__ = [
    "SVD",
]

_FloatArray = NDArray[np.float64]
_Factors = tuple[_FloatArray, _FloatArray, _FloatArray]
_EPSILON = np.finfo(np.float64).eps


def _component_signs(
    feature_vectors: _FloatArray, previous: _FloatArray | None = None
) -> _FloatArray:
    if previous is not None and previous.shape[1] == feature_vectors.shape[1]:
        loadings = np.einsum("ij,ij->j", previous, feature_vectors)
    else:
        pivots = np.abs(feature_vectors).argmax(axis=0)
        loadings = feature_vectors[pivots, np.arange(feature_vectors.shape[1])]

    signs: _FloatArray = np.copysign(1.0, loadings)
    return signs


def _fill_missing(values: _FloatArray, *, copy: bool) -> _FloatArray:
    if np.isfinite(values).all():
        return values
    if np.isinf(values).any():
        raise ValueError("SVD input contains an infinite value")
    return np.nan_to_num(values, copy=copy)


def _align_columns(
    values: _FloatArray,
    columns: list[str],
    feature_index: dict[base.typing.FeatureName, int],
) -> _FloatArray:
    if columns == list(feature_index):
        return values

    aligned = np.zeros((len(values), len(feature_index)))
    for column, name in enumerate(columns):
        index = feature_index.get(name)
        if index is not None:
            aligned[:, index] = values[:, column]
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
    feature_vectors = basis @ left_rotation
    signs = _component_signs(feature_vectors, left)
    feature_vectors *= signs
    return feature_vectors, singular_values, (right_rotation * signs[:, None]) @ right_t


def _dense_svd(matrix: _FloatArray, rank: int) -> _Factors:
    left, singular_values, right_t = np.linalg.svd(matrix, full_matrices=False)
    return left[:, :rank], singular_values[:rank], right_t[:rank]


def _initialize_svd(matrix: _FloatArray, rank: int, solver: str, seed: int | None) -> _Factors:
    if rank < min(matrix.shape) and (scale := np.abs(matrix).max()) > 0:
        left, singular_values, right_t = svds(
            matrix / scale, k=rank, solver=solver, random_state=seed
        )
        order = singular_values.argsort()[::-1]
        left, singular_values, right_t = (
            left[:, order],
            singular_values[order] * scale,
            right_t[order],
        )
    else:
        left, singular_values, right_t = _dense_svd(matrix, rank)

    signs = _component_signs(left)
    left *= signs
    right_t *= signs[:, None]
    return left, singular_values, right_t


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
    U
        Left singular vectors (n_seen, rank).
    s
        Singular values (rank,).
    V
        Right singular vectors (n_features_in_, rank).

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
    >>> svd.U.shape == (r * 2, r), svd.V.shape == (m, r)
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

        self._feature_index: dict[base.typing.FeatureName, int] = {}
        self._target_rank = 0
        self._buffer: _FloatArray | None = np.empty((0, 0))
        self.U: _FloatArray
        self.s: _FloatArray
        self.V: _FloatArray
        self._set_factors(np.empty((0, 0)), np.empty(0), np.empty((0, 0)))

    def _set_factors(
        self,
        feature_vectors: _FloatArray,
        singular_values: _FloatArray,
        observation_vectors_t: _FloatArray,
    ) -> None:
        self.U = observation_vectors_t.T
        self.s = singular_values
        self.V = feature_vectors
        self.U.flags.writeable = False
        self.s.flags.writeable = False
        self.V.flags.writeable = False

    @property
    def n_features_in_(self) -> int:
        return len(self._feature_index)

    @property
    def feature_names_in_(self) -> list[base.typing.FeatureName]:
        return list(self._feature_index)

    @property
    def n_seen(self) -> int:
        return len(self.U)

    def _unit_test_skips(self) -> set[str]:
        return {"check_learn_many_matches_learn_one"}

    def _new_features(
        self, names: collections.abc.Iterable[base.typing.FeatureName]
    ) -> list[base.typing.FeatureName]:
        return sorted(
            set(names).difference(self._feature_index),
            key=lambda name: (
                str(name),
                type(name).__module__,
                type(name).__qualname__,
                repr(name),
            ),
        )

    def _append_features(self, names: collections.abc.Collection[base.typing.FeatureName]) -> None:
        if not names:
            return

        index = self._feature_index
        offset = len(index)
        index.update((name, offset + i) for i, name in enumerate(names))
        self._target_rank = min(self.n_components or len(index), len(index))
        self.V = np.pad(self.V, ((0, len(names)), (0, 0)))
        self.V.flags.writeable = False
        if self._buffer is not None:
            self._buffer = np.pad(self._buffer, ((0, 0), (0, len(names))))

    def _dict_to_array(self, x: dict[base.typing.FeatureName, Any]) -> _FloatArray:
        n_features = len(self._feature_index)
        if len(x) < n_features:
            values = np.zeros(n_features)
            get_index = self._feature_index.get
            for name, value in x.items():
                index = get_index(name)
                if index is not None:
                    values[index] = value
        else:
            values = np.array([x.get(name, 0.0) for name in self._feature_index], dtype=np.float64)

        return _fill_missing(values, copy=False)

    def _output_width(self, n_features: int) -> int:
        if self.n_features_in_:
            return self._target_rank
        return min(self.n_components or n_features, n_features)

    def _update_factors(self, rows: _FloatArray) -> None:
        observations = rows.T
        rank = len(self.s)
        n_new = len(rows)
        projection = self.V.T @ observations
        basis = self.V
        residual_coordinates = np.empty((0, n_new))

        if rank < self.n_features_in_:
            residual = observations - self.V @ projection
            residual_norm = 0.0
            if n_new == 1:
                correction = self.V.T @ residual
                residual -= self.V @ correction
                projection += correction
                norm = dnrm2(residual[:, 0])
                if norm > _EPSILON * dnrm2(rows[0]):
                    residual_norm = norm

            if residual_norm:
                basis = np.column_stack((self.V, residual / residual_norm))
                residual_coordinates = np.array([[residual_norm]])
            elif n_new > 1 or rank < self._target_rank:
                extended_basis, _ = np.linalg.qr(np.column_stack((self.V, residual)))
                residual_basis = extended_basis[:, rank:]
                basis = np.column_stack((self.V, residual_basis))
                residual_coordinates = residual_basis.T @ residual

        core = np.zeros((basis.shape[1], rank + n_new))
        core[np.diag_indices(rank)] = self.s
        core[:rank, rank:] = projection
        core[rank:, rank:] = residual_coordinates

        left_rotation, singular_values, right_rotation = _dense_svd(core, self._target_rank)
        left = basis @ left_rotation
        signs = (
            np.copysign(1.0, left_rotation.diagonal())
            if len(singular_values) <= rank
            else _component_signs(left)
        )
        left *= signs
        right_rotation *= signs[:, None]
        n_seen = len(self.U)
        right_t = np.empty((len(singular_values), n_seen + n_new))
        np.matmul(right_rotation[:, :rank], self.U.T, out=right_t[:, :n_seen])
        right_t[:, n_seen:] = right_rotation[:, rank:]

        if self.force_orth:
            left, singular_values, right_t = _orthogonalize(left, singular_values, right_t)
        self._set_factors(left, singular_values, right_t)

    def _update_array(self, rows: _FloatArray) -> None:
        buffer = self._buffer
        if buffer is None:
            self._update_factors(rows)
            return

        buffer = np.vstack((buffer, rows))
        if self._target_rank and len(buffer) >= self.initialize:
            self._set_factors(*_initialize_svd(buffer.T, self._target_rank, self.solver, self.seed))
            self._buffer = None
        else:
            self._buffer = buffer
            self.U = np.empty((len(buffer), 0))
            self.U.flags.writeable = False

    def update(self, x: dict[base.typing.FeatureName, Any] | NDArray[Any]) -> None:
        """Update the SVD model.

        Parameters
        ----------
        x
            The input to update the model.

        """
        if isinstance(x, dict):
            if x.keys() <= self._feature_index.keys():
                values = self._dict_to_array(x)
            else:
                new_features = self._new_features(x)
                names = [*self._feature_index, *new_features]
                values = np.array([x.get(name, 0.0) for name in names], dtype=np.float64)
                values = _fill_missing(values, copy=False)
                self._append_features(new_features)
            self._update_array(values[None, :])
            return

        rows = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if rows.ndim != 2:
            raise ValueError("SVD expects a one- or two-dimensional array")
        if not len(rows):
            return
        rows = _fill_missing(rows, copy=True)
        if not self._feature_index:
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
        n_removed = 1 if isinstance(x, dict) or x.ndim <= 1 else x.shape[0]
        if not n_removed:
            return

        n_seen = self.n_seen
        stop = n_seen + idx + 1 if idx < 0 else idx + n_removed
        start = stop - n_removed
        if not 0 <= start < stop <= n_seen:
            raise IndexError("Revert indices are outside the learned observations")

        remaining = n_seen - n_removed
        if self._buffer is not None:
            self._buffer = np.delete(self._buffer, slice(start, stop), axis=0)
            self.U = np.empty((remaining, 0))
            self.U.flags.writeable = False
        elif remaining:
            self._revert_factors(start, stop)
        else:
            self._buffer = np.empty((0, self.n_features_in_))
            self._set_factors(np.empty((self.n_features_in_, 0)), np.empty(0), np.empty((0, 0)))

    def _revert_factors(self, start: int, stop: int) -> None:
        right_t = self.U.T
        if start == 0:
            retained_right_t = right_t[:, stop:]
        elif stop == self.n_seen:
            retained_right_t = right_t[:, :start]
        else:
            retained_right_t = np.delete(right_t, slice(start, stop), axis=1)

        removed = right_t[:, start] if stop == start + 1 else None
        leverage = float(removed @ removed) if removed is not None else 1.0
        if removed is not None and leverage <= 0.5:
            scale = np.sqrt(1.0 - leverage)
            normalization = 1.0 + scale
            sqrt_gram = np.eye(len(self.s)) - np.outer(removed, removed) / normalization
            core = self.s[:, None] * sqrt_gram
            left_rotation, singular_values, right_rotation = np.linalg.svd(
                core, full_matrices=False
            )
            correction = (right_rotation @ removed[:, None]) * removed / (scale * normalization)
            right_rotation += correction
        else:
            right_basis, right_triangular = np.linalg.qr(retained_right_t.T)
            core = self.s[:, None] * right_triangular.T
            left_rotation, singular_values, right_rotation = np.linalg.svd(
                core, full_matrices=False
            )
            retained_right_t = right_basis.T

        left = self.V @ left_rotation
        signs = np.copysign(1.0, left_rotation.diagonal())
        left *= signs
        right_t = (right_rotation * signs[:, None]) @ retained_right_t

        if self.force_orth:
            left, singular_values, right_t = _orthogonalize(left, singular_values, right_t)
        self._set_factors(left, singular_values, right_t)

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
            columns = frame.columns
            values = _fill_missing(utils.dataframe.to_numpy(frame), copy=True)
            self._append_features(self._new_features(columns))
            self._update_array(_align_columns(values, columns, self._feature_index))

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
        if self._buffer is not None:
            return dict.fromkeys(range(self._output_width(len(x))), 0.0)

        scores: list[float] = (self._dict_to_array(x) @ self.V).tolist()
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
        columns = frame.columns
        if self._buffer is not None:
            scores = np.zeros((len(frame), self._output_width(len(columns))))
        else:
            known = [name for name in columns if name in self._feature_index]
            if not known:
                scores = np.zeros((len(frame), self._target_rank))
            else:
                selected = (
                    frame if columns == known else frame.select(*(nw.col(name) for name in known))
                )
                values = _fill_missing(utils.dataframe.to_numpy(selected), copy=True)
                scores = _align_columns(values, known, self._feature_index) @ self.V
                if scores.shape[1] < self._target_rank:
                    scores = np.pad(scores, ((0, 0), (0, self._target_rank - scores.shape[1])))
        return typing.cast(
            "IntoDataFrameT",
            utils.dataframe.to_native_frame(scores, like=frame, columns=range(scores.shape[1])),
        )
