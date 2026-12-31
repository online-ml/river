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
_Factors = tuple[_FloatArray, _FloatArray, _FloatArray | None]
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


def _read_only_view(values: _FloatArray) -> _FloatArray:
    view = values.view()
    view.flags.writeable = False
    return view


def _fill_missing(values: _FloatArray, *, copy: bool) -> _FloatArray:
    if np.isfinite(values).all():
        return values
    if np.isinf(values).any():
        raise ValueError("SVD input contains an infinite value")
    return np.nan_to_num(values, copy=copy)


def _orthogonalize(
    left: _FloatArray,
    singular_values: _FloatArray,
    right_t: _FloatArray | None,
    tol: float = 1e-12,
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
    if right_t is not None:
        right_t = (right_rotation * signs[:, None]) @ right_t
    return feature_vectors, singular_values, right_t


def _dense_svd(matrix: _FloatArray, rank: int) -> tuple[_FloatArray, _FloatArray, _FloatArray]:
    left, singular_values, right_t = np.linalg.svd(matrix, full_matrices=False)
    return left[:, :rank], singular_values[:rank], right_t[:rank]


def _initialize_svd(
    matrix: _FloatArray, rank: int, solver_name: str, seed: int | None, keep_u: bool
) -> _Factors:
    observation_vectors_t: _FloatArray | None = None
    min_dimension = min(matrix.shape)
    use_sparse = rank < min_dimension and (solver_name != "lobpcg" or 5 * rank <= min_dimension)
    if use_sparse and (scale := np.abs(matrix).max()) > 0:
        left, singular_values, right_t = svds(
            matrix / scale,
            k=rank,
            solver=solver_name,  # type: ignore[arg-type]
            random_state=seed,
            return_singular_vectors=True if keep_u else "u",
        )
        order = singular_values.argsort()[::-1]
        left, singular_values = left[:, order], singular_values[order] * scale
        if keep_u:
            observation_vectors_t = right_t[order]
    else:
        if not keep_u and matrix.shape[1] > matrix.shape[0]:
            triangular = typing.cast("_FloatArray", np.linalg.qr(matrix.T, mode="r"))
            matrix = triangular.T
        left, singular_values, right_t = _dense_svd(matrix, rank)
        if keep_u:
            observation_vectors_t = right_t

    signs = _component_signs(left)
    left *= signs
    if observation_vectors_t is not None:
        observation_vectors_t *= signs[:, None]
    return left, singular_values, observation_vectors_t


class SVD(base.Transformer):
    """Online Singular Value Decomposition (SVD).

    Parameters
    ----------
    n_components
        Desired dimensionality of output data. The default value is useful for visualisation.
    warmup_size
        Number of initial samples to use for the initialization of the algorithm.
    force_orth
        If True, the algorithm will force the singular vectors to be orthogonal. *Note*: Significantly increases the computational cost.
    solver_name
        Solver passed to `scipy.sparse.linalg.svds` for the initial
        decomposition when `n_components` is smaller than the data. Later
        updates use a dense SVD.
    seed
        Random seed.
    track_u
        Whether to expose the left singular vectors in `U`.
    window_size
        Number of observations in the rolling window. If `None`, the window grows
        with the stream. Set `warmup_size` at or below `window_size` to fit within the window.

    Attributes
    ----------
    feature_names_in_
        List of input features.
    U
        Left singular vectors (n_seen, rank), or `None` if `track_u=False`.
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
    >>> svd = preprocessing.SVD(n_components=r, force_orth=False, track_u=True)
    >>> svd.learn_many(X.iloc[: r * 2])
    >>> svd.U.shape == (r * 2, r), svd.V.shape == (m, r)
    (True, True)

    >>> svd.transform_one(X.iloc[10].to_dict())
    {0: ...0.0494..., 1: ...0.0030..., 2: ...0.0111...}

    >>> for _, x in X.iloc[10:-1].iterrows():
    ...     svd.learn_one(x.to_dict())
    >>> svd.transform_one(X.iloc[0].to_dict())
    {0: ...0.0488..., 1: ...0.0613..., 2: ...0.1150...}

    >>> svd.learn_one(X.iloc[-1].to_dict())
    >>> svd.transform_one(X.iloc[0].to_dict())
    {0: ...0.0409..., 1: ...0.0336..., 2: ...0.1287...}

    >>> rolling = preprocessing.SVD(window_size=3)
    >>> rolling.learn_many(X.iloc[:6])
    >>> rolling.n_seen
    3

    >>> svd = preprocessing.SVD(n_components=0, warmup_size=3, force_orth=True)
    >>> svd.U is None
    True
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
        warmup_size: int = 0,
        force_orth: bool = True,
        solver_name: str = "arpack",
        seed: int | None = None,
        track_u: bool = False,
        window_size: int | None = None,
    ) -> None:
        self.n_components = n_components
        self.warmup_size = warmup_size
        self.force_orth = force_orth
        self.solver_name = solver_name
        self.seed = seed
        self.track_u = track_u
        self.window_size = window_size

        self._feature_index: dict[base.typing.FeatureName, int] = {}
        self._target_rank = 0
        self._buffer: list[_FloatArray] | None = []
        self._n_seen = 0
        self._observation_vectors: _FloatArray | None = (
            np.empty((0, 0)) if track_u or window_size else None
        )
        self._singular_values: _FloatArray = np.empty(0)
        self._feature_vectors: _FloatArray = np.empty((0, 0))

    @property
    def _left_singular_vectors(self) -> _FloatArray | None:
        if not self.track_u or self._observation_vectors is None:
            return None
        return _read_only_view(self._observation_vectors)

    U = _left_singular_vectors

    @property
    def s(self) -> _FloatArray:
        return _read_only_view(self._singular_values)

    @property
    def _right_singular_vectors(self) -> _FloatArray:
        return _read_only_view(self._feature_vectors)

    V = _right_singular_vectors

    def _set_factors(
        self,
        feature_vectors: _FloatArray,
        singular_values: _FloatArray,
        observation_vectors_t: _FloatArray | None,
        *,
        reorthogonalize: bool = False,
    ) -> None:
        if reorthogonalize and self.force_orth:
            feature_vectors, singular_values, observation_vectors_t = _orthogonalize(
                feature_vectors, singular_values, observation_vectors_t
            )

        self._observation_vectors = (
            None if observation_vectors_t is None else observation_vectors_t.T
        )
        self._singular_values = singular_values
        self._feature_vectors = feature_vectors

    @property
    def n_features_in_(self) -> int:
        return len(self._feature_index)

    @property
    def feature_names_in_(self) -> list[base.typing.FeatureName]:
        return list(self._feature_index)

    @property
    def n_seen(self) -> int:
        return self._n_seen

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
        self._feature_vectors = np.pad(self._feature_vectors, ((0, len(names)), (0, 0)))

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
        rank = len(self._singular_values)
        n_new = len(rows)
        basis = self._feature_vectors
        projection = basis.T @ observations
        residual_coordinates = np.empty((0, n_new))

        if rank < self.n_features_in_:
            residual = observations - basis @ projection
            residual_norm = 0.0
            if n_new == 1:
                correction = basis.T @ residual
                residual -= basis @ correction
                projection += correction
                norm = dnrm2(residual[:, 0])
                if norm > _EPSILON * dnrm2(rows[0]):
                    residual_norm = norm

            if residual_norm:
                basis = np.column_stack((basis, residual / residual_norm))
                residual_coordinates = np.array([[residual_norm]])
            elif n_new > 1 or rank < self._target_rank:
                extended_basis, _ = np.linalg.qr(np.column_stack((basis, residual)))
                residual_basis = extended_basis[:, rank:]
                basis = np.column_stack((basis, residual_basis))
                residual_coordinates = residual_basis.T @ residual

        core = np.zeros((basis.shape[1], rank + n_new))
        core[np.diag_indices(rank)] = self._singular_values
        core[:rank, rank:] = projection
        core[rank:, rank:] = residual_coordinates

        left_rotation, singular_values, right_rotation = _dense_svd(core, self._target_rank)
        left = basis @ left_rotation
        signs = np.copysign(1.0, left_rotation.diagonal())
        if len(singular_values) > rank:
            signs[rank:] = _component_signs(left[:, rank:])
        left *= signs
        right_t = None
        if self._observation_vectors is not None:
            right_rotation *= signs[:, None]
            n_seen = self._n_seen
            right_t = np.empty((len(singular_values), n_seen + n_new))
            np.matmul(
                right_rotation[:, :rank], self._observation_vectors.T, out=right_t[:, :n_seen]
            )
            right_t[:, n_seen:] = right_rotation[:, rank:]

        self._set_factors(left, singular_values, right_t, reorthogonalize=True)

    def _update_array(self, rows: _FloatArray) -> None:
        buffer = self._buffer
        n_total = self._n_seen + len(rows)
        if buffer is None:
            self._update_factors(rows)
        elif self._target_rank and n_total >= self.warmup_size:
            if buffer:
                matrix = np.zeros((n_total, rows.shape[1]))
                for i, row in enumerate(buffer):
                    matrix[i, : len(row)] = row
                matrix[self._n_seen :] = rows
            else:
                matrix = rows
            self._set_factors(
                *_initialize_svd(
                    matrix.T,
                    self._target_rank,
                    self.solver_name,
                    self.seed,
                    keep_u=self._observation_vectors is not None,
                )
            )
            self._buffer = None
        else:
            buffer.extend(row.copy() for row in rows)
            if self._observation_vectors is not None:
                self._observation_vectors = np.empty((n_total, 0))

        self._n_seen = n_total

    def _learn_rows(self, rows: _FloatArray) -> None:
        window_size = self.window_size
        if not window_size:
            self._update_array(rows)
            return

        for i in range(len(rows)):
            if self._n_seen == window_size:
                self._evict_oldest()
            self._update_array(rows[i : i + 1])

    def _evict_oldest(self) -> None:
        remaining = self._n_seen - 1
        if self._buffer is not None:
            del self._buffer[0]
            self._observation_vectors = np.empty((remaining, 0))
        elif remaining:
            observation_vectors = self._observation_vectors
            assert observation_vectors is not None
            self._downdate_factors(observation_vectors.T)
        else:
            self._buffer = []
            self._set_factors(np.empty((self.n_features_in_, 0)), np.empty(0), np.empty((0, 0)))

        self._n_seen = remaining

    def _downdate_factors(self, right_t: _FloatArray) -> None:
        removed = right_t[:, 0]
        retained_right_t = right_t[:, 1:]
        leverage = float(removed @ removed)
        if leverage <= 0.5:
            scale = np.sqrt(1.0 - leverage)
            normalization = 1.0 + scale
            sqrt_gram = (
                np.eye(len(self._singular_values)) - np.outer(removed, removed) / normalization
            )
            core = self._singular_values[:, None] * sqrt_gram
            left_rotation, singular_values, right_rotation = np.linalg.svd(
                core, full_matrices=False
            )
            correction = (right_rotation @ removed[:, None]) * removed / (scale * normalization)
            right_rotation += correction
        else:
            right_basis, right_triangular = np.linalg.qr(retained_right_t.T)
            core = self._singular_values[:, None] * right_triangular.T
            left_rotation, singular_values, right_rotation = np.linalg.svd(
                core, full_matrices=False
            )
            retained_right_t = right_basis.T

        left = self._feature_vectors @ left_rotation
        signs = np.copysign(1.0, left_rotation.diagonal())
        left *= signs
        right_t = (right_rotation * signs[:, None]) @ retained_right_t

        self._set_factors(left, singular_values, right_t, reorthogonalize=True)

    def learn_one(self, x: dict[base.typing.FeatureName, Any]) -> None:
        """Learn from one observation.

        Parameters
        ----------
        x
            The observation to learn from.

        """
        if x.keys() <= self._feature_index.keys():
            values = self._dict_to_array(x)
        else:
            new_features = self._new_features(x)
            names = [*self._feature_index, *new_features]
            values = np.array([x.get(name, 0.0) for name in names], dtype=np.float64)
            values = _fill_missing(values, copy=False)
            self._append_features(new_features)
        self._learn_rows(values[None, :])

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
            index = self._feature_index
            if columns != list(index):
                aligned = np.zeros((len(values), len(index)))
                aligned[:, [index[name] for name in columns]] = values
                values = aligned
            self._learn_rows(values)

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

        scores: list[float] = (self._dict_to_array(x) @ self._feature_vectors).tolist()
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
            index = self._feature_index
            aligned = columns == list(index)
            known = columns if aligned else [name for name in columns if name in index]
            if known:
                selected = frame if columns == known else frame.select(nw.col(known))
                values = _fill_missing(utils.dataframe.to_numpy(selected), copy=True)
                vectors = self._feature_vectors
                if not aligned:
                    vectors = vectors[[index[name] for name in known]]
                scores = values @ vectors
            else:
                scores = np.zeros((len(frame), self._target_rank))
            if scores.shape[1] < self._target_rank:
                scores = np.pad(scores, ((0, 0), (0, self._target_rank - scores.shape[1])))
        return typing.cast(
            "IntoDataFrameT",
            utils.dataframe.to_native_frame(scores, like=frame, columns=range(scores.shape[1])),
        )

    @classmethod
    def _unit_test_params(cls) -> typing.Iterator[dict[str, typing.Any]]:
        yield {"seed": 42}
        yield {"seed": 42, "force_orth": False}
        yield {"seed": 42, "track_u": True}
        yield {"seed": 42, "window_size": 5}
        for solver in ("arpack", "lobpcg", "propack"):
            yield {"seed": 42, "n_components": 1, "warmup_size": 30, "solver_name": solver}
