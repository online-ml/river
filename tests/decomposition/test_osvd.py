from __future__ import annotations

import typing

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import subspace_angles

from river import base, datasets, decomposition, preprocessing, utils

ESTIMATORS = [decomposition.OnlineSVD]
N_FEATURES = 6
N_COMPONENTS = 2


def _low_rank(n: int, rank: int, noise: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    basis = np.linalg.qr(rng.normal(size=(N_FEATURES, rank)))[0]
    return rng.normal(size=(n, rank)) @ basis.T + noise * rng.normal(size=(n, N_FEATURES))


def _frame(X: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])


def _dicts(X: np.ndarray) -> list[dict[base.typing.FeatureName, typing.Any]]:
    return [dict(row) for row in _frame(X).to_dict(orient="records")]


def _max_angle(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.rad2deg(subspace_angles(A, B).max()))


def _top_left_singular_vectors(X: np.ndarray, k: int) -> np.ndarray:
    return np.linalg.svd(X.T, full_matrices=False)[0][:, :k]


def _relative_reconstruction_error(U: np.ndarray, X: np.ndarray) -> float:
    return float(np.linalg.norm(X.T - U @ (U.T @ X.T)) / np.linalg.norm(X))


def _assert_orthonormal(U: np.ndarray) -> None:
    np.testing.assert_allclose(U.T @ U, np.eye(U.shape[1]), atol=1e-8)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_transform_many_matches_transform_one(estimator) -> None:
    X = _low_rank(100, N_COMPONENTS, 0.1, seed=6)
    df = _frame(X)
    svd = estimator(n_components=N_COMPONENTS, seed=0)
    svd.learn_many(df.iloc[:80])

    many = svd.transform_many(df.iloc[80:])

    assert list(many.index) == list(df.index[80:])
    for (_, row), x in zip(many.iterrows(), _dicts(X[80:])):
        one = svd.transform_one(x)
        np.testing.assert_allclose(row.to_numpy(), [one[k] for k in range(N_COMPONENTS)])


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_transform_before_learning_returns_zeros(estimator) -> None:
    svd = estimator(n_components=N_COMPONENTS, seed=0)
    X = _low_rank(3, N_COMPONENTS, 0.0, seed=7)

    assert svd.transform_one(_dicts(X)[0]) == {0: 0.0, 1: 0.0}
    np.testing.assert_array_equal(svd.transform_many(_frame(X)).to_numpy(), np.zeros((3, 2)))


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_learn_one_constant_input_stays_finite_and_orthonormal(estimator) -> None:
    x = {f"x{i}": float(i) for i in range(N_FEATURES)}
    svd = estimator(n_components=N_COMPONENTS, seed=0)

    for _ in range(200):
        svd.learn_one(x)

    _assert_orthonormal(svd._U)
    assert np.isfinite(svd._S).all()
    assert _max_angle(svd._U[:, :1], np.array([list(x.values())]).T) < 1e-6
    assert all(np.isfinite(v) for v in svd.transform_one(x).values())


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_learn_many_constant_input_stays_finite_and_orthonormal(estimator) -> None:
    X = _frame(np.tile(np.arange(N_FEATURES, dtype=float), (30, 1)))
    svd = estimator(n_components=N_COMPONENTS, seed=0)

    svd.learn_many(X)
    svd.learn_many(X)

    _assert_orthonormal(svd._U)
    assert np.isfinite(svd.transform_many(X).to_numpy()).all()


def test_online_svd_constant_input_tracks_singular_value() -> None:
    row = np.arange(N_FEATURES, dtype=float)
    svd = decomposition.OnlineSVD(n_components=N_COMPONENTS, seed=0)

    svd.learn_many(_frame(np.tile(row, (30, 1))))
    for _ in range(30):
        svd.learn_one(dict(zip([f"x{i}" for i in range(N_FEATURES)], row)))

    np.testing.assert_allclose(svd._S, [np.sqrt(60) * np.linalg.norm(row), 0.0], atol=1e-6)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_learn_one_piecewise_constant_input_spans_the_levels(estimator) -> None:
    rng = np.random.default_rng(11)
    levels = rng.normal(size=(N_COMPONENTS, N_FEATURES))
    X = np.repeat(levels, 50, axis=0)
    svd = estimator(n_components=N_COMPONENTS, seed=0)

    for x in _dicts(X):
        svd.learn_one(x)

    _assert_orthonormal(svd._U)
    assert _max_angle(svd._U, levels.T) < 1e-6


def test_online_svd_revert_oldest_matches_numpy_on_remaining_samples() -> None:
    rng = np.random.default_rng(13)
    X = rng.normal(size=(30, 4))
    svd = decomposition.OnlineSVD(n_components=4, seed=0)
    svd.learn_many(_frame(X[:8]))
    for x in _dicts(X[8:]):
        svd.learn_one(x)

    for x in _dicts(X[:5]):
        svd.revert(x, idx=0)

    U, S, Vt = np.linalg.svd(X[5:].T, full_matrices=False)
    np.testing.assert_allclose(svd._S, S, rtol=1e-8)
    np.testing.assert_allclose(svd._U @ np.diag(svd._S) @ svd._Vt, X[5:].T, atol=1e-8)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_rolling_window_forgets_old_subspace(estimator) -> None:
    rng = np.random.default_rng(14)
    old, new = (np.linalg.qr(rng.normal(size=(N_FEATURES, 2)))[0] for _ in range(2))
    X = np.vstack([rng.normal(size=(150, 2)) @ old.T, rng.normal(size=(150, 2)) @ new.T])
    X += 0.01 * rng.normal(size=X.shape)
    svd = utils.Rolling(estimator, window_size=50, n_components=4, seed=0)

    for x in _dicts(X):
        svd.update(x)

    assert svd.obj.n_seen == 50
    assert _max_angle(svd.obj._U[:, :2], _top_left_singular_vectors(X[-50:], 2)) < 1.0


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_standardized_stream_with_zero_first_sample_stays_finite(estimator) -> None:
    model = preprocessing.StandardScaler() | estimator(n_components=3, seed=0)

    for x, _ in datasets.TrumpApproval():
        model.learn_one(x)
        assert all(np.isfinite(v) for v in model.transform_one(x).values())


@pytest.mark.parametrize("cls", [decomposition.OnlineSVD])
@pytest.mark.parametrize("initialize", [1, 2])
def test_initialize_not_greater_than_n_components_raises(cls, initialize):
    with pytest.raises(ValueError, match="initialize must be greater than n_components"):
        cls(n_components=2, initialize=initialize)


@pytest.mark.parametrize("cls", [decomposition.OnlineSVD])
@pytest.mark.parametrize(("n_components", "initialize"), [(2, 0), (2, 3), (0, 3)])
def test_valid_initialize_is_accepted(cls, n_components, initialize):
    cls(n_components=n_components, initialize=initialize)
