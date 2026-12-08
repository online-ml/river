from __future__ import annotations

import typing

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import subspace_angles

from river import base, datasets, decomposition, preprocessing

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
def test_standardized_stream_with_zero_first_sample_stays_finite(estimator) -> None:
    model = preprocessing.StandardScaler() | estimator(n_components=3, seed=0)

    for x, _ in datasets.TrumpApproval():
        model.learn_one(x)
        assert all(np.isfinite(v) for v in model.transform_one(x).values())
