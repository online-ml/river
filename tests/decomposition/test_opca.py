from __future__ import annotations

import numpy as np

from river import decomposition


def _subspace_distance(A, B):
    return np.linalg.norm(A @ A.T - B @ B.T, 2)


def _low_rank_stream(n_samples=3000, n_features=10, rank=3, noise=0.01, seed=0):
    rng = np.random.default_rng(seed)
    W, _ = np.linalg.qr(rng.standard_normal((n_features, rank)))
    scales = np.arange(rank, 0, -1, dtype=float)
    X = (rng.standard_normal((n_samples, rank)) * scales) @ W.T
    X += noise * rng.standard_normal(X.shape)
    return X, W


def _learn_array(model, X):
    for row in X:
        model.learn_one(dict(enumerate(row.tolist())))
    return model


def test_learn_one_tracks_subspace_change():
    X_before, _ = _low_rank_stream(n_samples=1000, seed=0)
    X_after, W_after = _low_rank_stream(n_samples=1000, seed=1)

    model = _learn_array(decomposition.OnlinePCA(n_components=3, b=6), X_before)
    _learn_array(model, X_after)

    assert _subspace_distance(model.S_hat, W_after) < 0.05


def test_large_sigma_rejects_every_update_after_first_block():
    X, _ = _low_rank_stream(n_samples=100)
    model = _learn_array(decomposition.OnlinePCA(n_components=3, b=6, sigma=1e9), X[:6])
    first = model.S_hat.copy()

    _learn_array(model, X[6:])

    np.testing.assert_array_equal(model.S_hat, first)


def test_large_tau_rejects_every_update_after_first_block():
    X, _ = _low_rank_stream(n_samples=100)
    model = _learn_array(decomposition.OnlinePCA(n_components=3, b=6, tau=1e9), X[:6])
    first = model.S_hat.copy()

    _learn_array(model, X[6:])

    np.testing.assert_array_equal(model.S_hat, first)


def test_default_thresholds_accept_updates():
    X_before, _ = _low_rank_stream(n_samples=6, seed=0)
    X_after, _ = _low_rank_stream(n_samples=6, seed=1)
    model = _learn_array(decomposition.OnlinePCA(n_components=3, b=6), X_before)
    first = model.S_hat.copy()

    _learn_array(model, X_after)

    assert _subspace_distance(model.S_hat, first) > 0.1
