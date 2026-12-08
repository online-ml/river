from __future__ import annotations

import math
import pickle
import random

import numpy as np
import pytest
from sklearn.decomposition import PCA

from river import datasets, decomposition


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


@pytest.mark.parametrize("b", [None, 6, 20])
def test_learn_one_complete_stream_matches_batch_pca(b):
    X, _ = _low_rank_stream()

    model = _learn_array(decomposition.OnlinePCA(n_components=3, b=b), X)

    components = PCA(n_components=3).fit(X).components_.T
    assert _subspace_distance(model.S_hat, components) < 0.05


def test_learn_one_default_params_full_rank_stream_approaches_batch_pca():
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.standard_normal((10, 10)))
    eigenvalues = np.array([10.0, 5.0] + [1.0] * 8)
    X = (rng.standard_normal((2000, 10)) * np.sqrt(eigenvalues)) @ Q.T

    model = _learn_array(decomposition.OnlinePCA(), X)

    _, eigenvectors = np.linalg.eigh(X.T @ X / len(X))
    assert _subspace_distance(model.S_hat, eigenvectors[:, -2:]) < 0.4


@pytest.mark.parametrize("observed_fraction", [0.9, 0.8, 0.6])
@pytest.mark.parametrize("b", [6, 20])
def test_learn_one_incomplete_stream_recovers_subspace(observed_fraction, b):
    X, W = _low_rank_stream()
    rng = np.random.default_rng(1)
    X_incomplete = np.where(rng.random(X.shape) < observed_fraction, X, np.nan)

    model = _learn_array(decomposition.OnlinePCA(n_components=3, b=b), X_incomplete)

    assert _subspace_distance(model.S_hat, W) < 0.05


@pytest.mark.parametrize("lambda_", [0.0, 0.1, 10.0])
def test_learn_one_with_regularisation_stays_orthonormal(lambda_):
    X, _ = _low_rank_stream(n_samples=1000)
    rng = np.random.default_rng(1)
    X_incomplete = np.where(rng.random(X.shape) < 0.7, X, np.nan)

    model = _learn_array(
        decomposition.OnlinePCA(n_components=3, b=6, lambda_=lambda_), X_incomplete
    )

    np.testing.assert_allclose(model.S_hat.T @ model.S_hat, np.identity(3), atol=1e-10)
    assert np.isfinite(model.S_hat).all()


def test_learn_one_tracks_subspace_change():
    X_before, _ = _low_rank_stream(n_samples=1000, seed=0)
    X_after, W_after = _low_rank_stream(n_samples=1000, seed=1)

    model = _learn_array(decomposition.OnlinePCA(n_components=3, b=6), X_before)
    _learn_array(model, X_after)

    assert _subspace_distance(model.S_hat, W_after) < 0.05


def test_first_block_is_leading_left_singular_vectors():
    X, _ = _low_rank_stream(n_samples=5)

    model = _learn_array(decomposition.OnlinePCA(n_components=2, b=5), X)

    U, _, _ = np.linalg.svd(X.T, full_matrices=False)
    assert _subspace_distance(model.S_hat, U[:, :2]) < 1e-10


@pytest.mark.parametrize("b", [None, 2, 3, 7])
def test_subspace_is_set_exactly_at_first_block_boundary(b):
    X, _ = _low_rank_stream(n_samples=60)
    block_size = 50 if b is None else b
    model = decomposition.OnlinePCA(n_components=2, b=b)

    for i, row in enumerate(X, start=1):
        model.learn_one(dict(enumerate(row.tolist())))
        assert model.n_seen == i
        assert (model.S_hat is None) == (i < block_size)


def test_subspace_only_changes_at_block_boundaries():
    X, _ = _low_rank_stream(n_samples=40)
    model = decomposition.OnlinePCA(n_components=2, b=4)

    previous = None
    for i, row in enumerate(X, start=1):
        model.learn_one(dict(enumerate(row.tolist())))
        if previous is not None and i % 4:
            np.testing.assert_array_equal(model.S_hat, previous)
        previous = None if model.S_hat is None else model.S_hat.copy()


def test_transform_one_before_any_learn_returns_zeros():
    model = decomposition.OnlinePCA(n_components=3)

    assert model.transform_one({"a": 1.0, "b": 2.0, "c": 3.0}) == {0: 0.0, 1: 0.0, 2: 0.0}


def test_transform_one_before_first_block_returns_zeros():
    model = decomposition.OnlinePCA(n_components=2, b=5)
    model.learn_one({"a": 1.0, "b": 2.0, "c": 3.0})

    assert model.transform_one({"a": 1.0, "b": 2.0, "c": 3.0}) == {0: 0.0, 1: 0.0}


def test_transform_one_is_projection_on_subspace():
    X, _ = _low_rank_stream(n_samples=100)
    model = _learn_array(decomposition.OnlinePCA(n_components=3, b=6), X)

    x = X[-1]
    out = model.transform_one(dict(enumerate(x.tolist())))

    assert list(out) == [0, 1, 2]
    assert all(isinstance(v, float) for v in out.values())
    np.testing.assert_allclose(list(out.values()), x @ model.S_hat)


def test_transform_one_treats_missing_key_and_nan_alike():
    X, _ = _low_rank_stream(n_samples=100)
    model = _learn_array(decomposition.OnlinePCA(n_components=3, b=6), X)
    x = dict(enumerate(X[-1].tolist()))

    without_key = {k: v for k, v in x.items() if k != 4}
    with_nan = {**x, 4: math.nan}

    expected = model.transform_one(without_key)
    assert model.transform_one(with_nan) == expected
    assert all(math.isfinite(v) for v in expected.values())


@pytest.mark.parametrize("lambda_", [0.0, 10.0])
@pytest.mark.parametrize("missing", [[4], [0, 7], [1, 3, 5]])
def test_transform_one_fits_scores_on_observed_features(missing, lambda_):
    X, _ = _low_rank_stream(n_samples=300, noise=0.0)
    model = _learn_array(decomposition.OnlinePCA(n_components=3, b=6, lambda_=lambda_), X)
    x = dict(enumerate(X[-1].tolist()))

    complete = np.array(list(model.transform_one(x).values()))
    partial = model.transform_one({k: v for k, v in x.items() if k not in missing})

    np.testing.assert_allclose(list(partial.values()), complete, atol=1e-8)


def test_transform_one_with_no_observed_feature_returns_zeros():
    X, _ = _low_rank_stream(n_samples=100)
    model = _learn_array(decomposition.OnlinePCA(n_components=3, b=6), X)

    assert model.transform_one({}) == {0: 0.0, 1: 0.0, 2: 0.0}


def test_transform_one_ignores_unseen_features():
    X, _ = _low_rank_stream(n_samples=100)
    model = _learn_array(decomposition.OnlinePCA(n_components=3, b=6), X)
    x = dict(enumerate(X[-1].tolist()))

    assert model.transform_one({**x, "new": 1e9}) == model.transform_one(x)


def test_learn_one_treats_missing_key_as_nan():
    X, _ = _low_rank_stream(n_samples=60)
    with_nan = decomposition.OnlinePCA(n_components=2, b=4)
    without_key = decomposition.OnlinePCA(n_components=2, b=4)

    for i, row in enumerate(X):
        x = dict(enumerate(row.tolist()))
        if i % 3 == 1:
            x[2] = math.nan
        with_nan.learn_one(x)
        if i % 3 == 1:
            del x[2]
        without_key.learn_one(x)

    np.testing.assert_array_equal(with_nan.S_hat, without_key.S_hat)


def test_learn_one_ignores_features_unseen_in_first_sample():
    X, _ = _low_rank_stream(n_samples=60)
    plain = decomposition.OnlinePCA(n_components=2, b=4)
    extra = decomposition.OnlinePCA(n_components=2, b=4)

    for i, row in enumerate(X):
        x = dict(enumerate(row.tolist()))
        plain.learn_one(x)
        extra.learn_one({**x, "late": float(i)} if i else x)

    assert extra.feature_names_in_ == list(range(10))
    np.testing.assert_array_equal(plain.S_hat, extra.S_hat)


def test_learn_one_feature_order_has_no_impact():
    X, _ = _low_rank_stream(n_samples=60)
    ordered = decomposition.OnlinePCA(n_components=2, b=4)
    shuffled = decomposition.OnlinePCA(n_components=2, b=4)
    rng = random.Random(0)

    for row in X:
        x = {f"f{i}": v for i, v in enumerate(row.tolist())}
        keys = list(x)
        rng.shuffle(keys)
        ordered.learn_one(x)
        shuffled.learn_one({k: x[k] for k in keys})

    np.testing.assert_array_equal(ordered.S_hat, shuffled.S_hat)
    assert ordered.transform_one(x) == shuffled.transform_one(x)


def test_learn_one_all_nan_sample_keeps_subspace_finite():
    X, _ = _low_rank_stream(n_samples=60)
    X[::5] = np.nan

    model = _learn_array(decomposition.OnlinePCA(n_components=2, b=4), X)

    assert np.isfinite(model.S_hat).all()
    assert all(math.isfinite(v) for v in model.transform_one(dict(enumerate(X[1]))).values())


@pytest.mark.parametrize("value", [math.inf, -math.inf])
def test_non_finite_values_are_treated_as_missing(value):
    X, _ = _low_rank_stream(n_samples=60)
    with_inf = decomposition.OnlinePCA(n_components=2, b=4)
    with_nan = decomposition.OnlinePCA(n_components=2, b=4)

    for i, row in enumerate(X):
        x = dict(enumerate(row.tolist()))
        with_inf.learn_one({**x, 3: value} if i == 58 else x)
        with_nan.learn_one({**x, 3: math.nan} if i == 58 else x)

    np.testing.assert_array_equal(with_inf.S_hat, with_nan.S_hat)
    x = dict(enumerate(X[-1].tolist()))
    out = with_inf.transform_one({**x, 3: value})
    assert out == with_inf.transform_one({**x, 3: math.nan})
    assert all(math.isfinite(v) for v in out.values())


def test_learn_one_all_nan_first_block_keeps_subspace_finite():
    model = decomposition.OnlinePCA(n_components=2)

    for _ in range(50):
        model.learn_one({"a": math.nan, "b": math.nan, "c": math.nan})

    assert np.isfinite(model.S_hat).all()


def test_learn_one_zero_stream_keeps_subspace_finite():
    model = decomposition.OnlinePCA(n_components=2, b=3)

    for _ in range(30):
        model.learn_one({"a": 0.0, "b": 0.0, "c": 0.0})

    assert np.isfinite(model.S_hat).all()
    assert all(
        math.isfinite(v) for v in model.transform_one({"a": 1.0, "b": 2.0, "c": 3.0}).values()
    )


def test_learn_one_rank_deficient_stream_with_sigma_rejects_degenerate_updates():
    model = decomposition.OnlinePCA(n_components=2, b=3, sigma=1e-8)
    rng = np.random.default_rng(0)

    model.learn_one({"a": 1.0, "b": 0.0, "c": 0.0})
    model.learn_one({"a": 0.0, "b": 1.0, "c": 0.0})
    model.learn_one({"a": 0.0, "b": 0.0, "c": 1.0})
    first = model.S_hat.copy()
    for t in rng.standard_normal(30):
        model.learn_one({"a": t, "b": 2 * t, "c": -t})

    np.testing.assert_array_equal(model.S_hat, first)


def test_learn_one_rank_deficient_stream_keeps_orthonormal_basis():
    model = decomposition.OnlinePCA(n_components=2, b=3)
    rng = np.random.default_rng(0)

    for t in rng.standard_normal(30):
        model.learn_one({"a": t, "b": 2 * t, "c": -t})

    np.testing.assert_allclose(model.S_hat.T @ model.S_hat, np.identity(2), atol=1e-10)
    direction = np.array([1.0, 2.0, -1.0]) / math.sqrt(6)
    assert math.isclose(np.linalg.norm(model.S_hat.T @ direction), 1.0)


def test_learn_one_constant_stream():
    model = decomposition.OnlinePCA(n_components=2)

    for _ in range(100):
        model.learn_one({"a": 1, "b": 2, "c": 3})

    out = model.transform_one({"a": 1, "b": 2, "c": 3})
    assert math.isclose(abs(out[0]), math.sqrt(14))
    assert math.isclose(out[1], 0.0, abs_tol=1e-9)


def test_n_components_equal_to_n_features():
    X, _ = _low_rank_stream(n_samples=60, n_features=3, rank=3)

    model = _learn_array(decomposition.OnlinePCA(n_components=3, b=4), X)

    np.testing.assert_allclose(model.S_hat @ model.S_hat.T, np.identity(3), atol=1e-10)
    x = X[-1]
    np.testing.assert_allclose(
        np.linalg.norm(list(model.transform_one(dict(enumerate(x.tolist()))).values())),
        np.linalg.norm(x),
    )


def test_learn_one_first_sample_with_too_few_features_raises():
    model = decomposition.OnlinePCA(n_components=3)

    with pytest.raises(ValueError, match="n_components"):
        model.learn_one({"a": 1.0, "b": 2.0})


def test_learn_one_empty_first_sample_raises():
    with pytest.raises(ValueError, match="n_components"):
        decomposition.OnlinePCA().learn_one({})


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


def test_basis_sign_is_deterministic():
    X, _ = _low_rank_stream(n_samples=100)

    model = _learn_array(decomposition.OnlinePCA(n_components=3, b=6), X)

    pivots = model.S_hat[np.abs(model.S_hat).argmax(axis=0), np.arange(3)]
    assert (pivots > 0).all()


@pytest.mark.parametrize(
    "params",
    [
        {"n_components": 0},
        {"n_components": -1},
        {"n_components": 3, "b": 2},
        {"lambda_": -0.1},
        {"sigma": -0.1},
        {"tau": -0.1},
    ],
)
def test_init_invalid_params_raise(params):
    with pytest.raises(ValueError):
        decomposition.OnlinePCA(**params)


def test_pickle_roundtrip_mid_block():
    X, _ = _low_rank_stream(n_samples=23)
    model = _learn_array(decomposition.OnlinePCA(n_components=2, b=5), X[:13])

    restored = pickle.loads(pickle.dumps(model))
    _learn_array(model, X[13:])
    _learn_array(restored, X[13:])

    np.testing.assert_array_equal(model.S_hat, restored.S_hat)


def test_trump_approval_outputs_are_finite():
    model = decomposition.OnlinePCA(n_components=2, b=4)

    for x, _ in datasets.TrumpApproval().take(200):
        model.learn_one(x)
        assert all(math.isfinite(v) for v in model.transform_one(x).values())
