from __future__ import annotations

import math
import random

import numpy as np
import pytest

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


@pytest.mark.parametrize("b", [None, 2, 3, 7])
def test_subspace_is_set_exactly_at_first_block_boundary(b):
    X, _ = _low_rank_stream(n_samples=20)
    block_size = 2 if b is None else b
    model = decomposition.OnlinePCA(n_components=2, b=b)

    for i, row in enumerate(X, start=1):
        model.learn_one(dict(enumerate(row.tolist())))
        assert model.n_seen == i
        assert (model.S_hat is None) == (i < block_size)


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


def test_transform_one_treats_missing_and_nan_as_zero():
    X, _ = _low_rank_stream(n_samples=100)
    model = _learn_array(decomposition.OnlinePCA(n_components=3, b=6), X)
    x = dict(enumerate(X[-1].tolist()))

    without_key = {k: v for k, v in x.items() if k != 4}
    with_nan = {**x, 4: math.nan}
    with_zero = {**x, 4: 0.0}

    expected = model.transform_one(with_zero)
    assert model.transform_one(without_key) == expected
    assert model.transform_one(with_nan) == expected
    assert all(math.isfinite(v) for v in expected.values())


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
