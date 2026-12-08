from __future__ import annotations

import typing

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import pytest
from scipy.linalg import subspace_angles

from river import base, datasets, decomposition, preprocessing, utils
from river.decomposition import osvd
from tests.frames import FrameBackend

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
@pytest.mark.parametrize("noise", [0.0, 0.01])
def test_learn_one_low_rank_stream_recovers_numpy_subspace(estimator, noise: float) -> None:
    X = _low_rank(300, N_COMPONENTS, noise, seed=1)
    svd = estimator(n_components=N_COMPONENTS, seed=0)

    for x in _dicts(X):
        svd.learn_one(x)

    assert _max_angle(svd._U, _top_left_singular_vectors(X, N_COMPONENTS)) < 0.1
    _assert_orthonormal(svd._U)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_learn_one_noisy_stream_reconstructs_close_to_numpy(estimator) -> None:
    X = _low_rank(300, 3, 1.0, seed=2)
    svd = estimator(n_components=3, seed=0)

    for x in _dicts(X):
        svd.learn_one(x)

    best = _relative_reconstruction_error(_top_left_singular_vectors(X, 3), X)
    assert _relative_reconstruction_error(svd._U, X) <= 1.05 * best


def test_online_svd_singular_values_match_numpy() -> None:
    X = _low_rank(200, N_COMPONENTS, 0.01, seed=3)
    svd = decomposition.OnlineSVD(n_components=N_COMPONENTS, seed=0)

    for x in _dicts(X):
        svd.learn_one(x)

    expected = np.linalg.svd(X.T, compute_uv=False)[:N_COMPONENTS]
    np.testing.assert_allclose(svd._S, expected, rtol=1e-6)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_learn_many_and_learn_one_agree_on_subspace(estimator) -> None:
    X = _low_rank(300, N_COMPONENTS, 0.01, seed=4)
    df = _frame(X)
    one = estimator(n_components=N_COMPONENTS, seed=0)
    many = estimator(n_components=N_COMPONENTS, seed=0)

    for x in _dicts(X):
        one.learn_one(x)
    many.learn_many(df.iloc[:20])
    many.learn_many(df.iloc[20:])

    assert _max_angle(one._U, many._U) < 0.1


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_learn_many_matches_numpy_on_initial_batch(estimator) -> None:
    X = _low_rank(50, 3, 0.1, seed=5)
    svd = estimator(n_components=3, seed=0)

    svd.learn_many(_frame(X))

    assert _max_angle(svd._U, _top_left_singular_vectors(X, 3)) < 1e-6
    np.testing.assert_allclose(svd._S, np.linalg.svd(X.T, compute_uv=False)[:3], rtol=1e-8)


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
def test_feature_order_does_not_change_projection(estimator) -> None:
    X = _low_rank(60, N_COMPONENTS, 0.1, seed=8)
    reference = estimator(n_components=N_COMPONENTS, seed=0)
    shuffled = estimator(n_components=N_COMPONENTS, seed=0)
    order = list(reversed(range(N_FEATURES)))

    for x in _dicts(X):
        reference.learn_one(x)
        shuffled.learn_one({f"x{i}": x[f"x{i}"] for i in order})

    x = _dicts(X)[0]
    assert reference.transform_one(x) == pytest.approx(shuffled.transform_one(x))


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_missing_features_count_as_zero_and_new_features_are_ignored(estimator) -> None:
    X = _low_rank(60, N_COMPONENTS, 0.1, seed=9)
    svd = estimator(n_components=N_COMPONENTS, seed=0)
    for x in _dicts(X):
        svd.learn_one(x)
    x = _dicts(X)[0]

    missing = {k: v for k, v in x.items() if k != "x0"}
    extra = {**x, "unseen": 123.0}

    assert svd.transform_one(missing) == pytest.approx(svd.transform_one({**x, "x0": 0.0}))
    assert svd.transform_one(extra) == pytest.approx(svd.transform_one(x))


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_transform_many_aligns_columns_by_name(estimator) -> None:
    X = _low_rank(60, N_COMPONENTS, 0.1, seed=10)
    df = _frame(X)
    svd = estimator(n_components=N_COMPONENTS, seed=0)
    svd.learn_many(df)

    reordered = svd.transform_many(df[list(reversed(df.columns))])
    missing = svd.transform_many(df.drop(columns=["x0"]))

    np.testing.assert_allclose(reordered.to_numpy(), svd.transform_many(df).to_numpy())
    np.testing.assert_allclose(missing.to_numpy(), svd.transform_many(df.assign(x0=0.0)).to_numpy())


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_transform_many_treats_missing_values_as_zero(estimator) -> None:
    X = _low_rank(60, N_COMPONENTS, 0.1, seed=16)
    df = _frame(X)
    svd = estimator(n_components=N_COMPONENTS, seed=0)
    svd.learn_many(df)
    x = {k: v for k, v in _dicts(X)[0].items() if k != "x0"}

    out = svd.transform_many(df.iloc[:1].assign(x0=np.nan))

    np.testing.assert_allclose(out.iloc[0].to_numpy(), [svd.transform_one(x)[k] for k in range(2)])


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


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize(
    ("n_components", "max_angle", "rtol"), [(N_COMPONENTS, 0.5, 1e-5), (N_FEATURES, 1e-8, 1e-10)]
)
def test_revert_last_update_restores_decomposition(
    estimator, n_components: int, max_angle: float, rtol: float
) -> None:
    X = _low_rank(40, N_COMPONENTS, 0.01, seed=12)
    svd = estimator(n_components=n_components, seed=0)
    svd.learn_many(_frame(X[:10]))
    for x in _dicts(X[10:-1]):
        svd.learn_one(x)
    x_last = _dicts(X)[-1]
    U_before, S_before = svd._U.copy(), svd._S.copy()

    svd.update(x_last)
    svd.revert(x_last, idx=-1)

    assert svd.n_seen == 39
    assert _max_angle(svd._U, U_before) < max_angle
    np.testing.assert_allclose(svd._S, S_before, rtol=rtol)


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
def test_transform_many_returns_input_backend(estimator, frame_backend: FrameBackend) -> None:
    X = _low_rank(30, N_COMPONENTS, 0.1, seed=15)
    data = {f"x{i}": X[:, i].tolist() for i in range(N_FEATURES)}
    reference = estimator(n_components=N_COMPONENTS, seed=0)
    reference.learn_many(pd.DataFrame(data))
    svd = estimator(n_components=N_COMPONENTS, seed=0)
    native = frame_backend.frame(data)

    svd.learn_many(native)
    out = svd.transform_many(native)

    assert type(out) is type(native)
    np.testing.assert_allclose(
        nw.from_native(out, eager_only=True).to_numpy().astype(float),
        reference.transform_many(pd.DataFrame(data)).to_numpy(),
        atol=1e-9,
    )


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


@pytest.mark.parametrize("n_components", [2, 3, 5])
def test_online_svd_samples_in_span_keep_orthonormal_basis(n_components: int) -> None:
    rng = np.random.default_rng(17)
    X = np.vstack([np.tile(rng.normal(size=5), (10, 1)), rng.normal(size=(9, 5))])
    svd = decomposition.OnlineSVD(n_components=n_components, force_orth=False, seed=0)

    for x in X:
        svd.update(x)

    _assert_orthonormal(svd._U)
    expected = np.linalg.svd(X.T, compute_uv=False)[:n_components]
    if n_components == 5:
        np.testing.assert_allclose(svd._S, expected, atol=1e-8)
    else:
        assert svd._S[0] == pytest.approx(expected[0], rel=0.05)


def test_orthogonalize_restores_orthonormal_basis_and_keeps_product() -> None:
    rng = np.random.default_rng(18)
    U = np.linalg.qr(rng.normal(size=(6, 3)))[0]
    U[:, 1] += 1e-3 * U[:, 0]
    S = np.array([3.0, 2.0, 1.0])
    Vt = np.linalg.qr(rng.normal(size=(10, 3)))[0].T
    product = U @ np.diag(S) @ Vt

    U_, S_, Vt_ = osvd._orthogonalize(U.copy(), S.copy(), Vt.copy())

    _assert_orthonormal(U_)
    np.testing.assert_allclose(U_ @ np.diag(S_) @ Vt_, product, atol=1e-12)


def test_online_svd_update_accepts_batch_with_more_rows_than_features() -> None:
    rng = np.random.default_rng(19)
    X = rng.normal(size=(30, 4))
    svd = decomposition.OnlineSVD(n_components=4, seed=0)
    svd.learn_many(_frame(X[:8]))

    svd.update(X[8:])

    assert svd.n_seen == 30
    np.testing.assert_allclose(svd._S, np.linalg.svd(X.T, compute_uv=False), rtol=1e-8)
    np.testing.assert_allclose(svd._U @ np.diag(svd._S) @ svd._Vt, X.T, atol=1e-8)


def test_online_svd_learn_many_respects_initialize() -> None:
    X = _low_rank(20, N_COMPONENTS, 0.0, seed=20)
    svd = decomposition.OnlineSVD(n_components=N_COMPONENTS, initialize=10, seed=0)

    svd.learn_many(_frame(X[:5]))
    assert not hasattr(svd, "_S")
    for x in _dicts(X[5:]):
        svd.learn_one(x)

    assert svd.n_seen == 20
    assert svd._Vt.shape == (N_COMPONENTS, 20)
    np.testing.assert_allclose(svd._U @ np.diag(svd._S) @ svd._Vt, X.T, atol=1e-8)


@pytest.mark.parametrize(("window_size", "n_components", "initialize"), [(2, 2, 0), (3, 3, 0)])
def test_rolling_window_keeps_every_sample_in_window(
    window_size: int, n_components: int, initialize: int
) -> None:
    X = np.random.default_rng(21).normal(size=(30, 4))
    svd = utils.Rolling(
        decomposition.OnlineSVD,
        window_size=window_size,
        n_components=n_components,
        initialize=initialize,
        seed=0,
    )

    for x in _dicts(X):
        svd.update(x)

    assert svd.obj.n_seen == window_size
    assert svd.obj._Vt.shape[1] == window_size
    np.testing.assert_allclose(
        svd.obj._U @ np.diag(svd.obj._S) @ svd.obj._Vt, X[-window_size:].T, atol=1e-8
    )


def test_rolling_window_smaller_than_initialize_buffers_the_window() -> None:
    X = np.random.default_rng(22).normal(size=(10, 4))
    svd = utils.Rolling(
        decomposition.OnlineSVD, window_size=3, n_components=2, initialize=5, seed=0
    )

    for x in _dicts(X):
        svd.update(x)

    assert svd.obj.n_seen == 3
    np.testing.assert_array_equal(svd.obj._X_init, X[-3:])


@pytest.mark.parametrize("n_rows", [1, 3])
def test_online_svd_first_batch_smaller_than_n_components(n_rows: int) -> None:
    X = np.random.default_rng(23).normal(size=(20, 5))
    svd = decomposition.OnlineSVD(n_components=4, seed=0)

    svd.learn_many(_frame(X[:n_rows]))
    for x in _dicts(X[n_rows:]):
        svd.learn_one(x)

    assert svd._U.shape == (5, 4)
    _assert_orthonormal(svd._U)
    assert svd._S[0] == pytest.approx(np.linalg.svd(X.T, compute_uv=False)[0], rel=0.05)


@pytest.mark.parametrize("learn", ["one", "many"])
def test_online_svd_n_components_greater_than_n_features(learn: str) -> None:
    X = np.random.default_rng(24).normal(size=(20, 4))
    svd = decomposition.OnlineSVD(n_components=6, seed=0)

    if learn == "one":
        for x in _dicts(X):
            svd.learn_one(x)
    else:
        svd.learn_many(_frame(X[:10]))
        svd.learn_many(_frame(X[10:]))

    assert svd._U.shape == (4, 4)
    np.testing.assert_allclose(svd._S, np.linalg.svd(X.T, compute_uv=False), rtol=1e-8)
    assert len(svd.transform_one(_dicts(X)[0])) == 4


def test_online_svd_revert_one_dimensional_array_reverts_one_sample() -> None:
    X = np.random.default_rng(25).normal(size=(21, 5))
    svd = decomposition.OnlineSVD(n_components=5, seed=0)
    svd.learn_many(_frame(X[:20]))

    svd.update(X[20])
    svd.revert(X[20], idx=-1)

    assert svd.n_seen == 20
    assert svd._Vt.shape == (5, 20)
    np.testing.assert_allclose(svd._U @ np.diag(svd._S) @ svd._Vt, X[:20].T, atol=1e-8)


def test_learn_one_treats_missing_values_as_zero() -> None:
    X = _low_rank(20, N_COMPONENTS, 0.1, seed=26)
    with_nan = decomposition.OnlineSVD(n_components=N_COMPONENTS, seed=0)
    with_zero = decomposition.OnlineSVD(n_components=N_COMPONENTS, seed=0)

    for i, x in enumerate(_dicts(X)):
        with_nan.learn_one({**x, "x0": float("nan")} if i == 10 else x)
        with_zero.learn_one({**x, "x0": 0.0} if i == 10 else x)

    np.testing.assert_allclose(with_nan._S, with_zero._S)
    assert with_nan.transform_one({**_dicts(X)[0], "x0": None}) == pytest.approx(
        with_zero.transform_one({**_dicts(X)[0], "x0": 0.0})
    )


def test_transform_one_returns_zeros_while_buffering() -> None:
    X = _low_rank(5, N_COMPONENTS, 0.1, seed=27)
    svd = decomposition.OnlineSVD(n_components=N_COMPONENTS, initialize=5, seed=0)

    for x in _dicts(X[:4]):
        svd.learn_one(x)

    assert svd.transform_one(_dicts(X)[0]) == {0: 0.0, 1: 0.0}
    np.testing.assert_array_equal(svd.transform_many(_frame(X)).to_numpy(), np.zeros((5, 2)))


@pytest.mark.parametrize("n_components", [0, N_FEATURES + 2])
def test_transform_width_does_not_change_after_learning(n_components: int) -> None:
    X = _low_rank(20, N_COMPONENTS, 0.1, seed=28)
    svd = decomposition.OnlineSVD(n_components=n_components, seed=0)
    x = _dicts(X)[0]

    before_one = svd.transform_one(x)
    before_many = svd.transform_many(_frame(X))
    for row in _dicts(X):
        svd.learn_one(row)

    assert before_one.keys() == svd.transform_one(x).keys()
    assert list(before_many.columns) == list(svd.transform_many(_frame(X)).columns)
