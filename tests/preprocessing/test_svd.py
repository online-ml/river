from __future__ import annotations

import pickle
import typing

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import pytest
from scipy.linalg import subspace_angles
from sklearn.decomposition import TruncatedSVD

from river import base, datasets, preprocessing, utils
from river.preprocessing.svd import _orthogonalize
from tests.frames import FrameBackend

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


def _left_vectors(svd: preprocessing.SVD) -> np.ndarray:
    U = svd.U
    assert U is not None
    return U


def _max_angle(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.rad2deg(subspace_angles(A, B).max()))


def _top_left_singular_vectors(X: np.ndarray, k: int) -> np.ndarray:
    return np.linalg.svd(X.T, full_matrices=False)[0][:, :k]


def _relative_reconstruction_error(U: np.ndarray, X: np.ndarray) -> float:
    return float(np.linalg.norm(X.T - U @ (U.T @ X.T)) / np.linalg.norm(X))


def _assert_orthonormal(U: np.ndarray) -> None:
    np.testing.assert_allclose(U.T @ U, np.eye(U.shape[1]), atol=1e-8)


@pytest.mark.parametrize("noise", [0.0, 0.01])
def test_learn_one_low_rank_stream_recovers_numpy_subspace(noise: float) -> None:
    X = _low_rank(300, N_COMPONENTS, noise, seed=1)
    svd = preprocessing.SVD(n_components=N_COMPONENTS, seed=0)

    for x in _dicts(X):
        svd.learn_one(x)

    assert _max_angle(svd.V, _top_left_singular_vectors(X, N_COMPONENTS)) < 0.1
    _assert_orthonormal(svd.V)


def test_learn_one_noisy_stream_reconstructs_close_to_numpy() -> None:
    X = _low_rank(300, 3, 1.0, seed=2)
    svd = preprocessing.SVD(n_components=3, seed=0)

    for x in _dicts(X):
        svd.learn_one(x)

    best = _relative_reconstruction_error(_top_left_singular_vectors(X, 3), X)
    assert _relative_reconstruction_error(svd.V, X) <= 1.05 * best


def test_svd_singular_values_match_numpy() -> None:
    X = _low_rank(200, N_COMPONENTS, 0.01, seed=3)
    svd = preprocessing.SVD(n_components=N_COMPONENTS, seed=0)

    for x in _dicts(X):
        svd.learn_one(x)

    expected = np.linalg.svd(X.T, compute_uv=False)[:N_COMPONENTS]
    np.testing.assert_allclose(svd.s, expected, rtol=1e-6)


def test_svd_converges_to_sklearn_on_separated_spectrum() -> None:
    rng = np.random.default_rng(42)
    basis, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    X = (rng.normal(size=(1024, 6)) * [4, 2, 0.5, 0.4, 0.3, 0.2]) @ basis.T
    rows = _dicts(X)

    svd = preprocessing.SVD(n_components=2, seed=42)
    for start, stop, angle_limit, singular_rtol in (
        (0, 32, 2.0, 0.01),
        (32, len(X), 0.1, 0.0005),
    ):
        for x in rows[start:stop]:
            svd.learn_one(x)

        prefix = X[:stop]
        reference = TruncatedSVD(n_components=2, algorithm="arpack", random_state=42).fit(prefix)
        assert _max_angle(svd.V, reference.components_.T) < angle_limit
        np.testing.assert_allclose(svd.s, reference.singular_values_, rtol=singular_rtol)


def test_learn_many_and_learn_one_agree_on_subspace() -> None:
    X = _low_rank(300, N_COMPONENTS, 0.01, seed=4)
    df = _frame(X)
    one = preprocessing.SVD(n_components=N_COMPONENTS, seed=0)
    many = preprocessing.SVD(n_components=N_COMPONENTS, seed=0)

    for x in _dicts(X):
        one.learn_one(x)
    many.learn_many(df.iloc[:20])
    many.learn_many(df.iloc[20:])

    assert _max_angle(one.V, many.V) < 0.1


def test_learn_many_matches_numpy_on_initial_batch() -> None:
    X = _low_rank(50, 3, 0.1, seed=5)
    svd = preprocessing.SVD(n_components=3, seed=0)

    svd.learn_many(_frame(X))

    assert _max_angle(svd.V, _top_left_singular_vectors(X, 3)) < 1e-6
    np.testing.assert_allclose(svd.s, np.linalg.svd(X.T, compute_uv=False)[:3], rtol=1e-8)


def test_transform_many_matches_transform_one() -> None:
    X = _low_rank(100, N_COMPONENTS, 0.1, seed=6)
    df = _frame(X)
    svd = preprocessing.SVD(n_components=N_COMPONENTS, seed=0)
    svd.learn_many(df.iloc[:80])

    many = svd.transform_many(df.iloc[80:])

    assert list(many.index) == list(df.index[80:])
    for (_, row), x in zip(many.iterrows(), _dicts(X[80:])):
        one = svd.transform_one(x)
        np.testing.assert_allclose(row.to_numpy(), [one[k] for k in range(N_COMPONENTS)])


def test_transform_before_learning_returns_zeros() -> None:
    svd = preprocessing.SVD(n_components=N_COMPONENTS, seed=0)
    X = _low_rank(3, N_COMPONENTS, 0.0, seed=7)

    assert svd.transform_one(_dicts(X)[0]) == {0: 0.0, 1: 0.0}
    np.testing.assert_array_equal(svd.transform_many(_frame(X)).to_numpy(), np.zeros((3, 2)))


def test_feature_order_does_not_change_projection() -> None:
    X = _low_rank(60, N_COMPONENTS, 0.1, seed=8)
    reference = preprocessing.SVD(n_components=N_COMPONENTS, seed=0)
    shuffled = preprocessing.SVD(n_components=N_COMPONENTS, seed=0)
    order = list(reversed(range(N_FEATURES)))

    for x in _dicts(X):
        reference.learn_one(x)
        shuffled.learn_one({f"x{i}": x[f"x{i}"] for i in order})

    x = _dicts(X)[0]
    assert reference.transform_one(x) == pytest.approx(shuffled.transform_one(x))


def test_transform_one_ignores_unknown_features_and_zero_fills_missing_ones() -> None:
    X = _low_rank(60, N_COMPONENTS, 0.1, seed=9)
    svd = preprocessing.SVD(n_components=N_COMPONENTS, seed=0)
    for x in _dicts(X):
        svd.learn_one(x)
    x = _dicts(X)[0]

    missing = {k: v for k, v in x.items() if k != "x0"}
    extra = {**x, "unseen": 123.0}

    assert svd.transform_one(missing) == pytest.approx(svd.transform_one({**x, "x0": 0.0}))
    assert svd.transform_one(extra) == pytest.approx(svd.transform_one(x))


def test_transform_many_aligns_columns_by_name() -> None:
    X = _low_rank(60, N_COMPONENTS, 0.1, seed=10)
    df = _frame(X)
    svd = preprocessing.SVD(n_components=N_COMPONENTS, seed=0)
    svd.learn_many(df)

    reordered = svd.transform_many(df[list(reversed(df.columns))])
    missing = svd.transform_many(df.drop(columns=["x0"]))

    np.testing.assert_allclose(reordered.to_numpy(), svd.transform_many(df).to_numpy())
    np.testing.assert_allclose(missing.to_numpy(), svd.transform_many(df.assign(x0=0.0)).to_numpy())


def test_transform_many_treats_missing_values_as_zero() -> None:
    X = _low_rank(60, N_COMPONENTS, 0.1, seed=16)
    df = _frame(X)
    svd = preprocessing.SVD(n_components=N_COMPONENTS, seed=0)
    svd.learn_many(df)
    x = {k: v for k, v in _dicts(X)[0].items() if k != "x0"}

    out = svd.transform_many(df.iloc[:1].assign(x0=np.nan))

    np.testing.assert_allclose(out.iloc[0].to_numpy(), [svd.transform_one(x)[k] for k in range(2)])


def test_learn_one_constant_input_stays_finite_and_orthonormal() -> None:
    x: dict[base.typing.FeatureName, float] = {f"x{i}": float(i) for i in range(N_FEATURES)}
    svd = preprocessing.SVD(n_components=N_COMPONENTS, seed=0)

    for _ in range(200):
        svd.learn_one(x)

    _assert_orthonormal(svd.V)
    assert np.isfinite(svd.s).all()
    assert _max_angle(svd.V[:, :1], np.array([list(x.values())]).T) < 1e-6
    assert all(np.isfinite(v) for v in svd.transform_one(x).values())


def test_learn_many_constant_input_stays_finite_and_orthonormal() -> None:
    X = _frame(np.tile(np.arange(N_FEATURES, dtype=float), (30, 1)))
    svd = preprocessing.SVD(n_components=N_COMPONENTS, seed=0)

    svd.learn_many(X)
    svd.learn_many(X)

    _assert_orthonormal(svd.V)
    assert np.isfinite(svd.transform_many(X).to_numpy()).all()


def test_svd_constant_input_tracks_singular_value() -> None:
    row = np.arange(N_FEATURES, dtype=float)
    svd = preprocessing.SVD(n_components=N_COMPONENTS, seed=0)

    svd.learn_many(_frame(np.tile(row, (30, 1))))
    for _ in range(30):
        svd.learn_one(dict(zip([f"x{i}" for i in range(N_FEATURES)], row)))

    np.testing.assert_allclose(svd.s, [np.sqrt(60) * np.linalg.norm(row), 0.0], atol=1e-6)


def test_learn_one_piecewise_constant_input_spans_the_levels() -> None:
    rng = np.random.default_rng(11)
    levels = rng.normal(size=(N_COMPONENTS, N_FEATURES))
    X = np.repeat(levels, 50, axis=0)
    svd = preprocessing.SVD(n_components=N_COMPONENTS, seed=0)

    for x in _dicts(X):
        svd.learn_one(x)

    _assert_orthonormal(svd.V)
    assert _max_angle(svd.V, levels.T) < 1e-6


@pytest.mark.parametrize(
    ("n_components", "max_angle", "rtol"), [(N_COMPONENTS, 0.5, 1e-5), (N_FEATURES, 1e-8, 1e-10)]
)
def test_revert_last_update_restores_decomposition(
    n_components: int, max_angle: float, rtol: float
) -> None:
    X = _low_rank(40, N_COMPONENTS, 0.01, seed=12)
    svd = preprocessing.SVD(n_components=n_components, seed=0, track_u=True)
    svd.learn_many(_frame(X[:10]))
    for x in _dicts(X[10:-1]):
        svd.learn_one(x)
    x_last = _dicts(X)[-1]
    V_before, s_before = svd.V.copy(), svd.s.copy()

    svd.update(x_last)
    svd.revert(x_last, idx=-1)

    assert svd.n_seen == 39
    assert _max_angle(svd.V, V_before) < max_angle
    np.testing.assert_allclose(svd.s, s_before, rtol=rtol)


def test_svd_revert_oldest_matches_numpy_on_remaining_samples() -> None:
    rng = np.random.default_rng(13)
    X = rng.normal(size=(30, 4))
    svd = preprocessing.SVD(n_components=4, seed=0, track_u=True)
    svd.learn_many(_frame(X[:8]))
    for x in _dicts(X[8:]):
        svd.learn_one(x)

    for x in _dicts(X[:5]):
        svd.revert(x, idx=0)

    U, S, Vt = np.linalg.svd(X[5:].T, full_matrices=False)
    np.testing.assert_allclose(svd.s, S, rtol=1e-8)
    np.testing.assert_allclose((_left_vectors(svd) * svd.s) @ svd.V.T, X[5:], atol=1e-8)


def test_rolling_svd_matches_sklearn_through_rank_changes() -> None:
    X = np.array(
        [
            [-1.0, 1.0, 0.0, 0.0],
            [-1.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, -1.0, 0.0],
            [-1.0, 1.0, -1.0, 1.0],
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, -1.0],
            [-1.0, 0.0, 1.0, 1.0],
        ]
    )
    rolling = utils.Rolling(preprocessing.SVD, window_size=4, n_components=0, seed=42, track_u=True)
    svd = rolling.obj

    for n_seen, x in enumerate(_dicts(X), start=1):
        rolling.update(x)
        if n_seen < rolling.window_size:
            continue

        window = X[n_seen - rolling.window_size : n_seen]
        reference = TruncatedSVD(n_components=4, random_state=42).fit(window)
        np.testing.assert_allclose(svd.s, reference.singular_values_, atol=1e-12)
        np.testing.assert_allclose((_left_vectors(svd) * svd.s) @ svd.V.T, window, atol=1e-12)
        _assert_orthonormal(_left_vectors(svd))


def test_rolling_window_forgets_old_subspace() -> None:
    rng = np.random.default_rng(14)
    old, new = (np.linalg.qr(rng.normal(size=(N_FEATURES, 2)))[0] for _ in range(2))
    X = np.vstack([rng.normal(size=(150, 2)) @ old.T, rng.normal(size=(150, 2)) @ new.T])
    X += 0.01 * rng.normal(size=X.shape)
    svd = utils.Rolling(preprocessing.SVD, window_size=50, n_components=4, seed=0, track_u=True)

    for x in _dicts(X):
        svd.update(x)

    assert svd.obj.n_seen == 50
    assert _max_angle(svd.obj.V[:, :2], _top_left_singular_vectors(X[-50:], 2)) < 1.0


def test_transform_many_returns_input_backend(frame_backend: FrameBackend) -> None:
    X = _low_rank(30, N_COMPONENTS, 0.1, seed=15)
    data = {f"x{i}": X[:, i].tolist() for i in range(N_FEATURES)}
    reference = preprocessing.SVD(n_components=N_COMPONENTS, seed=0)
    reference.learn_many(pd.DataFrame(data))
    svd = preprocessing.SVD(n_components=N_COMPONENTS, seed=0)
    native = frame_backend.frame(data)

    svd.learn_many(native)
    out = svd.transform_many(native)

    assert type(out) is type(native)
    np.testing.assert_allclose(
        nw.from_native(out, eager_only=True).to_numpy().astype(float),
        reference.transform_many(pd.DataFrame(data)).to_numpy(),
        atol=1e-9,
    )


def test_standardized_stream_with_zero_first_sample_stays_finite() -> None:
    model = preprocessing.StandardScaler() | preprocessing.SVD(n_components=3, seed=0)

    for x, _ in datasets.TrumpApproval():
        model.learn_one(x)
        assert all(np.isfinite(v) for v in model.transform_one(x).values())


@pytest.mark.parametrize("n_components", [2, 3, 5])
def test_svd_samples_in_span_keep_orthonormal_basis(n_components: int) -> None:
    rng = np.random.default_rng(17)
    X = np.vstack([np.tile(rng.normal(size=5), (10, 1)), rng.normal(size=(9, 5))])
    svd = preprocessing.SVD(n_components=n_components, force_orth=False, seed=0)

    for x in X:
        svd.update(x)

    _assert_orthonormal(svd.V)
    expected = np.linalg.svd(X.T, compute_uv=False)[:n_components]
    if n_components == 5:
        np.testing.assert_allclose(svd.s, expected, atol=1e-8)
    else:
        assert svd.s[0] == pytest.approx(expected[0], rel=0.05)


def test_orthogonalize_restores_orthonormal_basis_and_keeps_product() -> None:
    rng = np.random.default_rng(18)
    U = np.linalg.qr(rng.normal(size=(6, 3)))[0]
    U[:, 1] += 1e-3 * U[:, 0]
    S = np.array([3.0, 2.0, 1.0])
    Vt = np.linalg.qr(rng.normal(size=(10, 3)))[0].T
    product = U @ np.diag(S) @ Vt

    U_, S_, Vt_ = _orthogonalize(U.copy(), S.copy(), Vt.copy())

    _assert_orthonormal(U_)
    assert Vt_ is not None
    np.testing.assert_allclose(U_ @ np.diag(S_) @ Vt_, product, atol=1e-12)


def test_svd_update_accepts_batch_with_more_rows_than_features() -> None:
    rng = np.random.default_rng(19)
    X = rng.normal(size=(30, 4))
    svd = preprocessing.SVD(n_components=4, seed=0, track_u=True)
    svd.learn_many(_frame(X[:8]))

    svd.update(X[8:])

    assert svd.n_seen == 30
    np.testing.assert_allclose(svd.s, np.linalg.svd(X.T, compute_uv=False), rtol=1e-8)
    np.testing.assert_allclose((_left_vectors(svd) * svd.s) @ svd.V.T, X, atol=1e-8)


def test_svd_learn_many_respects_initialize() -> None:
    X = _low_rank(20, N_COMPONENTS, 0.0, seed=20)
    svd = preprocessing.SVD(n_components=N_COMPONENTS, initialize=10, seed=0, track_u=True)

    svd.learn_many(_frame(X[:5]))
    assert not svd.s.size
    for x in _dicts(X[5:]):
        svd.learn_one(x)

    assert svd.n_seen == 20
    assert _left_vectors(svd).shape == (20, N_COMPONENTS)
    np.testing.assert_allclose((_left_vectors(svd) * svd.s) @ svd.V.T, X, atol=1e-8)


@pytest.mark.parametrize(
    ("window_size", "n_components", "initialize"),
    [(1, 2, 0), (1, 2, 1), (2, 2, 0), (3, 3, 0), (2, 0, 0), (3, 0, 3)],
)
def test_rolling_window_keeps_every_sample_in_window(
    window_size: int, n_components: int, initialize: int
) -> None:
    X = np.random.default_rng(21).normal(size=(30, 4))
    svd = utils.Rolling(
        preprocessing.SVD,
        window_size=window_size,
        n_components=n_components,
        initialize=initialize,
        seed=0,
        track_u=True,
    )

    for x in _dicts(X):
        svd.update(x)

    assert svd.obj.n_seen == window_size
    assert _left_vectors(svd.obj).shape[0] == window_size
    np.testing.assert_allclose(
        (_left_vectors(svd.obj) * svd.obj.s) @ svd.obj.V.T, X[-window_size:], atol=1e-8
    )


def test_rolling_window_smaller_than_initialize_buffers_the_window() -> None:
    X = np.random.default_rng(22).normal(size=(10, 4))
    svd = utils.Rolling(
        preprocessing.SVD, window_size=3, n_components=2, initialize=5, seed=0, track_u=True
    )

    for x in _dicts(X):
        svd.update(x)

    assert svd.obj.n_seen == 3
    np.testing.assert_array_equal(svd.obj._buffer, X[-3:])


@pytest.mark.parametrize("n_rows", [1, 3])
def test_svd_first_batch_smaller_than_n_components(n_rows: int) -> None:
    X = np.random.default_rng(23).normal(size=(20, 5))
    svd = preprocessing.SVD(n_components=4, seed=0)

    svd.learn_many(_frame(X[:n_rows]))
    for x in _dicts(X[n_rows:]):
        svd.learn_one(x)

    assert svd.V.shape == (5, 4)
    _assert_orthonormal(svd.V)
    assert svd.s[0] == pytest.approx(np.linalg.svd(X.T, compute_uv=False)[0], rel=0.05)


@pytest.mark.parametrize("learn", ["one", "many"])
def test_svd_n_components_greater_than_n_features(learn: str) -> None:
    X = np.random.default_rng(24).normal(size=(20, 4))
    svd = preprocessing.SVD(n_components=6, seed=0)

    if learn == "one":
        for x in _dicts(X):
            svd.learn_one(x)
    else:
        svd.learn_many(_frame(X[:10]))
        svd.learn_many(_frame(X[10:]))

    assert svd.V.shape == (4, 4)
    np.testing.assert_allclose(svd.s, np.linalg.svd(X.T, compute_uv=False), rtol=1e-8)
    assert len(svd.transform_one(_dicts(X)[0])) == 4


def test_svd_revert_one_dimensional_array_reverts_one_sample() -> None:
    X = np.random.default_rng(25).normal(size=(21, 5))
    svd = preprocessing.SVD(n_components=5, seed=0, track_u=True)
    svd.learn_many(_frame(X[:20]))

    svd.update(X[20])
    svd.revert(X[20], idx=-1)

    assert svd.n_seen == 20
    assert _left_vectors(svd).shape == (20, 5)
    np.testing.assert_allclose((_left_vectors(svd) * svd.s) @ svd.V.T, X[:20], atol=1e-8)


def test_learn_one_treats_missing_values_as_zero() -> None:
    X = _low_rank(20, N_COMPONENTS, 0.1, seed=26)
    with_nan = preprocessing.SVD(n_components=N_COMPONENTS, seed=0)
    with_zero = preprocessing.SVD(n_components=N_COMPONENTS, seed=0)

    for i, x in enumerate(_dicts(X)):
        with_nan.learn_one({**x, "x0": float("nan")} if i == 10 else x)
        with_zero.learn_one({**x, "x0": 0.0} if i == 10 else x)

    np.testing.assert_allclose(with_nan.s, with_zero.s)
    assert with_nan.transform_one({**_dicts(X)[0], "x0": None}) == pytest.approx(
        with_zero.transform_one({**_dicts(X)[0], "x0": 0.0})
    )


def test_transform_one_returns_zeros_while_buffering() -> None:
    X = _low_rank(5, N_COMPONENTS, 0.1, seed=27)
    svd = preprocessing.SVD(n_components=N_COMPONENTS, initialize=5, seed=0)

    for x in _dicts(X[:4]):
        svd.learn_one(x)

    assert svd.transform_one(_dicts(X)[0]) == {0: 0.0, 1: 0.0}
    np.testing.assert_array_equal(svd.transform_many(_frame(X)).to_numpy(), np.zeros((5, 2)))


@pytest.mark.parametrize("n_components", [0, N_FEATURES + 2])
def test_transform_width_does_not_change_after_learning(n_components: int) -> None:
    X = _low_rank(20, N_COMPONENTS, 0.1, seed=28)
    svd = preprocessing.SVD(n_components=n_components, seed=0)
    x = _dicts(X)[0]

    before_one = svd.transform_one(x)
    before_many = svd.transform_many(_frame(X))
    for row in _dicts(X):
        svd.learn_one(row)

    assert before_one.keys() == svd.transform_one(x).keys()
    assert list(before_many.columns) == list(svd.transform_many(_frame(X)).columns)


def test_svd_learns_emerging_features_and_zero_fills_missing_ones() -> None:
    rows: list[dict[base.typing.FeatureName, float]] = [
        {},
        {"a": 1.0},
        {"b": 2.0},
        {"c": 3.0},
        {"a": 4.0, "c": 5.0},
        {},
    ]
    svd = preprocessing.SVD(n_components=0, seed=0, track_u=True)
    for x in rows:
        svd.learn_one(x)

    expected = np.array([[x.get(name, 0.0) for name in ("a", "b", "c")] for x in rows]).T
    assert svd.feature_names_in_ == ["a", "b", "c"]
    assert svd.n_seen == len(rows)
    np.testing.assert_allclose((_left_vectors(svd) * svd.s) @ svd.V.T, expected.T, atol=1e-12)
    assert svd.transform_one({"b": 2.0}) == pytest.approx(
        svd.transform_one({"a": 0.0, "b": 2.0, "c": 0.0, "unseen": 9.0})
    )


@pytest.mark.parametrize("frame_backend", ["pandas", "polars", "pyarrow"], indirect=True)
def test_svd_learns_emerging_batch_columns(frame_backend: FrameBackend) -> None:
    svd = preprocessing.SVD(n_components=2, seed=0, track_u=True)
    svd.learn_one({"a": 1.0})
    svd.learn_many(frame_backend.frame({"b": [2.0, 3.0]}))

    assert svd.feature_names_in_ == ["a", "b"]
    expected = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 3.0]])
    np.testing.assert_allclose((_left_vectors(svd) * svd.s) @ svd.V.T, expected.T, atol=1e-12)
    frame_scores = nw.from_native(svd.transform_many(frame_backend.frame({"b": [4.0]})))
    np.testing.assert_allclose(
        frame_scores.to_numpy()[0], list(svd.transform_one({"b": 4.0}).values())
    )


def test_svd_mixed_feature_names_are_order_independent() -> None:
    rows = [{1: 1.0, "1": 0.0, "y": 1.0}, {1: 0.0, "1": 1.0, "y": 3.0}]
    svd = preprocessing.SVD(seed=0)
    shuffled = svd.clone()
    for x in rows:
        svd.learn_one(x)
        shuffled.learn_one(dict(reversed(tuple(x.items()))))

    assert svd.transform_one(rows[0]) == pytest.approx(shuffled.transform_one(rows[0]))


def test_svd_buffered_all_zero_stream() -> None:
    svd = preprocessing.SVD(initialize=3, seed=0)
    for _ in range(3):
        svd.learn_one({"a": 0.0, "b": 0.0, "c": 0.0})

    np.testing.assert_array_equal(svd.s, [0.0, 0.0])
    assert svd.n_seen == 3


def test_svd_revert_to_fewer_rows_than_components() -> None:
    X = np.random.default_rng(42).normal(size=(4, 4))
    svd = preprocessing.SVD(n_components=4, seed=0, track_u=True)
    svd.update(X)
    svd.revert(X[:3])

    assert svd.n_seen == 1
    assert _left_vectors(svd).shape == (1, 1)
    _assert_orthonormal(_left_vectors(svd))
    np.testing.assert_allclose((_left_vectors(svd) * svd.s) @ svd.V.T, X[3:], atol=1e-12)

    svd.revert(X[3])
    svd.update(X)
    np.testing.assert_allclose((_left_vectors(svd) * svd.s) @ svd.V.T, X, atol=1e-12)


def test_svd_new_feature_can_replace_retained_component() -> None:
    svd = preprocessing.SVD(n_components=1, seed=0)
    svd.learn_one({"old": 1.0})
    svd.learn_one({"new": 10.0})

    assert abs(svd.transform_one({"new": 10.0})[0]) == pytest.approx(10.0)
    assert svd.transform_one({"old": 1.0})[0] == pytest.approx(0.0)


def test_svd_exposes_read_only_factors_in_sample_by_feature_order() -> None:
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    svd = preprocessing.SVD(n_components=0, track_u=True)

    assert _left_vectors(svd).shape == (0, 0)
    assert svd.s.shape == (0,)
    assert svd.V.shape == (0, 0)

    svd.update(X)

    assert _left_vectors(svd).shape == (3, 2)
    assert svd.V.shape == (2, 2)
    np.testing.assert_allclose((_left_vectors(svd) * svd.s) @ svd.V.T, X, atol=1e-12)
    for model in (svd, pickle.loads(pickle.dumps(svd))):
        for factor in (_left_vectors(model), model.s, model.V):
            with pytest.raises(ValueError, match="read-only"):
                factor.flat[0] = 0

    svd.revert(X)
    assert _left_vectors(svd).shape == (0, 0)
    assert svd.s.shape == (0,)
    assert svd.V.shape == (2, 0)


def test_svd_feature_names_are_a_snapshot() -> None:
    svd = preprocessing.SVD(n_components=0)
    svd.learn_one({"a": 1.0, "b": 0.0})
    svd.learn_one({"a": 0.0, "b": 2.0})

    expected = svd.transform_one({"a": 1.0})
    svd.feature_names_in_.reverse()

    assert svd.feature_names_in_ == ["a", "b"]
    assert svd.transform_one({"a": 1.0, "b": 0.0}) == pytest.approx(expected)


def test_svd_array_update_fills_nan_without_mutating_input() -> None:
    x = np.array([np.nan, 1.0])
    svd = preprocessing.SVD(n_components=1, seed=0)

    svd.update(x)

    np.testing.assert_allclose(svd.s, [1.0])
    assert np.isnan(x[0])


def test_svd_rejects_invalid_values_before_registering_new_features() -> None:
    svd = preprocessing.SVD(n_components=1)
    svd.learn_one({"a": 1.0})
    with pytest.raises(ValueError, match="infinite"):
        svd.learn_one({"new": np.inf})

    assert svd.feature_names_in_ == ["a"]
    assert svd.n_seen == 1
    np.testing.assert_allclose(svd.s, [1.0])


@pytest.mark.parametrize("name", ["feature", 0, ("feature", "name")])
def test_svd_transform_many_ignores_unknown_nonnumeric_features(
    name: str | int | tuple[str, str],
) -> None:
    svd = preprocessing.SVD(n_components=1)
    svd.learn_one({name: 1.0})

    X = pd.DataFrame({name: [2.0], "tag": ["ignored"]}, index=[42])
    transformed = svd.transform_many(X)

    assert list(transformed.index) == [42]
    np.testing.assert_allclose(transformed.to_numpy(), [[2.0]])
    np.testing.assert_allclose(svd.transform_many(X[["tag"]]).to_numpy(), [[0.0]])


def test_svd_component_sign_stays_stable_on_a_constant_stream() -> None:
    svd = preprocessing.SVD(n_components=1)
    x: dict[base.typing.FeatureName, float] = {"a": 1.0}
    for _ in range(10):
        svd.learn_one(x)
        assert svd.transform_one(x) == pytest.approx({0: 1.0})


@pytest.mark.parametrize("scale", [1e-170, 1e154])
def test_svd_sparse_initialization_handles_different_scales(scale: float) -> None:
    svd = preprocessing.SVD(n_components=1, initialize=3, seed=42)
    svd.update(np.diag(np.array([1.0, 2.0, 3.0]) * scale))

    np.testing.assert_allclose(svd.s, [3.0 * scale], rtol=1e-12, atol=0.0)


def test_rolling_svd_accepts_scalar_arrays() -> None:
    rolling = utils.Rolling(preprocessing.SVD, window_size=2, n_components=1, track_u=True)
    for value in (1.0, 2.0, 3.0):
        rolling.update(np.array(value))

    np.testing.assert_allclose(
        (_left_vectors(rolling.obj) * rolling.obj.s) @ rolling.obj.V.T, [[2.0], [3.0]]
    )


def test_svd_preserves_a_small_independent_feature_at_full_rank() -> None:
    svd = preprocessing.SVD(n_components=0, track_u=True)
    svd.learn_one({"a": 1e16})
    svd.learn_one({"a": 1e16, "b": 1.0})

    np.testing.assert_allclose(svd.s[1], np.sqrt(0.5))
    np.testing.assert_allclose(
        ((_left_vectors(svd) * svd.s) @ svd.V.T)[:, 1], [0.0, 1.0], atol=1e-12
    )


def test_svd_keeps_component_sign_when_rank_grows() -> None:
    svd = preprocessing.SVD(n_components=0, seed=42)
    svd.learn_one({"x": 1.0, "y": 0.0})
    svd.learn_one({"x": 1.0, "y": 0.0})
    x: dict[base.typing.FeatureName, float] = {"x": 1.0, "y": -3.0}
    svd.learn_one(x)
    before = svd.transform_one(x)[0]

    svd.learn_one({"z": 0.01})

    assert svd.transform_one(x)[0] == pytest.approx(before)


def test_svd_warmup_owns_rows_and_zero_fills_new_features() -> None:
    svd = preprocessing.SVD(n_components=0, initialize=3, track_u=True)
    first = np.array([1.0])
    svd.update(first)
    first[0] = 99.0
    svd.learn_one({1: 2.0})
    svd.learn_one({0: 3.0, 1: 4.0})

    np.testing.assert_allclose(
        (_left_vectors(svd) * svd.s) @ svd.V.T, [[1.0, 0.0], [0.0, 2.0], [3.0, 4.0]], atol=1e-12
    )


@pytest.mark.parametrize(("n_components", "n_initial"), [(2, 3), (2, 32), (0, 3), (0, 32)])
def test_svd_tracking_does_not_change_feature_factors(n_components: int, n_initial: int) -> None:
    X = _low_rank(45, 2, 0.1, seed=41)
    projection_only = preprocessing.SVD(n_components=n_components, seed=42)
    tracked = preprocessing.SVD(n_components=n_components, seed=42, track_u=True)

    for model in (projection_only, tracked):
        model.learn_many(_frame(X[:n_initial]))
        for x in _dicts(X[n_initial:]):
            model.learn_one(x)

    assert projection_only.U is None
    assert tracked.U is not None
    assert projection_only.n_seen == tracked.n_seen == len(X)
    np.testing.assert_allclose(projection_only.s, tracked.s, rtol=1e-10)
    np.testing.assert_allclose(projection_only.V, tracked.V, atol=1e-10)
    np.testing.assert_allclose(
        projection_only.transform_many(_frame(X)).to_numpy(),
        tracked.transform_many(_frame(X)).to_numpy(),
        atol=1e-10,
    )


def test_svd_revert_requires_tracking_observations() -> None:
    svd = preprocessing.SVD(initialize=3)
    svd.learn_one({"a": 1.0})
    assert svd.U is None
    assert svd.n_seen == 1

    with pytest.raises(NotImplementedError, match="track_u=True"):
        svd.revert({"a": 1.0})

    svd.learn_one({"a": 2.0})
    svd.learn_one({"a": 3.0})
    assert svd.U is None
    assert svd.n_seen == 3
