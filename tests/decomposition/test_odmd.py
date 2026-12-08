from __future__ import annotations

import typing

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import odeint

from river.base.typing import FeatureName
from river.decomposition import OnlineDMD
from river.utils import Rolling

epsilon = 1e-1


def dyn(x: list[float], t: float) -> list[float]:
    x1, x2 = x
    dxdt = [(1 + epsilon * t) * x2, -(1 + epsilon * t) * x1]
    return dxdt


# integrate from initial condition [1,0]
samples = 101
tspan = np.linspace(0, 10, samples)
dt = 0.1
x0 = [1, 0]
xsol = odeint(dyn, x0, tspan).T
# extract snapshots
X, Y = xsol[:, :-1].T, xsol[:, 1:].T
t = tspan[1:]
n, m = X.shape
A = np.empty((n, m, m))
eigvals = np.empty((n, m), dtype=complex)
for k in range(n):
    A[k, :, :] = np.array([[0, (1 + epsilon * t[k])], [-(1 + epsilon * t[k]), 0]])
    eigvals[k, :] = np.linalg.eigvals(A[k, :, :])


def test_input_types() -> None:
    n_init = round(samples / 2)

    odmd1 = OnlineDMD()

    odmd1.update_many(X[:n_init, :], Y[:n_init, :])
    for x, y in zip(X[n_init:, :], Y[n_init:, :]):
        odmd1.update(x, y)

    X_, Y_ = pd.DataFrame(X), pd.DataFrame(Y)

    odmd2 = OnlineDMD()

    odmd2.learn_many(X_.iloc[:n_init], Y_.iloc[:n_init])
    for x, y in zip(X_.iloc[n_init:].values, Y_.iloc[n_init:].values):
        odmd2.update(x, y)

    assert np.allclose(odmd1.A, odmd2.A)


def test_one_many_close() -> None:
    n_init = round(samples / 2)

    odmd1 = OnlineDMD()
    odmd2 = OnlineDMD()

    odmd1.update_many(X[:n_init, :], Y[:n_init, :])
    odmd2.update_many(X[:n_init, :], Y[:n_init, :])

    eig_o1 = np.log(np.linalg.eigvals(odmd1.A)) / dt
    eig_o2 = np.log(np.linalg.eigvals(odmd2.A)) / dt
    assert np.allclose(eig_o1, eig_o2)

    for x, y in zip(X[n_init:, :], Y[n_init:, :]):
        odmd1.update(x, y)

    odmd2.update_many(X[n_init:, :], Y[n_init:, :])
    eig_o1 = np.log(np.linalg.eigvals(odmd1.A)) / dt
    eig_o2 = np.log(np.linalg.eigvals(odmd2.A)) / dt
    assert np.allclose(eig_o1, eig_o2)


def test_errors_raised() -> None:
    odmd = OnlineDMD()

    with pytest.raises(Exception):
        odmd._update_many(X, Y)

    rodmd = Rolling(OnlineDMD, window_size=1)
    with pytest.raises(Exception):
        for x, y in zip(X, Y):
            rodmd.update(x, y)


def test_allclose_unsupervised_supervised() -> None:
    m_u = OnlineDMD(r=2, w=0.1, initialize=0)
    m_s = OnlineDMD(r=2, w=0.1, initialize=0)

    for x, y in zip(X, Y):
        m_u.update(x)
        m_s.update(x, y)
    m_u.update(Y[-1])
    eig_u, _ = np.log(m_u.eig[0]) / dt
    eig_s, _ = np.log(m_s.eig[0]) / dt

    assert np.allclose(eig_u, eig_s)


# Proctor et al. (2016) "Dynamic Mode Decomposition with Control" suggests that
#  the DMDwC where B is unknown requires a second SVD computation for output
#  space of Y. As the computation and updates of SVDs are expensive, we want to
#  avoid this if possible. This test checks if the SVD of augumented state +
#  control space is at least as close to SVD of original space than the SVD of
#  the output space to the SVD of the original space.
def test_one_svd_is_enough() -> None:
    import numpy as np
    import pandas as pd
    import scipy as sp

    np.random.seed(0)

    n = 101
    freq = 2.0
    tspan = np.linspace(0, 10, n)
    w1 = np.cos(np.pi * freq * tspan)
    w2 = -np.sin(np.pi * freq * tspan)
    w3 = np.sin(2 * np.pi * freq * tspan)
    u_ = np.ones(n)
    u_[tspan > 5] *= 2
    w1[tspan > 5] *= 2
    w2[tspan > 5] *= 2
    w3[tspan > 5] *= 2
    df = pd.DataFrame({"w1": w1[:-1], "w2": w2[:-1], "w3": w3[:-1]})
    X, Y = df.iloc[:-1], df.shift(-1).iloc[:-1]
    U = pd.DataFrame({"u": u_[:-2]})
    X_ = X.copy()
    X_["u"] = U

    u_orig, s_orig, _ = sp.sparse.linalg.svds(
        X.values.T, k=2, v0=np.ones(3), return_singular_vectors="u"
    )
    u_aug, s_aug, _ = sp.sparse.linalg.svds(
        X_.values.T, k=3, v0=np.ones(4), return_singular_vectors="u"
    )
    u_out, s_out, _ = sp.sparse.linalg.svds(
        Y.values.T, k=2, v0=np.ones(3), return_singular_vectors="u"
    )

    # `sp.sparse.linalg.svds` uses ARPACK and returns singular vectors with an
    # arbitrary sign (and ARPACK's own random initial vector is not controlled
    # by `np.random.seed`). To compare across three independent SVD calls, we
    # align column signs to `u_orig` before computing distances.
    def _align_sign(u_ref: np.ndarray, u: np.ndarray) -> np.ndarray:
        k = min(u_ref.shape[1], u.shape[1])
        out = u.copy()
        for j in range(k):
            if np.dot(u_ref[:, j], u[: u_ref.shape[0], j]) < 0:
                out[:, j] *= -1
        return out

    u_aug_aligned = _align_sign(u_orig, u_aug)
    u_out_aligned = _align_sign(u_orig, u_out)

    assert (np.abs(u_orig - u_aug_aligned[:3, :2]) <= np.abs(u_orig - u_out_aligned)).all()
    assert (np.abs(s_orig - s_aug[:2]) <= np.abs(s_orig - s_out)).all()


def test_truncated_svd_path() -> None:
    """Test _truncate_w_svd path (r < m) with truncated DMD."""
    odmd = OnlineDMD(r=1, w=1.0, initialize=10)
    for x, y in zip(X, Y):
        odmd.update(x, y)
    assert odmd.A.shape == (1, 1)
    assert odmd.modes.shape == (2, 1)
    # Verify predict works in truncated mode
    pred = odmd.predict_one({"x1": X[-1, 0], "x2": X[-1, 1]})
    assert len(pred) == 2
    # Verify predict_horizon works in truncated mode
    horizon = odmd.predict_horizon({"x1": X[-1, 0], "x2": X[-1, 1]}, 5)
    assert horizon.shape == (5, 2)


def test_exponential_weighting_revert() -> None:
    """Test _update_a_p with exponential weighting in revert."""
    odmd = Rolling(OnlineDMD, window_size=10, w=0.95, exponential_weighting=True)
    for x, y in zip(X, Y):
        odmd.update(x, y)
    assert np.isfinite(odmd.obj.A).all()
    np.testing.assert_allclose(odmd.obj.A, _weighted_lstsq(X[-10:], Y[-10:], 0.95), atol=1e-10)


def test_update_many_rank_check() -> None:
    """Test update_many rank check ValueError (X with rank < r)."""
    odmd = OnlineDMD(r=2, w=1.0, initialize=0)
    # Create data with rank 1 (all rows identical)
    X_rank1 = np.ones((5, 2))
    Y_rank1 = np.ones((5, 2))
    with pytest.raises(ValueError, match="Failed rank"):
        odmd.update_many(X_rank1, Y_rank1)


def test_forecast_uninitialized() -> None:
    """Test forecast when SVD not initialized returns zeros."""
    odmd = OnlineDMD(r=1, w=1.0, initialize=0)
    odmd._x_last = np.array([1.0, 0.0])
    result = odmd.forecast(3)
    np.testing.assert_array_equal(result, np.zeros((3, 2)))


def test_forecast_after_learning() -> None:
    """Test forecast after unsupervised learning."""
    odmd = OnlineDMD(r=2, w=1.0, initialize=0)
    for x, y in zip(X, Y):
        odmd.update(x)
    result = odmd.forecast(3)
    assert len(result) == 3
    assert np.isfinite(result).all()


def test_transform_one_before_learning() -> None:
    """Test transform_one before learning returns zeros."""
    odmd = OnlineDMD(r=2, w=1.0, initialize=0)
    result = odmd.transform_one({"x1": 1.0, "x2": 0.0})
    assert all(v == 0.0 for v in result.values())


def test_transform_one_after_learning() -> None:
    """Test transform_one after learning projects via modes."""
    odmd = OnlineDMD(r=2, w=1.0, initialize=0)
    for x, y in zip(X, Y):
        odmd.update(x, y)
    result = odmd.transform_one({"x1": X[-1, 0], "x2": X[-1, 1]})
    assert len(result) == 2


def test_transform_many() -> None:
    """Test transform_many reconstructs via modes (numpy and DataFrame)."""
    odmd = OnlineDMD(r=2, w=1.0, initialize=0)
    for x, y in zip(X, Y):
        odmd.update(x, y)
    # numpy input
    result = odmd.transform_many(pd.DataFrame(X[:5]))
    assert result.shape == (5, 2)
    # DataFrame input
    X_df = pd.DataFrame(X[:5], columns=["x1", "x2"])
    result_df = odmd.transform_many(X_df)
    assert isinstance(result_df, pd.DataFrame)
    assert result_df.shape == (5, 2)


def test_transform_many_truncated() -> None:
    """Test transform_many with r < m (via _svd._U)."""
    m = 6
    np.random.seed(0)
    X_hi = np.random.randn(100, m)
    Y_hi = np.random.randn(100, m)
    odmd = OnlineDMD(r=2, w=1.0, initialize=0)
    odmd.update_many(X_hi[:50], Y_hi[:50])
    assert odmd.r < odmd.m
    result = odmd.transform_many(pd.DataFrame(X_hi[50:55]))
    assert result.shape == (5, m)
    result_df = odmd.transform_many(pd.DataFrame(X_hi[50:55]))
    assert result_df.shape == (5, m)


def test_modes_truncated() -> None:
    """Test modes property for r < m."""
    odmd = OnlineDMD(r=1, w=1.0, initialize=10)
    for x, y in zip(X, Y):
        odmd.update(x, y)
    assert odmd.modes.shape == (2, 1)


def test_xi_property() -> None:
    """Test xi property (amplitudes via scipy.optimize.minimize)."""
    odmd = OnlineDMD(r=2, w=1.0, initialize=0)
    for x, y in zip(X, Y):
        odmd.update(x, y)
    xi = odmd.xi
    assert xi.shape == (2,)
    assert np.isfinite(xi).all()


def test_a_allclose_with_eig_rtol() -> None:
    """Test a_allclose with eig_rtol."""
    odmd = OnlineDMD(r=2, w=1.0, eig_rtol=0.1, initialize=0)
    for x, y in zip(X, Y):
        odmd.update(x, y)
    assert isinstance(odmd.a_allclose, bool)
    # Without eig_rtol, always False
    odmd2 = OnlineDMD(r=2, w=1.0, initialize=0)
    for x, y in zip(X, Y):
        odmd2.update(x, y)
    assert odmd2.a_allclose is False


def test_eig_sorting() -> None:
    """Test eig property sorting branch."""
    odmd = OnlineDMD(r=2, w=1.0, initialize=0)
    for x, y in zip(X, Y):
        odmd.update(x, y)
    eig_vals, eig_vecs = odmd.eig
    assert eig_vals.shape == (2,)
    assert eig_vecs.shape == (2, 2)


def test_unsupervised_revert() -> None:
    """Test unsupervised revert path (y=None) via Rolling."""
    odmd = Rolling(OnlineDMD, window_size=10, r=2, w=1.0)
    for x in X:
        odmd.update(x)
    assert np.isfinite(odmd.obj.A).all()
    np.testing.assert_allclose(odmd.obj.A, _weighted_lstsq(X[-11:-1], X[-10:]), atol=1e-10)


def test_update_many_unsupervised_dataframe() -> None:
    """Test update_many with Y=None using DataFrame."""
    odmd = OnlineDMD(r=2, w=1.0, initialize=0)
    df = pd.DataFrame(X, columns=["x1", "x2"])
    odmd.learn_many(df)
    assert np.isfinite(odmd.A).all()


def test_update_many_incremental() -> None:
    """Test _update_many path when already initialized."""
    odmd = OnlineDMD(r=2, w=1.0, initialize=0)
    # First batch initializes
    odmd.update_many(X[:50], Y[:50])
    # Second batch updates incrementally
    odmd.update_many(X[50:], Y[50:])
    assert np.isfinite(odmd.A).all()


def test_update_many_exponential_weighting() -> None:
    """Test _update_many with exponential weighting."""
    odmd = OnlineDMD(r=2, w=0.95, exponential_weighting=True, initialize=0)
    odmd.update_many(X[:50], Y[:50])
    odmd.update_many(X[50:], Y[50:])
    assert np.isfinite(odmd.A).all()
    np.testing.assert_allclose(odmd.A, _weighted_lstsq(X, Y, 0.95), atol=1e-10)


def test_truncated_revert_via_rolling() -> None:
    """Test r < m revert path (_truncate_w_svd with revert)."""
    odmd = Rolling(OnlineDMD, window_size=20, r=1, w=1.0, initialize=10)
    with pytest.raises(NotImplementedError, match="truncated"):
        for x, y in zip(X, Y):
            odmd.update(x, y)


def test_update_many_truncated() -> None:
    """Test r < m path with incremental individual updates after init."""
    odmd = OnlineDMD(r=1, w=1.0, initialize=10)
    for x, y in zip(X[:50], Y[:50]):
        odmd.update(x, y)
    assert odmd.A.shape == (1, 1)
    assert np.isfinite(odmd.A).all()
    # Verify _truncate_w_svd update path was exercised
    assert odmd.r < odmd.m


def test_update_many_dataframe_inputs() -> None:
    """Test _update_many with DataFrame inputs for X and Y."""
    odmd = OnlineDMD(r=2, w=1.0, initialize=0)
    X_df = pd.DataFrame(X[:50], columns=["x1", "x2"])
    Y_df = pd.DataFrame(Y[:50], columns=["x1", "x2"])
    odmd.learn_many(X_df, Y_df)
    # Incremental with DataFrames triggers _update_many DataFrame branch
    X_df2 = pd.DataFrame(X[50:60], columns=["x1", "x2"])
    Y_df2 = pd.DataFrame(Y[50:60], columns=["x1", "x2"])
    odmd.learn_many(X_df2, Y_df2)
    assert np.isfinite(odmd.A).all()


def test_forecast_truncated_initialized() -> None:
    """Test forecast with r < m when SVD is initialized."""
    odmd = OnlineDMD(r=1, w=1.0, initialize=10)
    for x, y in zip(X[:50], Y[:50]):
        odmd.update(x)
    result = odmd.forecast(3)
    assert len(result) == 3
    assert np.isfinite(result).all()


def test_transform_one_with_modes() -> None:
    """Test transform_one after learning (exercises x_arr @ self.modes).

    Uses r=0 (auto-detected) so _svd is never created, allowing line 866.
    """
    odmd = OnlineDMD(r=0, w=1.0, initialize=0)
    for x, y in zip(X[:50], Y[:50]):
        odmd.update(x, y)
    assert not hasattr(odmd, "_svd")
    result = odmd.transform_one({"x1": X[0, 0], "x2": X[0, 1]})
    # Result should use modes projection
    assert len(result) == 2
    assert all(np.isfinite(v) for v in result.values())


def test_update_many_incremental_y_trimming() -> None:
    """Test update_many incremental path that trims _Y buffer.

    After initial learn_many sets n_seen=50 and _Y has 50 rows, a second
    learn_many with 60 rows would make _Y grow to 110 while n_seen becomes
    110, then the > branch trims it back.
    """
    odmd = OnlineDMD(r=2, w=1.0, initialize=0)
    odmd.update_many(X[:50], Y[:50])
    # Feed a large second batch so _Y grows beyond n_seen after vstack,
    # then the trim branch fires.
    odmd.update_many(X[:90], Y[:90])
    assert not hasattr(odmd, "_Y")
    assert np.isfinite(odmd.A).all()


def test_update_many_truncated_r_less_m() -> None:
    """Test _update_many with r < m triggers SVD truncation in the batch path."""
    m = 6
    np.random.seed(0)
    X_hi = np.random.randn(100, m)
    Y_hi = np.random.randn(100, m)
    odmd = OnlineDMD(r=2, w=1.0, initialize=0)
    odmd.update_many(X_hi[:50], Y_hi[:50])
    assert odmd.r < odmd.m
    # Single-row _update_many triggers r < m branch in _update_many
    odmd._update_many(X_hi[50:51], Y_hi[50:51])
    assert np.isfinite(odmd.A).all()


def test_transform_many_uninitialized_numpy() -> None:
    """Test transform_many returns copy when model uninitialized (numpy)."""
    odmd = OnlineDMD(r=2, w=1.0, initialize=10)
    # Feed one sample so _svd exists but _U doesn't
    odmd.update(X[0], Y[0])
    X_test = pd.DataFrame(np.random.randn(3, 2))
    result = odmd.transform_many(X_test)
    assert np.array_equal(result.to_numpy(), np.zeros((3, 2)))


def test_transform_many_uninitialized_dataframe() -> None:
    """Test transform_many returns copy when model uninitialized (DataFrame)."""
    odmd = OnlineDMD(r=2, w=1.0, initialize=10)
    odmd.update(X[0], Y[0])
    X_test = pd.DataFrame(np.random.randn(3, 2), columns=["a", "b"])
    result = odmd.transform_many(X_test)
    assert isinstance(result, pd.DataFrame)
    assert result.shape == X_test.shape


HANKEL_DT = 0.05


def _hankel(freqs: list[float], n: int, m: int, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n + m) * HANKEL_DT
    signal = sum(np.sin(2 * np.pi * f * t + i) for i, f in enumerate(freqs))
    H = np.lib.stride_tricks.sliding_window_view(signal, m)[:n]
    return H + noise * rng.normal(size=H.shape)


def _named(values: typing.Iterable[float]) -> dict[FeatureName, typing.Any]:
    return {f"x{i}": v for i, v in enumerate(values)}


def test_update_many_without_y_pairs_consecutive_rows() -> None:
    H = _hankel([0.5, 1.3], 100, 4)
    unsupervised = OnlineDMD()
    supervised = OnlineDMD()

    unsupervised.update_many(H)
    supervised.update_many(H[:-1], H[1:])

    np.testing.assert_allclose(unsupervised.A, supervised.A)


def _frequencies(model) -> np.ndarray:
    return np.sort(np.abs(np.angle(model.eig[0])) / (2 * np.pi * HANKEL_DT))


@pytest.mark.parametrize(
    "params, m",
    [
        pytest.param({}, 4, id="exact"),
        pytest.param({"r": 4}, 8, id="truncated"),
    ],
)
def test_learn_one_recovers_frequencies(params: dict, m: int) -> None:
    model = OnlineDMD(**params)

    for h in _hankel([0.5, 1.3], 400, m):
        model.learn_one(dict(enumerate(h)))

    np.testing.assert_allclose(_frequencies(model), [0.5, 0.5, 1.3, 1.3], atol=1e-2)
    assert np.isfinite(model.A).all()


def test_learn_many_truncated_recovers_frequencies_and_transforms() -> None:
    H = pd.DataFrame(_hankel([0.5, 1.3], 400, 8, noise=1e-3))
    model = OnlineDMD(r=4)

    for i in range(0, 400, 50):
        model.learn_many(H.iloc[i : i + 50])

    out = model.transform_many(H.iloc[-5:])
    np.testing.assert_allclose(_frequencies(model), [0.5, 0.5, 1.3, 1.3], atol=1e-2)
    for (_, row), (_, x) in zip(out.iterrows(), H.iloc[-5:].iterrows()):
        one = model.transform_one(x.to_dict())
        np.testing.assert_allclose(row.to_numpy(), [one[k] for k in H.columns])


def test_learn_one_constant_input_does_not_raise() -> None:
    x: dict[FeatureName, typing.Any] = {"a": 1.0, "b": 2.0, "c": 3.0}
    model = OnlineDMD()

    for _ in range(100):
        model.learn_one(x)

    assert np.isfinite(model.A).all()
    assert model.predict_one(x) == pytest.approx(x)


def test_learn_one_piecewise_constant_input_stays_finite() -> None:
    rng = np.random.default_rng(0)
    model = OnlineDMD()

    for level in rng.normal(size=(5, 4)):
        for _ in range(30):
            model.learn_one(dict(enumerate(level)))

    assert np.isfinite(model.A).all()
    assert all(np.isfinite(v) for v in model.transform_one(dict(enumerate(level))).values())


def test_missing_features_count_as_zero_and_new_features_are_ignored() -> None:
    model = OnlineDMD()
    for h in _hankel([0.5, 1.3], 100, 4):
        model.learn_one(_named(h))
    x = _named(_hankel([0.5, 1.3], 1, 4)[0])

    missing: dict[FeatureName, typing.Any] = {k: v for k, v in x.items() if k != "x0"}

    assert model.predict_one(missing) == pytest.approx(model.predict_one({**x, "x0": 0.0}))
    assert model.predict_one({**x, "unseen": 1.0}) == pytest.approx(model.predict_one(x))
    assert set(model.predict_one(missing)) == set(x)


def test_feature_order_does_not_change_predictions() -> None:
    H = _hankel([0.5, 1.3], 100, 4)
    reference = OnlineDMD()
    shuffled = OnlineDMD()

    for h in H:
        x = _named(h)
        reference.learn_one(x)
        shuffled.learn_one(dict(reversed(list(x.items()))))

    x = _named(H[0])
    assert reference.predict_one(x) == pytest.approx(shuffled.predict_one(x))


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: OnlineDMD(w=0.9), id="forgetting"),
        pytest.param(lambda: Rolling(OnlineDMD, window_size=50), id="rolling"),
    ],
)
def test_window_and_forgetting_track_new_dynamics(make) -> None:
    H = np.vstack([_hankel([0.5], 300, 2), _hankel([1.0], 300, 2)])
    model = make()
    static = OnlineDMD()

    for h in H:
        model.update(dict(enumerate(h)))
        static.update(dict(enumerate(h)))

    np.testing.assert_allclose(_frequencies(model), [1.0, 1.0], atol=1e-3)
    assert np.abs(_frequencies(static) - 1.0).max() > 0.1


def test_rolling_truncated_tracks_new_dynamics() -> None:
    H = np.vstack(
        [_hankel([0.5, 1.3], 300, 8, 0.01, seed=0), _hankel([0.8, 1.9], 300, 8, 0.01, seed=1)]
    )
    model = Rolling(OnlineDMD, window_size=100, r=4)

    with pytest.raises(NotImplementedError, match="truncated"):
        for h in H:
            model.update(dict(enumerate(h)))


def test_truncated_initialize_zero_waits_for_svd_basis() -> None:
    H = _hankel([0.5, 1.3], 400, 8)
    model = OnlineDMD(r=4, initialize=0)

    model.learn_one(dict(enumerate(H[0])))
    assert model.predict_one(dict(enumerate(H[1]))) == dict.fromkeys(range(8), 0.0)

    for h in H[1:]:
        model.learn_one(dict(enumerate(h)))

    np.testing.assert_allclose(_frequencies(model), [0.5, 0.5, 1.3, 1.3], atol=1e-2)


def test_rolling_truncated_initialize_zero_raises_once_it_reverts() -> None:
    H = _hankel([0.5, 1.3], 400, 8)
    model = Rolling(OnlineDMD, window_size=100, r=4, initialize=0)

    with pytest.raises(NotImplementedError, match="truncated"):
        for h in H:
            model.update(dict(enumerate(h)))


def test_truncated_rank_deficient_initial_snapshots_do_not_raise() -> None:
    x: dict[FeatureName, typing.Any] = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}
    model = OnlineDMD(r=2)

    for _ in range(50):
        model.learn_one(x)

    assert np.isfinite(model.A).all()
    assert model.predict_one(x) == pytest.approx(x)


def _subspace_system(n: int, m: int, r: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(rng.normal(size=(m, r)))[0]
    S = np.linalg.qr(rng.normal(size=(r, r)))[0]
    A_r = S @ np.diag([0.95, 0.9, 0.8, 0.5, 0.3, 0.2][:r]) @ S.T
    Z = np.zeros((n + 1, r))
    Z[0] = rng.normal(size=r)
    for t in range(n):
        Z[t + 1] = A_r @ Z[t] + 0.3 * rng.normal(size=r)
    return Z[:-1] @ Q.T, Z[1:] @ Q.T


def _weighted_lstsq(X: np.ndarray, Y: np.ndarray, w: float = 1.0) -> np.ndarray:
    s = np.sqrt(w ** np.arange(len(X) - 1, -1, -1))[:, None]
    return np.linalg.lstsq(s * X, s * Y, rcond=None)[0].T


SYSTEMS = [pytest.param(4, 0, id="full"), pytest.param(6, 3, id="truncated")]


@pytest.mark.parametrize("w", [1.0, 0.9])
@pytest.mark.parametrize("m, r", SYSTEMS)
def test_learn_one_matches_weighted_least_squares(m: int, r: int, w: float) -> None:
    X, Y = _subspace_system(300, m, r or m)
    model = OnlineDMD(r=r, w=w, exponential_weighting=True, seed=0)

    for x, y in zip(X, Y):
        model.learn_one(dict(enumerate(x)), dict(enumerate(y)))

    np.testing.assert_allclose(model._reconstruct_a(), _weighted_lstsq(X, Y, w), atol=1e-8)


@pytest.mark.parametrize("exponential_weighting", [False, True])
@pytest.mark.parametrize("w", [1.0, 0.9])
@pytest.mark.parametrize("m, r", SYSTEMS)
def test_update_many_chunks_match_learn_one(
    m: int, r: int, w: float, exponential_weighting: bool
) -> None:
    X, Y = _subspace_system(300, m, r or m)
    params: dict[str, typing.Any] = dict(
        r=r, w=w, initialize=10, exponential_weighting=exponential_weighting, seed=0
    )
    one, many = OnlineDMD(**params), OnlineDMD(**params)

    for x, y in zip(X, Y):
        one.update(x, y)
    many.update_many(X[:10], Y[:10])
    for i in range(10, len(X), 20):
        many.update_many(X[i : i + 20], Y[i : i + 20])

    assert many.n_seen == one.n_seen
    np.testing.assert_allclose(many._reconstruct_a(), one._reconstruct_a(), atol=1e-8)


def test_learn_many_without_y_chunks_match_learn_one() -> None:
    X, Y = _subspace_system(200, 4, 4)
    df = pd.DataFrame(np.vstack([X, Y[-1:]]))
    one, many = OnlineDMD(initialize=10), OnlineDMD(initialize=10)

    for _, row in df.iterrows():
        one.learn_one(row.to_dict())
    many.learn_many(df.iloc[:11])
    for i in range(11, len(df), 20):
        many.learn_many(df.iloc[i : i + 20])

    assert many.n_seen == one.n_seen == len(X)
    np.testing.assert_allclose(many.A, _weighted_lstsq(X, Y), atol=1e-8)
    np.testing.assert_allclose(many.A, one.A, atol=1e-8)


@pytest.mark.parametrize("w", [1.0, 0.9])
def test_rolling_matches_window_least_squares(w: float) -> None:
    X, Y = _subspace_system(200, 4, 4)
    window = 30
    model = Rolling(OnlineDMD, window_size=window, w=w, exponential_weighting=True)

    for t, (x, y) in enumerate(zip(X, Y)):
        model.update(x, y)
        if t >= window:
            ref = _weighted_lstsq(X[t - window + 1 : t + 1], Y[t - window + 1 : t + 1], w)
            np.testing.assert_allclose(model.obj.A, ref, atol=1e-6)


@pytest.mark.parametrize("w", [1.0, 0.9])
def test_rolling_without_y_matches_window_least_squares(w: float) -> None:
    X, Y = _subspace_system(200, 4, 4)
    Z = np.vstack([X, Y[-1:]])
    window = 30
    model = Rolling(OnlineDMD, window_size=window, w=w, exponential_weighting=True)

    for t, z in enumerate(Z):
        model.update(z)
        if t > window:
            ref = _weighted_lstsq(Z[t - window : t], Z[t - window + 1 : t + 1], w)
            np.testing.assert_allclose(model.obj.A, ref, atol=1e-6)


def test_rolling_forgetting_requires_exponential_weighting() -> None:
    model = Rolling(OnlineDMD, window_size=10, w=0.9)

    with pytest.raises(ValueError, match="exponential_weighting"):
        for x, y in zip(X, Y):
            model.update(x, y)


@pytest.mark.parametrize("supervised", [True, False])
def test_rolling_truncated_is_not_implemented(supervised: bool) -> None:
    X_hi, Y_hi = _subspace_system(60, 6, 3)
    model = Rolling(OnlineDMD, window_size=20, r=3, seed=0)

    with pytest.raises(NotImplementedError, match="truncated"):
        for x, y in zip(X_hi, Y_hi):
            model.update(x, y) if supervised else model.update(x)


def _rotation(n: int = 200, theta: float = 0.3) -> np.ndarray:
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    Z = [np.array([1.0, 0.5])]
    for _ in range(n):
        Z.append(R @ Z[-1])
    return np.array(Z)


def test_xi_reconstructs_first_snapshot_and_trajectory() -> None:
    Z = _rotation()
    model = OnlineDMD(initialize=2)
    for z in Z:
        model.learn_one(dict(enumerate(z)))

    Lambda, _ = model.eig
    for t in (0, 1, 50):
        np.testing.assert_allclose((model.modes @ (Lambda**t * model.xi)).real, Z[t], atol=1e-8)


def test_xi_truncated_projects_first_snapshot() -> None:
    X_hi, Y_hi = _subspace_system(100, 6, 3)
    model = OnlineDMD(r=3, seed=0)
    for x, y in zip(X_hi, Y_hi):
        model.learn_one(dict(enumerate(x)), dict(enumerate(y)))

    U_ = model._svd._U
    assert model.xi.shape == (3,)
    np.testing.assert_allclose((model.modes @ model.xi).real, U_ @ U_.T @ X_hi[0], atol=1e-8)


def test_transform_full_rank_reconstructs_input() -> None:
    Z = _rotation()
    model = OnlineDMD(initialize=2)
    for z in Z:
        model.learn_one(dict(enumerate(z)))
    x: dict[FeatureName, typing.Any] = {0: 0.3, 1: -1.2}

    np.testing.assert_allclose(list(model.transform_one(x).values()), list(x.values()), atol=1e-8)
    out = model.transform_many(pd.DataFrame(Z[:5]))
    np.testing.assert_allclose(out.to_numpy(), Z[:5], atol=1e-8)


def test_transform_truncated_projects_on_svd_basis() -> None:
    rng = np.random.default_rng(0)
    data = rng.normal(size=(200, 6))
    model = OnlineDMD(r=3, seed=0)
    for x, y in zip(data[:-1], data[1:]):
        model.learn_one(dict(enumerate(x)), dict(enumerate(y)))
    U_ = model._svd._U
    x = data[-1]

    expected = U_ @ U_.T @ x
    np.testing.assert_allclose(list(model.transform_one(dict(enumerate(x))).values()), expected)
    out = model.transform_many(pd.DataFrame(data[-5:]))
    np.testing.assert_allclose(out.to_numpy(), data[-5:] @ U_ @ U_.T)


def test_eig_rtol_recomputes_after_basis_rotation() -> None:
    X_hi, Y_hi = _subspace_system(200, 6, 6)
    cached = OnlineDMD(r=3, eig_rtol=0.5, seed=0)
    fresh = OnlineDMD(r=3, seed=0)

    for x, y in zip(X_hi, Y_hi):
        cached.learn_one(dict(enumerate(x)), dict(enumerate(y)))
        fresh.learn_one(dict(enumerate(x)), dict(enumerate(y)))
        if cached._has_basis:
            cached.eig

    np.testing.assert_allclose(cached.eig[0], fresh.eig[0])
    np.testing.assert_allclose(np.abs(cached.modes), np.abs(fresh.modes), atol=1e-10)


def test_learn_one_keeps_constant_memory() -> None:
    model = OnlineDMD()
    for z in _rotation(50):
        model.learn_one(dict(enumerate(z)))

    assert not hasattr(model, "_Y")


@pytest.mark.parametrize(
    "supervised, size", [pytest.param(True, 10, id="xy"), pytest.param(False, 11, id="x")]
)
def test_revert_before_initialization_names_window_size(supervised: bool, size: int) -> None:
    model = OnlineDMD(initialize=10)
    x: dict[FeatureName, typing.Any] = {"a": 1.0, "b": 0.0}
    model.learn_one(x, x)

    with pytest.raises(RuntimeError, match=f"increased to {size}\\."):
        model.revert(x, x) if supervised else model.revert(x)


def test_truncation_error_truncated_matches_least_squares() -> None:
    X_hi, Y_hi = _subspace_system(200, 6, 3)
    model = OnlineDMD(r=3, seed=0)
    for x, y in zip(X_hi, Y_hi):
        model.learn_one(dict(enumerate(x)), dict(enumerate(y)))

    A_ref = _weighted_lstsq(X_hi, Y_hi)
    expected = np.linalg.norm(Y_hi - X_hi @ A_ref.T) / np.linalg.norm(Y_hi)
    assert model.truncation_error(X_hi, Y_hi) == pytest.approx(expected)


def test_r_larger_than_n_features_keeps_all_modes() -> None:
    X_, Y_ = _subspace_system(100, 3, 3)
    model = OnlineDMD(r=5)
    for x, y in zip(X_, Y_):
        model.learn_one(dict(enumerate(x)), dict(enumerate(y)))

    np.testing.assert_allclose(model.A, _weighted_lstsq(X_, Y_), atol=1e-8)


def test_nan_in_dict_counts_as_zero() -> None:
    X_, Y_ = _subspace_system(50, 3, 3)
    with_nan, with_zero = OnlineDMD(), OnlineDMD()

    for t, (x, y) in enumerate(zip(X_, Y_)):
        xn: dict[FeatureName, typing.Any] = dict(enumerate(x))
        xz: dict[FeatureName, typing.Any] = dict(enumerate(x))
        if t == 20:
            xn[0], xz[0] = float("nan"), 0.0
        with_nan.learn_one(xn, dict(enumerate(y)))
        with_zero.learn_one(xz, dict(enumerate(y)))

    np.testing.assert_array_equal(with_nan.A, with_zero.A)


def test_before_learning_outputs_are_zeros() -> None:
    model = OnlineDMD(r=1)
    x: dict[FeatureName, typing.Any] = {"a": 1.0, "b": 2.0}

    assert model.predict_one(x) == {"a": 0.0, "b": 0.0}
    assert model.transform_one(x) == {"a": 0.0, "b": 0.0}
    out = model.transform_many(pd.DataFrame([x, x]))
    assert list(out.columns) == ["a", "b"]
    np.testing.assert_array_equal(out.to_numpy(), np.zeros((2, 2)))
    np.testing.assert_array_equal(model.predict_horizon(x, 3), np.zeros((3, 2)))
    np.testing.assert_array_equal(model.forecast(3), np.zeros((3, 0)))
    model.learn_one(x)
    np.testing.assert_array_equal(model.forecast(3), np.zeros((3, 2)))


def test_forecast_returns_full_state() -> None:
    model = OnlineDMD(initialize=2)
    Z = _rotation(20)
    for z in Z:
        model.learn_one(dict(enumerate(z)))

    np.testing.assert_allclose(model.forecast(3), model.predict_horizon(Z[-1], 3))
    np.testing.assert_allclose(model.forecast(3), _rotation(23)[21:], atol=1e-8)


def test_learn_many_single_row_then_rest_matches_one_batch() -> None:
    X_, Y_ = _subspace_system(50, 3, 3)
    df = pd.DataFrame(np.vstack([X_, Y_[-1:]]))
    split, whole = OnlineDMD(), OnlineDMD()

    split.learn_many(df.iloc[:1])
    split.learn_many(df.iloc[1:])
    whole.learn_many(df)

    assert split.n_seen == whole.n_seen == 50
    np.testing.assert_allclose(split.A, whole.A)
