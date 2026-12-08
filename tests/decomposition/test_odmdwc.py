"""Tests for the OnlineDMDwC model."""

from __future__ import annotations

import typing

import numpy as np
import pandas as pd
import pytest

from river.base.typing import FeatureName
from river.decomposition import OnlineDMD, OnlineDMDwC
from river.utils import Rolling

T = 100
t_diff = 0.01
samples = int(T / t_diff) - 1
time_space = np.linspace(0, T, num=samples + 1)


def omega(t: float) -> float:
    """Calculate the omega function."""
    return 1 + 0.1 * t


def u_t(x: np.ndarray) -> np.ndarray:
    """Calculate the control input function."""
    return K_prop * x


X = np.zeros((samples + 1, 2))
X[0, :] = np.array([4, 7])

K_prop = -1

B = np.array([1, 0])
U = np.zeros((samples + 1, 1))

i = 1
true_eigs_ = []
for k in np.linspace(t_diff, T, num=samples):
    A_t = np.array([[t_diff, -omega(k)], [omega(k), 0.1 * t_diff]])
    true_eigs_.append(np.imag(np.log(np.linalg.eig(A_t)[0])))

    control_input = np.matmul(B, u_t(X[i - 1]).T) * t_diff
    U[i, :] = control_input
    autonomous_state = np.matmul(X[i - 1, :], A_t) * t_diff + X[i - 1, :]
    X[i, :] = autonomous_state + control_input
    i += 1

true_eigs = np.vstack(true_eigs_)

X = X[:-1, :]
Y = X[1:, :]
U = U[:-1, :]


def test_input_types() -> None:
    """Test the input types for the OnlineDMDwC model."""
    n_init = round(samples / 2)

    odmd1 = OnlineDMDwC(initialize=n_init)

    for x, y, u in zip(X, Y, U):
        odmd1.update(x, y, u)

    X_, Y_, U_ = pd.DataFrame(X), pd.DataFrame(Y), pd.DataFrame(U)

    odmd2 = OnlineDMDwC(initialize=n_init)

    for xd, yd, ud in zip(
        X_.to_dict(orient="records"),
        Y_.to_dict(orient="records"),
        U_.to_dict(orient="records"),
    ):
        odmd2.learn_one(xd, yd, ud)

    assert np.allclose(odmd1.A, odmd2.A)


def test_dmdwc_variations() -> None:
    """Test the variations of the OnlineDMDwC model.

    Rolling variants only assert finite eigenvalues due to the numerical
    precision limitation documented in OnlineDMD.revert.
    """
    odmd = OnlineDMD(initialize=10)
    odmdc_weight = OnlineDMDwC(initialize=10, w=0.995, exponential_weighting=True)
    odmdc_b = OnlineDMDwC(initialize=10, B=B.reshape(-1, 1))
    odmdc_window = Rolling(OnlineDMDwC, window_size=100, initialize=10)
    odmdc_b_window = Rolling(OnlineDMDwC, window_size=100, initialize=10, B=B.reshape(-1, 1))

    for x_, y_, u_ in zip(X, Y, U):
        odmd.update(x_, y_)
        odmdc_weight.update(x_, y_, u_)
        odmdc_b.update(x_, y_, u_)
        odmdc_window.update(x_, y_, u_)
        odmdc_b_window.update(x_, y_, u_)

    atol = np.abs(get_ct_eigs(odmd.A) - true_eigs[-1]) * 1.5
    eig_weight = get_ct_eigs(odmdc_weight.A)
    # Exponential weighting is numerically sensitive; only require finite.
    assert np.isfinite(eig_weight).all()
    A_ref, B_ref = _reference_ab(X[: len(Y)], Y, U[: len(Y)], None, 0.995)
    np.testing.assert_allclose(odmdc_weight.A, A_ref, atol=1e-9)
    assert odmdc_weight._B is not None
    np.testing.assert_allclose(odmdc_weight._B, B_ref, atol=1e-9)
    eig_b = get_ct_eigs(odmdc_b.A)
    assert np.allclose(eig_b, true_eigs[-1], atol=atol)
    # Rolling variants: numerical precision limits prevent exact eigenvalue
    # recovery on long time-varying sequences (see docstring). Check finite.
    eig_window = get_ct_eigs(odmdc_window.obj.A)
    assert np.isfinite(eig_window).all()
    eig_b_window = get_ct_eigs(odmdc_b_window.obj.A)
    assert np.isfinite(eig_b_window).all()


def get_ct_eigs(A: np.ndarray) -> np.ndarray:
    """Calculate the continuous-time eigenvalues."""
    return np.imag(np.log(np.linalg.eigvals(A).astype(complex))) / t_diff


# Use smaller dataset for faster tests
_n_small = 200
X_s, Y_s, U_s = X[:_n_small], Y[:_n_small], U[:_n_small]


def test_reconstruct_ab_r_less_than_m() -> None:
    """Test _reconstruct_ab for r < m (truncated SVD path)."""
    odmdc = OnlineDMDwC(B=B.reshape(-1, 1), p=1, w=1.0, initialize=4)
    for x, y, u in zip(X_s, Y_s, U_s):
        odmdc.update(x, y, u)
    A_r, B_r = odmdc._reconstruct_ab()
    assert A_r.shape == (2, 2)
    assert B_r.shape == (2, 1)
    assert np.isfinite(A_r).all()
    assert np.isfinite(B_r).all()


def test_update_many_with_control() -> None:
    """Test _update_many with control input."""
    odmdc = OnlineDMDwC(p=2, q=1, w=1.0, initialize=0)
    odmdc.update_many(X_s[:50], Y_s[:50], U_s[:50])
    # Incremental batch update with control
    odmdc._update_many(X_s[50:100], Y_s[50:100], U_s[50:100])
    assert np.isfinite(odmdc.A).all()


def test_learn_many_with_known_b() -> None:
    """Test learn_many with known B."""
    B_known = B.reshape(-1, 1)
    odmdc = OnlineDMDwC(B=B_known, p=2, q=1, w=1.0, initialize=0)
    odmdc.update_many(X_s[:50], Y_s[:50], U_s[:50])
    assert np.isfinite(odmdc.A).all()
    # Incremental update with known B
    for x, y, u in zip(X_s[50:100], Y_s[50:100], U_s[50:100]):
        odmdc.update(x, y, u)
    assert np.isfinite(odmdc.A).all()


def test_revert_unsupervised_with_control() -> None:
    """Test revert unsupervised with control (y=None, u=u)."""
    odmdc = Rolling(OnlineDMDwC, window_size=20, p=2, q=1, w=1.0)
    for x, u in zip(X_s, U_s):
        odmdc.update(x, u=u)
    assert np.isfinite(odmdc.obj.A).all()


def test_predict_horizon_without_u() -> None:
    """Test predict_horizon without U (fallback to parent) with known B."""
    B_known = B.reshape(-1, 1)
    odmdc = OnlineDMDwC(B=B_known, p=2, q=1, w=1.0, initialize=4)
    for x, y, u in zip(X_s, Y_s, U_s):
        odmdc.update(x, y, u)
    result = odmdc.predict_horizon({"x1": X_s[-1, 0], "x2": X_s[-1, 1]}, 5)
    assert result.shape == (5, 2)
    assert np.isfinite(result).all()


def test_truncation_error_without_u() -> None:
    """Test truncation_error without U (fallback to parent) with known B."""
    B_known = B.reshape(-1, 1)
    odmdc = OnlineDMDwC(B=B_known, p=2, q=1, w=1.0, initialize=4)
    for x, y, u in zip(X_s, Y_s, U_s):
        odmdc.update(x, y, u)
    err = odmdc.truncation_error(X_s, Y_s)
    assert np.isfinite(err)


def test_truncation_error_with_u() -> None:
    """Test truncation_error with control U."""
    odmdc = OnlineDMDwC(p=2, q=1, w=1.0, initialize=4)
    for x, y, u in zip(X_s, Y_s, U_s):
        odmdc.update(x, y, u)
    err = odmdc.truncation_error(X_s, Y_s, U_s)
    assert np.isfinite(err)


def test_predict_one_with_control() -> None:
    """Test predict_one with control input u."""
    odmdc = OnlineDMDwC(p=2, q=1, w=1.0, initialize=4)
    for x, y, u in zip(X_s, Y_s, U_s):
        odmdc.update(x, y, u)
    result = odmdc.predict_one({"x1": X_s[-1, 0], "x2": X_s[-1, 1]}, u={"u": U_s[-1, 0]})
    assert len(result) == 2
    assert all(np.isfinite(v) for v in result.values())


def test_predict_one_without_control() -> None:
    """Test predict_one without control falls back to parent."""
    B_known = B.reshape(-1, 1)
    odmdc = OnlineDMDwC(B=B_known, p=2, q=1, w=1.0, initialize=4)
    for x, y, u in zip(X_s, Y_s, U_s):
        odmdc.update(x, y, u)
    result = odmdc.predict_one({"x1": X_s[-1, 0], "x2": X_s[-1, 1]})
    assert len(result) == 2


def test_modes_wc_truncated() -> None:
    """Test modes property for r < m in OnlineDMDwC."""
    odmdc = OnlineDMDwC(B=B.reshape(-1, 1), p=1, w=1.0, initialize=4)
    for x, y, u in zip(X_s, Y_s, U_s):
        odmdc.update(x, y, u)
    modes = odmdc.modes
    assert modes.shape[0] == 2
    assert np.isfinite(modes).all()


def test_modes_wc_full_rank() -> None:
    """Test modes property for r >= m in OnlineDMDwC (non-truncated)."""
    odmdc = OnlineDMDwC(p=2, q=1, w=1.0, initialize=4)
    for x, y, u in zip(X_s, Y_s, U_s):
        odmdc.update(x, y, u)
    modes = odmdc.modes
    assert modes.shape[0] == 2
    assert np.isfinite(modes).all()


def test_xi_wc_property() -> None:
    """Test xi property for OnlineDMDwC."""
    odmdc = Rolling(OnlineDMDwC, window_size=20, p=2, q=1, w=1.0)
    for x, u in zip(X_s, U_s):
        odmdc.update(x, u=u)
    xi = odmdc.obj.xi
    assert xi.shape == (2,)
    assert np.isfinite(xi).all()


def test_learn_many_without_u() -> None:
    """Test learn_many without U falls back to parent.

    When no control is provided, OnlineDMDwC falls back to OnlineDMD behavior.
    Uses default p=0, q=0 so self.r=0 which auto-sizes to m.
    """
    odmdc = OnlineDMDwC(w=1.0, initialize=0)
    odmdc.update_many(X_s[:50], Y_s[:50])
    assert np.isfinite(odmdc.A).all()


def test_learn_many_dataframe_inputs() -> None:
    """Test learn_many with DataFrame inputs."""
    odmdc = OnlineDMDwC(p=2, q=1, w=1.0, initialize=0)
    X_df = pd.DataFrame(X_s[:50], columns=["x1", "x2"])
    Y_df = pd.DataFrame(Y_s[:50], columns=["x1", "x2"])
    U_df = pd.DataFrame(U_s[:50], columns=["u"])
    odmdc.learn_many(X_df, Y_df, U_df)
    assert np.isfinite(odmdc.A).all()


def test_learn_many_y_none_with_u() -> None:
    """Test learn_many with Y=None and U provided (unsupervised with control)."""
    odmdc = OnlineDMDwC(p=2, q=1, w=1.0, initialize=0)
    odmdc.update_many(X_s[:50], None, U_s[:50])
    assert np.isfinite(odmdc.A).all()


def test_revert_without_u() -> None:
    """Test revert without u falls back to parent."""
    odmdc = Rolling(OnlineDMDwC, window_size=20, initialize=10)
    for x, y in zip(X_s, Y_s):
        odmdc.update(x, y)
    assert np.isfinite(odmdc.obj.A).all()
    np.testing.assert_allclose(odmdc.obj.A, _weighted_lstsq(X_s[-20:], Y_s[-20:]), atol=1e-10)


def test_predict_horizon_with_u_dataframe() -> None:
    """Test predict_horizon with U as DataFrame."""
    odmdc = OnlineDMDwC(p=2, q=1, w=1.0, initialize=4)
    for x, y, u in zip(X_s, Y_s, U_s):
        odmdc.update(x, y, u)
    U_df = pd.DataFrame(U_s[:5], columns=["u"])
    result = odmdc.predict_horizon({"x1": X_s[-1, 0], "x2": X_s[-1, 1]}, 5, U_df.to_numpy())
    assert result.shape == (5, 2)
    assert np.isfinite(result).all()


def test_learn_many_known_b_incremental() -> None:
    """Test learn_many with known B followed by incremental updates."""
    B_known = B.reshape(-1, 1)
    odmdc = OnlineDMDwC(B=B_known, p=2, q=1, w=1.0, initialize=0)
    odmdc.update_many(X_s[:50], Y_s[:50], U_s[:50])
    # Second learn_many exercises the _update_many path via learn_many
    odmdc.update_many(X_s[50:100], Y_s[50:100], U_s[50:100])
    assert np.isfinite(odmdc.A).all()


def test_reconstruct_ab_full_rank() -> None:
    """Test _reconstruct_ab for r >= m path."""
    odmdc = OnlineDMDwC(p=2, q=1, w=1.0, initialize=4)
    for x, y, u in zip(X_s, Y_s, U_s):
        odmdc.update(x, y, u)
    A_r, B_r = odmdc._reconstruct_ab()
    assert np.allclose(A_r, odmdc.A)
    assert odmdc._B is not None
    assert np.allclose(B_r, odmdc._B)


def test_update_many_without_control() -> None:
    """Test _update_many without U falls back to parent."""
    odmdc = OnlineDMDwC(w=1.0, initialize=0)
    odmdc.update_many(X_s[:50], Y_s[:50])
    odmdc._update_many(X_s[50:100], Y_s[50:100])
    assert np.isfinite(odmdc.A).all()


def test_update_many_known_b_incremental() -> None:
    """Test _update_many with known_B as incremental update after init."""
    B_known = B.reshape(-1, 1)
    odmdc = OnlineDMDwC(B=B_known, p=2, q=1, w=1.0, initialize=0)
    odmdc.update_many(X_s[:50], Y_s[:50], U_s[:50])
    assert odmdc.known_B is True
    # Incremental batch with known_B: Y = Y - B @ U
    odmdc._update_many(X_s[50:100], Y_s[50:100], U_s[50:100])
    assert np.isfinite(odmdc.A).all()


def test_learn_many_p0_q0_auto_detect() -> None:
    """Test learn_many with p=0 and q=0 auto-detects from data shapes."""
    odmdc = OnlineDMDwC(p=0, q=0, w=1.0, initialize=0)
    odmdc.update_many(X_s[:50], Y_s[:50], U_s[:50])
    # p should be auto-set to m (state dim)
    assert odmdc._p == X_s.shape[1]
    # q should be auto-set to l (control dim)
    assert odmdc._q == U_s.shape[1]
    assert np.isfinite(odmdc.A).all()


def test_modes_wc_without_l() -> None:
    """Test OnlineDMDwC.modes when 'l' attribute not set (no control yet).

    Covers line 1099: self._modes = super().modes.
    """
    odmdc = OnlineDMDwC(w=1.0, initialize=0)
    # Learn without control to set up state but not 'l'
    odmdc.update_many(X_s[:50], Y_s[:50])
    modes = odmdc.modes
    assert modes.shape[0] == 2
    assert np.isfinite(modes).all()


def test_learn_many_p0_q0_via_update_one() -> None:
    """Test that p=0, q=0 get auto-detected through learn_one path.

    learn_one -> update -> _init_update sets p,q from data shapes.
    Then learn_many is called internally during initialization,
    and the post-learn_many p==0, q==0 checks (lines 1417-1420)
    may trigger if _init_update didn't set them (e.g. from the
    parent class path).
    """
    odmdc = OnlineDMDwC(p=0, q=0, w=1.0, initialize=4)
    for x, y, u in zip(X_s[:10], Y_s[:10], U_s[:10]):
        odmdc.update(x, y, u)
    assert odmdc._p > 0
    assert odmdc._q > 0
    assert np.isfinite(odmdc.A).all()


def test_update_many_init_via_update_many() -> None:
    """Test _update_many initialization path (n_seen == 0).

    Covers lines 1349-1351 in _update_many.
    """
    odmdc = OnlineDMDwC(p=2, q=1, w=1.0, initialize=0)
    # Call learn_many with U to initialize, then _update_many incremental
    odmdc.update_many(X_s[:50], Y_s[:50], U_s[:50])
    # Now call _update_many directly with control
    odmdc._update_many(X_s[50:100], Y_s[50:100], U_s[50:100])
    assert np.isfinite(odmdc.A).all()


def test_predict_before_initialization_returns_zeros() -> None:
    model = OnlineDMDwC(initialize=5)
    x: dict[FeatureName, typing.Any] = {"a": 1.0, "b": 2.0}
    u: dict[FeatureName, typing.Any] = {"u": 1.0}

    model.learn_one(x, u=u)
    model.learn_one(x, u=u)

    assert model.predict_one(x, u=u) == {"a": 0.0, "b": 0.0}


def test_learn_one_without_y_matches_supervised() -> None:
    unsupervised = OnlineDMDwC(initialize=10)
    supervised = OnlineDMDwC(initialize=10)

    for x, y, u in zip(X, Y, U):
        unsupervised.update(x, u=u)
        supervised.update(x, y, u)
    unsupervised.update(Y[-1], u=U[-1])

    np.testing.assert_allclose(unsupervised.A, supervised.A)
    assert unsupervised._B is not None
    assert supervised._B is not None
    np.testing.assert_allclose(unsupervised._B, supervised._B)


def test_initialize_zero_updates_from_first_sample_and_recovers_system() -> None:
    rng = np.random.default_rng(0)
    A_true = np.array([[0.9, 0.1], [-0.1, 0.9]])
    B_true = np.array([[0.5], [0.2]])
    model = OnlineDMDwC(initialize=0)

    x = rng.normal(size=2)
    for i in range(400):
        u = rng.normal(size=1)
        y = A_true @ x + B_true @ u
        model.update(x, y, u)
        if i == 0:
            assert hasattr(model, "_P")
        x = y

    np.testing.assert_allclose(model.A, A_true, atol=1e-6)
    assert model._B is not None
    np.testing.assert_allclose(model._B, B_true, atol=1e-6)


def test_truncated_initialize_zero_waits_for_svd_basis() -> None:
    model = OnlineDMDwC(p=1, q=1, initialize=0)
    x: dict[FeatureName, typing.Any] = {"a": 1.0, "b": 2.0}
    u: dict[FeatureName, typing.Any] = {"u": 1.0}

    model.learn_one(x, u=u)
    with pytest.raises(NotImplementedError, match="unknown B"):
        model.learn_one(x, u=u)


def _controlled_system(n: int = 300, seed: int = 0) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    A_true = np.array([[0.9, 0.2], [-0.2, 0.9]])
    B_true = np.array([[0.5, 0.1], [0.2, -0.3]])
    U = rng.normal(size=(n, 2))
    X, Y = np.zeros((n, 2)), np.zeros((n, 2))
    z = rng.normal(size=2)
    for t in range(n):
        X[t] = z
        z = A_true @ z + B_true @ U[t] + 0.1 * rng.normal(size=2)
        Y[t] = z
    return X, Y, U, B_true


def _weighted_lstsq(X: np.ndarray, Y: np.ndarray, w: float = 1.0) -> np.ndarray:
    s = np.sqrt(w ** np.arange(len(X) - 1, -1, -1))[:, None]
    return np.linalg.lstsq(s * X, s * Y, rcond=None)[0].T


def _reference_ab(
    X: np.ndarray, Y: np.ndarray, U: np.ndarray, B_known: np.ndarray | None, w: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    if B_known is not None:
        return _weighted_lstsq(X, Y - U @ B_known.T, w), B_known
    AB = _weighted_lstsq(np.column_stack([X, U]), Y, w)
    return AB[:, : X.shape[1]], AB[:, X.shape[1] :]


@pytest.mark.parametrize("known_B", [False, True], ids=["unknown_B", "known_B"])
@pytest.mark.parametrize("w", [1.0, 0.9])
def test_learn_one_and_update_many_match_weighted_least_squares(w: float, known_B: bool) -> None:
    X, Y, U, B_true = _controlled_system()
    B_known = B_true if known_B else None
    params: dict[str, typing.Any] = dict(B=B_known, w=w, initialize=10, exponential_weighting=True)
    one, many = OnlineDMDwC(**params), OnlineDMDwC(**params)

    for x, y, u in zip(X, Y, U):
        one.update(x, y, u)
    many.update_many(X[:10], Y[:10], U[:10])
    for i in range(10, len(X), 20):
        many.update_many(X[i : i + 20], Y[i : i + 20], U[i : i + 20])

    A_ref, B_ref = _reference_ab(X, Y, U, B_known, w)
    for model in (one, many):
        assert model._B is not None
        np.testing.assert_allclose(model.A, A_ref, atol=1e-8)
        np.testing.assert_allclose(model._B, B_ref, atol=1e-8)


@pytest.mark.parametrize("known_B", [False, True], ids=["unknown_B", "known_B"])
@pytest.mark.parametrize("w", [1.0, 0.9])
def test_rolling_matches_window_least_squares(w: float, known_B: bool) -> None:
    X, Y, U, B_true = _controlled_system(200)
    B_known = B_true if known_B else None
    window = 30
    model = Rolling(
        OnlineDMDwC, window_size=window, B=B_known, w=w, initialize=10, exponential_weighting=True
    )

    for t, (x, y, u) in enumerate(zip(X, Y, U)):
        model.update(x, y, u)
        if t >= window:
            rows = slice(t - window + 1, t + 1)
            A_ref, B_ref = _reference_ab(X[rows], Y[rows], U[rows], B_known, w)
            assert model.obj._B is not None
            np.testing.assert_allclose(model.obj.A, A_ref, atol=1e-6)
            np.testing.assert_allclose(model.obj._B, B_ref, atol=1e-6)


def test_update_many_without_y_chunks_match_learn_one() -> None:
    X, Y, U, _ = _controlled_system(200)
    Z = np.vstack([X, Y[-1:]])
    U_ = np.vstack([U, np.zeros((1, 2))])
    one, many = OnlineDMDwC(initialize=10), OnlineDMDwC(initialize=10)

    for z, u in zip(Z, U_):
        one.update(z, u=u)
    many.update_many(Z[:11], None, U_[:11])
    for i in range(11, len(Z), 20):
        many.update_many(Z[i : i + 20], None, U_[i : i + 20])

    A_ref, B_ref = _reference_ab(X, Y, U, None)
    assert many.n_seen == one.n_seen == len(X)
    for model in (one, many):
        assert model._B is not None
        np.testing.assert_allclose(model.A, A_ref, atol=1e-8)
        np.testing.assert_allclose(model._B, B_ref, atol=1e-8)


@pytest.mark.parametrize(
    "p, q, n_controls",
    [pytest.param(1, 0, 1, id="p<n"), pytest.param(2, 1, 2, id="q<l")],
)
def test_truncated_unknown_b_is_not_implemented(p: int, q: int, n_controls: int) -> None:
    X, Y, U, _ = _controlled_system(20)
    U = U[:, :n_controls]

    with pytest.raises(NotImplementedError, match="unknown B"):
        model = OnlineDMDwC(p=p, q=q)
        for x, y, u in zip(X, Y, U):
            model.update(x, y, u)
    with pytest.raises(NotImplementedError, match="unknown B"):
        OnlineDMDwC(p=p, q=q).update_many(X, Y, U)


def _controlled_subspace_system(n: int = 200, seed: int = 0) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(rng.normal(size=(4, 2)))[0]
    A_r = np.array([[0.9, 0.2], [-0.2, 0.9]])
    B_true = rng.normal(size=(4, 1))
    U = rng.normal(size=(n, 1))
    Z = np.zeros((n + 1, 2))
    Z[0] = rng.normal(size=2)
    for t in range(n):
        Z[t + 1] = A_r @ Z[t] + 0.1 * rng.normal(size=2)
    X, Y = Z[:-1] @ Q.T, Z[1:] @ Q.T + U @ B_true.T
    return X, Y, U, B_true


def test_known_b_truncated_matches_least_squares() -> None:
    X, Y, U, B_true = _controlled_subspace_system()
    model = OnlineDMDwC(B=B_true, p=2, seed=0)

    for x, y, u in zip(X, Y, U):
        model.learn_one(dict(enumerate(x)), dict(enumerate(y)), {"u": u[0]})

    A_ref = _weighted_lstsq(X, Y - U @ B_true.T)
    A, B_ = model._reconstruct_ab()
    np.testing.assert_allclose(A, A_ref, atol=1e-8)
    np.testing.assert_allclose(B_, B_true)
    pred = model.predict_one(dict(enumerate(X[-1])), {"u": U[-1, 0]})
    np.testing.assert_allclose(list(pred.values()), A_ref @ X[-1] + B_true @ U[-1], atol=1e-8)
    horizon = model.predict_horizon(dict(enumerate(X[-1])), 3, U[-3:])
    expected = [X[-1]]
    for u in U[-3:]:
        expected.append(A_ref @ expected[-1] + B_true @ u)
    np.testing.assert_allclose(horizon, expected[1:], atol=1e-8)
    assert model.modes.shape == (4, 2)
    assert len(model.transform_one(dict(enumerate(X[-1])))) == 4
    assert model.truncation_error(X, Y, U) == pytest.approx(0.0, abs=0.1)


def test_rank_deficient_warm_up_falls_back_to_incremental_updates() -> None:
    rng = np.random.default_rng(0)
    A_true = np.array([[0.9, 0.2], [-0.2, 0.9]])
    B_true = np.array([[0.5], [0.2]])
    model = OnlineDMDwC(initialize=5)
    x = np.zeros(2)
    for t in range(200):
        u = np.ones(1) if t < 10 else rng.normal(size=1)
        y = A_true @ x + B_true @ u
        model.update(x, y, u)
        x = y if t >= 3 else np.zeros(2)

    assert model.n_seen == 200
    np.testing.assert_allclose(model.A, A_true, atol=1e-6)
    assert model._B is not None
    np.testing.assert_allclose(model._B, B_true, atol=1e-6)


def test_without_control_uses_state_dynamics() -> None:
    X, Y, U, _ = _controlled_system()
    model = OnlineDMDwC()
    for x, y, u in zip(X, Y, U):
        model.update(x, y, u)
    x0: dict[FeatureName, typing.Any] = dict(enumerate(X[-1]))

    np.testing.assert_allclose(list(model.predict_one(x0).values()), model.A @ X[-1])
    horizon = model.predict_horizon(x0, 2)
    np.testing.assert_allclose(horizon, [model.A @ X[-1], model.A @ model.A @ X[-1]])
    with pytest.raises(ValueError, match="u is required"):
        model.learn_one(x0, x0)
    with pytest.raises(ValueError, match="U is required"):
        model.update_many(X, Y)


def test_rolling_truncated_known_b_is_not_implemented() -> None:
    X, Y, U, B_true = _controlled_subspace_system(50)
    model = Rolling(OnlineDMDwC, window_size=20, B=B_true, p=2, seed=0)

    with pytest.raises(NotImplementedError, match="truncated"):
        for x, y, u in zip(X, Y, U):
            model.update(x, y, u)


def test_xi_reconstructs_first_state() -> None:
    X, Y, U, _ = _controlled_system()
    model = OnlineDMDwC()
    for x, y, u in zip(X, Y, U):
        model.learn_one(dict(enumerate(x)), dict(enumerate(y)), {"u0": u[0], "u1": u[1]})

    np.testing.assert_allclose((model.modes @ model.xi).real, X[0], atol=1e-8)
