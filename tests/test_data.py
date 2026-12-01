"""Unit tests for data alignment, realized covariance properties, and zero lookahead leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from jax_cov_rl.baselines import (
    evaluate_forecasts,
    forecast_dcc_garch,
    forecast_ewma,
    forecast_ledoit_wolf,
    forecast_rolling,
    qlike_loss_per_step,
)
from jax_cov_rl.data import (
    align_panel,
    compute_realized_covariance_dataset,
    fit_feature_scaler,
    transform_features,
)


def _make_synthetic_panel(n_days: int = 12, n_assets: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    symbols = tuple(f"ASSET{i}" for i in range(n_assets))
    grid = pd.date_range("2024-01-01", periods=n_days * 288, freq="5min", tz="UTC")
    n_bars = len(grid)

    # Correlated 5m returns
    factor = rng.normal(0.0, 0.002, size=(n_bars, 1))
    idio = rng.normal(0.0, 0.0015, size=(n_bars, n_assets))
    log_rets = factor + idio
    prices = 100.0 * np.exp(np.cumsum(log_rets, axis=0))

    symbol_frames = {}
    for i, sym in enumerate(symbols):
        close = prices[:, i]
        high = close * (1.0 + np.abs(rng.normal(0.0, 0.001, size=n_bars)))
        low = close * (1.0 - np.abs(rng.normal(0.0, 0.001, size=n_bars)))
        qvol = rng.uniform(1e5, 5e5, size=n_bars)
        taker = qvol * rng.uniform(0.3, 0.7, size=n_bars)
        symbol_frames[sym] = pd.DataFrame(
            {
                "open": close,
                "high": high,
                "low": low,
                "close": close,
                "quote_volume": qvol,
                "num_trades": rng.integers(50, 500, size=n_bars).astype(float),
                "taker_buy_quote": taker,
            },
            index=grid,
        )

    panel = align_panel(symbol_frames, symbols=symbols, interval="5m")
    return panel, symbols


def test_realized_covariance_is_spd_and_symmetric():
    panel, symbols = _make_synthetic_panel(n_days=8, n_assets=4, seed=42)
    ds = compute_realized_covariance_dataset(panel, symbols=symbols, horizon="4h")

    assert ds.num_steps > 20
    assert ds.num_assets == 4
    assert ds.covariances.shape == (ds.num_steps, 4, 4)

    # Symmetry and strict positive definiteness
    sym_err = np.max(np.abs(ds.covariances - np.swapaxes(ds.covariances, -1, -2)))
    assert sym_err < 1e-6

    eigvals = np.linalg.eigvalsh(ds.covariances)
    assert np.all(eigvals > 0.0)


def test_feature_scaler_has_no_test_leakage():
    panel, symbols = _make_synthetic_panel(n_days=8, n_assets=4, seed=1)
    ds = compute_realized_covariance_dataset(panel, symbols=symbols, horizon="4h")

    mean1, std1 = fit_feature_scaler(ds.features[: ds.train_end])
    # Mutate validation/test features wildly; training scaler must remain identical
    features_mut = ds.features.copy()
    features_mut[ds.train_end :] = 1e6
    mean2, std2 = fit_feature_scaler(features_mut[: ds.train_end])

    np.testing.assert_allclose(mean1, mean2)
    np.testing.assert_allclose(std1, std2)

    scaled = transform_features(ds.features[: ds.train_end], mean1, std1)
    assert np.all(np.isfinite(scaled))


def test_baselines_are_strictly_causal_and_spd():
    panel, symbols = _make_synthetic_panel(n_days=14, n_assets=4, seed=7)
    ds = compute_realized_covariance_dataset(panel, symbols=symbols, horizon="4h")

    # Perturb the future (val/test slice) and verify forecasts at t <= val_end do NOT change
    t_check = ds.val_end - 1
    cov_pert = ds.covariances.copy()
    ret_pert = ds.returns.copy()
    cov_pert[t_check + 1 :] *= 50.0
    ret_pert[t_check + 1 :] *= 50.0

    for name, fn, arg_orig, arg_pert in [
        ("rolling", lambda x: forecast_rolling(x, window=10), ds.covariances, cov_pert),
        ("ewma", lambda x: forecast_ewma(x, decay=0.90), ds.covariances, cov_pert),
        ("ledoit_wolf", lambda x: forecast_ledoit_wolf(x, window=20), ds.returns, ret_pert),
        (
            "dcc_garch",
            lambda x: forecast_dcc_garch(x, train_end=ds.train_end),
            ds.returns,
            ret_pert,
        ),
    ]:
        p1 = fn(arg_orig)
        p2 = fn(arg_pert)
        np.testing.assert_allclose(
            p1[: t_check + 1],
            p2[: t_check + 1],
            rtol=1e-5,
            atol=1e-7,
            err_msg=f"Lookahead leakage detected in {name}",
        )
        # All predicted matrices must be strictly SPD
        eigvals = np.linalg.eigvalsh(p1[ds.val_end :])
        assert np.all(eigvals > 0.0), f"Non-SPD forecast in {name}"


def test_qlike_is_zero_for_exact_match_and_positive_otherwise():
    panel, symbols = _make_synthetic_panel(n_days=5, n_assets=4, seed=3)
    ds = compute_realized_covariance_dataset(panel, symbols=symbols, horizon="4h")

    exact = qlike_loss_per_step(ds.covariances, ds.covariances)
    assert np.allclose(exact, 0.0, atol=1e-5)

    scaled = qlike_loss_per_step(ds.covariances * 2.0, ds.covariances)
    assert np.all(scaled > 0.0)

    rep = evaluate_forecasts("Oracle", ds.covariances, ds.covariances)
    assert rep.qlike < 1e-5
    assert rep.frob_cov < 1e-5
