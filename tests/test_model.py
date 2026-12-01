"""Unit tests for SPD-CrossAttn: SPD guarantees, permutation equivariance, and gradient flow."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from jax_cov_rl.model import SPDCrossAttn, cholesky_qlike_loss


def _make_random_spd(key: jax.Array, n: int) -> jax.Array:
    a = jax.random.normal(key, (n, n)) * 0.02
    return a @ a.T + 1e-4 * jnp.eye(n)


def test_spd_crossattn_output_is_strictly_spd():
    key = jax.random.PRNGKey(0)
    k_model, k_x, k_cov = jax.random.split(key, 3)

    n_assets, lookback, n_features = 10, 16, 9
    model = SPDCrossAttn(in_features=n_features, hidden_dim=32, num_heads=4, num_layers=2, key=k_model)
    x = jax.random.normal(k_x, (lookback, n_assets, n_features))
    anchor = _make_random_spd(k_cov, n_assets)

    pred = model(x, anchor)
    assert pred.shape == (n_assets, n_assets)
    assert jnp.all(jnp.isfinite(pred))

    # Symmetry
    sym_err = float(jnp.max(jnp.abs(pred - pred.T)))
    assert sym_err < 1e-6

    # Strict positive definiteness
    eigvals = jnp.linalg.eigvalsh(pred)
    assert bool(jnp.all(eigvals > 0.0))


def test_spd_crossattn_is_permutation_equivariant():
    key = jax.random.PRNGKey(42)
    k_model, k_x, k_cov, k_perm = jax.random.split(key, 4)

    n_assets, lookback, n_features = 6, 12, 9
    model = SPDCrossAttn(in_features=n_features, hidden_dim=32, num_heads=4, num_layers=2, key=k_model)
    x = jax.random.normal(k_x, (lookback, n_assets, n_features))
    anchor = _make_random_spd(k_cov, n_assets)

    perm = jax.random.permutation(k_perm, n_assets)
    x_perm = x[:, perm, :]
    anchor_perm = anchor[jnp.ix_(perm, perm)]

    pred = model(x, anchor)
    pred_perm = model(x_perm, anchor_perm)
    expected_perm = pred[jnp.ix_(perm, perm)]

    np.testing.assert_allclose(
        np.asarray(pred_perm),
        np.asarray(expected_perm),
        rtol=1e-4,
        atol=1e-6,
    )


def test_cholesky_qlike_loss_and_gradients_are_finite():
    key = jax.random.PRNGKey(7)
    k_model, k_x, k_a, k_t = jax.random.split(key, 4)

    n_assets, lookback, n_features = 6, 8, 9
    model = SPDCrossAttn(in_features=n_features, hidden_dim=32, num_heads=4, num_layers=1, key=k_model)
    x = jax.random.normal(k_x, (lookback, n_assets, n_features))
    anchor = _make_random_spd(k_a, n_assets)
    target = _make_random_spd(k_t, n_assets)

    # Exact match gives ~0 loss
    zero_loss = cholesky_qlike_loss(target, target)
    assert abs(float(zero_loss)) < 1e-4

    def loss_fn(m: SPDCrossAttn) -> jax.Array:
        return cholesky_qlike_loss(m(x, anchor), target)

    loss_val, grads = eqx.filter_value_and_grad(loss_fn)(model)
    assert np.isfinite(float(loss_val))
    assert float(loss_val) >= -1e-4

    grad_leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))
    assert len(grad_leaves) > 0
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grad_leaves)
    total_grad_norm = sum(float(jnp.sum(g * g)) for g in grad_leaves)
    assert total_grad_norm > 0.0
