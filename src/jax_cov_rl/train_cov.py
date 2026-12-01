"""Stage 1 training loop and chronological evaluation for SPD-CrossAttn."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from jax_cov_rl.baselines import forecast_ewma
from jax_cov_rl.data import CovarianceDataset, fit_feature_scaler, transform_features
from jax_cov_rl.model import SPDCrossAttn, cholesky_qlike_loss


@dataclass(frozen=True)
class TrainCovConfig:
    """Hyperparameters for Stage 1 SPD-CrossAttn training."""

    lookback: int = 24
    anchor_decay: float = 0.80
    hidden_dim: int = 64
    num_heads: int = 4
    num_layers: int = 2
    factor_dim: int = 8
    batch_size: int = 64
    epochs: int = 40
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    patience: int = 8
    seed: int = 42


def build_supervised_windows(
    ds: CovarianceDataset,
    lookback: int,
    anchor_decay: float,
) -> dict[str, np.ndarray]:
    """Construct strictly causal (X_window, anchor_cov, target_cov) arrays with zero leakage.

    For target index t >= lookback:
      - x_window = scaled_features[t - lookback : t]   (uses blocks <= t - 1)
      - anchor   = ewma_cov[t]                         (uses covariances <= t - 1)
      - target   = covariances[t]
    """
    mean, std = fit_feature_scaler(ds.features[: ds.train_end])
    scaled = transform_features(ds.features, mean, std)
    anchors = forecast_ewma(ds.covariances, decay=anchor_decay)

    t_len, n_assets, n_features = scaled.shape
    n_samples = t_len - lookback
    if n_samples <= 0:
        raise ValueError(f"Dataset too short ({t_len}) for lookback={lookback}")

    x_win = np.zeros((n_samples, lookback, n_assets, n_features), dtype=np.float32)
    for idx in range(n_samples):
        t = idx + lookback
        x_win[idx] = scaled[t - lookback : t]

    a_win = anchors[lookback:]
    y_win = ds.covariances[lookback:]

    train_n = ds.train_end - lookback
    val_n = ds.val_end - lookback

    return {
        "x_train": x_win[:train_n],
        "a_train": a_win[:train_n],
        "y_train": y_win[:train_n],
        "x_val": x_win[train_n:val_n],
        "a_val": a_win[train_n:val_n],
        "y_val": y_win[train_n:val_n],
        "x_test": x_win[val_n:],
        "a_test": a_win[val_n:],
        "y_test": y_win[val_n:],
        "x_all": x_win,
        "a_all": a_win,
        "y_all": y_win,
    }


def _batch_loss(
    model: SPDCrossAttn,
    x_batch: jax.Array,
    a_batch: jax.Array,
    y_batch: jax.Array,
) -> jax.Array:
    preds = jax.vmap(model)(x_batch, a_batch)
    losses = jax.vmap(cholesky_qlike_loss)(preds, y_batch)
    return jnp.mean(losses)


@eqx.filter_jit
def _train_step(
    model: SPDCrossAttn,
    opt_state: optax.OptState,
    x_batch: jax.Array,
    a_batch: jax.Array,
    y_batch: jax.Array,
    optimizer: optax.GradientTransformation,
):
    loss, grads = eqx.filter_value_and_grad(_batch_loss)(model, x_batch, a_batch, y_batch)
    updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_array))
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss


@eqx.filter_jit
def _predict_batch(model: SPDCrossAttn, x_batch: jax.Array, a_batch: jax.Array) -> jax.Array:
    return jax.vmap(model)(x_batch, a_batch)


def predict_all(
    model: SPDCrossAttn,
    x: np.ndarray,
    a: np.ndarray,
    batch_size: int = 128,
) -> np.ndarray:
    """Run batched inference and return numpy float32 covariance forecasts."""
    preds: list[np.ndarray] = []
    for start in range(0, len(x), batch_size):
        xb = jnp.asarray(x[start : start + batch_size])
        ab = jnp.asarray(a[start : start + batch_size])
        pb = _predict_batch(model, xb, ab)
        preds.append(np.asarray(pb, dtype=np.float32))
    return np.concatenate(preds, axis=0)


def train_spd_crossattn(
    ds: CovarianceDataset,
    cfg: TrainCovConfig = TrainCovConfig(),
    checkpoint_path: Path | None = None,
    verbose: bool = True,
) -> tuple[SPDCrossAttn, np.ndarray, dict[str, list[float]]]:
    """Train SPD-CrossAttn with early stopping on validation QLIKE.

    Returns:
      - best_model: Equinox SPDCrossAttn with lowest validation QLIKE
      - full_preds: (T, N, N) array aligned with ds.covariances (first `lookback` steps use EWMA anchor)
      - history: dict with train_qlike and val_qlike curves
    """
    windows = build_supervised_windows(ds, lookback=cfg.lookback, anchor_decay=cfg.anchor_decay)
    x_tr, a_tr, y_tr = windows["x_train"], windows["a_train"], windows["y_train"]
    x_val, a_val, y_val = windows["x_val"], windows["a_val"], windows["y_val"]

    key = jax.random.PRNGKey(cfg.seed)
    model = SPDCrossAttn(
        in_features=ds.num_features,
        hidden_dim=cfg.hidden_dim,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        factor_dim=cfg.factor_dim,
        key=key,
    )

    steps_per_epoch = max(len(x_tr) // cfg.batch_size, 1)
    total_steps = steps_per_epoch * cfg.epochs
    schedule = optax.cosine_decay_schedule(init_value=cfg.lr, decay_steps=max(total_steps, 1), alpha=0.05)
    optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip),
        optax.adamw(learning_rate=schedule, weight_decay=cfg.weight_decay),
    )
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    rng = np.random.default_rng(cfg.seed)
    best_val = float("inf")
    best_model = model
    stale_epochs = 0
    history: dict[str, list[float]] = {"train_qlike": [], "val_qlike": []}

    for epoch in range(1, cfg.epochs + 1):
        perm = rng.permutation(len(x_tr))
        batch_losses: list[float] = []
        for start in range(0, len(x_tr), cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            if len(idx) < 2:
                continue
            xb = jnp.asarray(x_tr[idx])
            ab = jnp.asarray(a_tr[idx])
            yb = jnp.asarray(y_tr[idx])
            model, opt_state, loss = _train_step(model, opt_state, xb, ab, yb, optimizer)
            batch_losses.append(float(loss))

        train_loss = float(np.mean(batch_losses))
        val_preds = predict_all(model, x_val, a_val, batch_size=cfg.batch_size * 2)
        val_loss = float(
            jnp.mean(jax.vmap(cholesky_qlike_loss)(jnp.asarray(val_preds), jnp.asarray(y_val)))
        )

        history["train_qlike"].append(train_loss)
        history["val_qlike"].append(val_loss)

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_model = model
            stale_epochs = 0
            if checkpoint_path is not None:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                eqx.tree_serialise_leaves(checkpoint_path, best_model)
        else:
            stale_epochs += 1

        if verbose and (epoch == 1 or epoch % 5 == 0 or stale_epochs == 0):
            print(
                f"Epoch {epoch:02d}/{cfg.epochs} | "
                f"train QLIKE: {train_loss:.4f} | val QLIKE: {val_loss:.4f} | "
                f"best val: {best_val:.4f}"
            )

        if stale_epochs >= cfg.patience:
            if verbose:
                print(f"Early stopping at epoch {epoch} (best val QLIKE: {best_val:.4f})")
            break

    # Build full-length predictions aligned to ds.covariances[0:T]
    full_preds = forecast_ewma(ds.covariances, decay=cfg.anchor_decay)
    nn_preds = predict_all(best_model, windows["x_all"], windows["a_all"], batch_size=cfg.batch_size * 2)
    full_preds[cfg.lookback :] = nn_preds
    return best_model, full_preds, history
