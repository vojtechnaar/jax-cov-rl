"""Stage 1 neural model: Permutation-Equivariant Cross-Asset Attention with SPD head."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray


class TemporalAssetEncoder(eqx.Module):
    """Shared per-asset temporal encoder (applied via jax.vmap over assets).

    Maps a single asset's feature history (L, F) -> embedding (D,).
    """

    in_proj: eqx.nn.Linear
    gru: eqx.nn.GRUCell
    out_norm: eqx.nn.LayerNorm
    hidden_dim: int = eqx.field(static=True)

    def __init__(self, in_features: int, hidden_dim: int, *, key: PRNGKeyArray) -> None:
        k1, k2 = jax.random.split(key)
        self.in_proj = eqx.nn.Linear(in_features, hidden_dim, key=k1)
        self.gru = eqx.nn.GRUCell(hidden_dim, hidden_dim, key=k2)
        self.out_norm = eqx.nn.LayerNorm(hidden_dim)
        self.hidden_dim = hidden_dim

    def __call__(self, x_seq: Float[Array, "L F"]) -> Float[Array, "D"]:
        def step(h: Float[Array, "D"], x_t: Float[Array, "F"]):
            u_t = jax.nn.gelu(self.in_proj(x_t))
            h_next = self.gru(u_t, h)
            return h_next, h_next

        h0 = jnp.zeros((self.hidden_dim,), dtype=x_seq.dtype)
        h_last, _ = jax.lax.scan(step, h0, x_seq)
        return self.out_norm(h_last)


class CrossAssetAttentionBlock(eqx.Module):
    """Permutation-equivariant Cross-Asset Multi-Head Attention with correlation edge bias."""

    norm1: eqx.nn.LayerNorm
    q_proj: eqx.nn.Linear
    k_proj: eqx.nn.Linear
    v_proj: eqx.nn.Linear
    o_proj: eqx.nn.Linear
    edge_scale: Float[Array, "H"]
    norm2: eqx.nn.LayerNorm
    ffn1: eqx.nn.Linear
    ffn2: eqx.nn.Linear
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        ffn_mult: int = 2,
        *,
        key: PRNGKeyArray,
    ) -> None:
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})")
        keys = jax.random.split(key, 6)
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.norm1 = eqx.nn.LayerNorm(hidden_dim)
        self.q_proj = eqx.nn.Linear(hidden_dim, hidden_dim, key=keys[0])
        self.k_proj = eqx.nn.Linear(hidden_dim, hidden_dim, key=keys[1])
        self.v_proj = eqx.nn.Linear(hidden_dim, hidden_dim, key=keys[2])
        self.o_proj = eqx.nn.Linear(hidden_dim, hidden_dim, key=keys[3])
        self.edge_scale = jnp.zeros((num_heads,), dtype=jnp.float32)

        self.norm2 = eqx.nn.LayerNorm(hidden_dim)
        self.ffn1 = eqx.nn.Linear(hidden_dim, hidden_dim * ffn_mult, key=keys[4])
        self.ffn2 = eqx.nn.Linear(hidden_dim * ffn_mult, hidden_dim, key=keys[5])

    def __call__(
        self,
        h: Float[Array, "N D"],
        corr_bias: Float[Array, "N N"],
    ) -> Float[Array, "N D"]:
        n_assets = h.shape[0]
        h_norm = jax.vmap(self.norm1)(h)

        q = jax.vmap(self.q_proj)(h_norm).reshape(n_assets, self.num_heads, self.head_dim)
        k = jax.vmap(self.k_proj)(h_norm).reshape(n_assets, self.num_heads, self.head_dim)
        v = jax.vmap(self.v_proj)(h_norm).reshape(n_assets, self.num_heads, self.head_dim)

        # (H, N, N) attention scores + permutation-equivariant correlation bias
        scale = 1.0 / jnp.sqrt(float(self.head_dim))
        logits = jnp.einsum("ihd,jhd->hij", q, k) * scale
        logits = logits + self.edge_scale[:, None, None] * corr_bias[None, :, :]
        attn = jax.nn.softmax(logits, axis=-1)

        out = jnp.einsum("hij,jhd->ihd", attn, v).reshape(n_assets, -1)
        h = h + jax.vmap(self.o_proj)(out)

        ffn_in = jax.vmap(self.norm2)(h)
        ffn_out = jax.vmap(lambda x: self.ffn2(jax.nn.gelu(self.ffn1(x))))(ffn_in)
        return h + ffn_out


class SPDCrossAttn(eqx.Module):
    """Permutation-Equivariant Cross-Asset Attention Network with SPD Covariance Head.

    Outputs a strictly symmetric positive definite (SPD) matrix:
        Sigma_hat = S @ Sigma_anchor @ S + F @ F^T + diag(d)
    where S = diag(softplus(s) + eps), F in R^{N x K} are learned cross-asset factor
    loadings scaled to the anchor volatility level, and d > 0 are idiosyncratic variances.
    """

    temporal_encoder: TemporalAssetEncoder
    attn_blocks: tuple[CrossAssetAttentionBlock, ...]
    scale_head: eqx.nn.Linear
    factor_head: eqx.nn.Linear
    diag_head: eqx.nn.Linear
    factor_dim: int = eqx.field(static=True)
    eps: float = eqx.field(static=True)

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        factor_dim: int = 8,
        eps: float = 1e-7,
        *,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, num_layers + 4)
        self.temporal_encoder = TemporalAssetEncoder(in_features, hidden_dim, key=keys[0])
        self.attn_blocks = tuple(
            CrossAssetAttentionBlock(hidden_dim, num_heads=num_heads, key=keys[i + 1])
            for i in range(num_layers)
        )
        self.scale_head = eqx.nn.Linear(hidden_dim, 1, key=keys[-3])
        self.factor_head = eqx.nn.Linear(hidden_dim, factor_dim, key=keys[-2])
        self.diag_head = eqx.nn.Linear(hidden_dim, 1, key=keys[-1])
        self.factor_dim = factor_dim
        self.eps = eps

    def __call__(
        self,
        x_window: Float[Array, "L N F"],
        anchor_cov: Float[Array, "N N"],
    ) -> Float[Array, "N N"]:
        # Anchor covariance is strictly causal (e.g., EWMA up to time t)
        anchor = 0.5 * (anchor_cov + anchor_cov.T)
        anchor_diag = jnp.maximum(jnp.diag(anchor), self.eps)
        anchor_std = jnp.sqrt(anchor_diag)
        corr_bias = jnp.clip(anchor / jnp.outer(anchor_std, anchor_std), -1.0, 1.0)

        # Shared temporal encoder vmapped over N assets: (L, N, F) -> (N, L, F) -> (N, D)
        x_per_asset = jnp.swapaxes(x_window, 0, 1)
        h = jax.vmap(self.temporal_encoder)(x_per_asset)

        for block in self.attn_blocks:
            h = block(h, corr_bias)

        # Softplus centered near 1.0 (softplus(0.5413) ~= 1.0) for smooth residual scaling
        raw_scale = jax.vmap(self.scale_head)(h).squeeze(-1)
        s = jax.nn.softplus(raw_scale + 0.54132485) + 1e-3

        # Factor loadings and idiosyncratic variance scaled by anchor_std for scale-invariance
        raw_factors = jax.vmap(self.factor_head)(h)  # (N, K)
        # Scale factors modestly so initial prediction stays close to anchor_cov
        f_mat = (0.1 * anchor_std[:, None]) * raw_factors / jnp.sqrt(float(self.factor_dim))

        raw_diag = jax.vmap(self.diag_head)(h).squeeze(-1)
        d_vec = (0.05 * anchor_diag) * jax.nn.softplus(raw_diag - 2.0) + self.eps

        cov_scaled = (s[:, None] * anchor) * s[None, :]
        cov_hat = cov_scaled + (f_mat @ f_mat.T) + jnp.diag(d_vec)
        return 0.5 * (cov_hat + cov_hat.T)


def cholesky_qlike_loss(
    pred_cov: Float[Array, "N N"],
    true_cov: Float[Array, "N N"],
    eps: float = 1e-7,
) -> Float[Array, ""]:
    """Differentiable normalized multivariate QLIKE (Stein's loss) via Cholesky factorization.

    L(Sigma_hat, Sigma) = tr(Sigma_hat^{-1} Sigma) + logdet(Sigma_hat) - logdet(Sigma) - N.
    """
    n = pred_cov.shape[-1]
    eye = jnp.eye(n, dtype=pred_cov.dtype)
    p = 0.5 * (pred_cov + pred_cov.T) + eps * eye
    t = 0.5 * (true_cov + true_cov.T) + eps * eye

    chol_p = jnp.linalg.cholesky(p)
    chol_t = jnp.linalg.cholesky(t)

    # Solve L_p @ Y = L_t  =>  tr(P^{-1} T) = ||L_p^{-1} L_t||_F^2
    y = jax.scipy.linalg.solve_triangular(chol_p, chol_t, lower=True)
    trace_term = jnp.sum(y * y)

    logdet_p = 2.0 * jnp.sum(jnp.log(jnp.diag(chol_p)))
    logdet_t = 2.0 * jnp.sum(jnp.log(jnp.diag(chol_t)))
    return trace_term + (logdet_p - logdet_t) - float(n)
