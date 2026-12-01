# Project Context — `jax-cov-rl` (CovAttn-RL)

## Goal & Why We're Building This
This is a quant-research / ML portfolio project for Vojtech Naar (MS MLDS @ Northwestern, targeting Summer 2027 Quant Research, Quant Trading, and ML internships).

- **Why this problem (not naive price prediction):** Predicting raw asset returns is mostly noise, but **realized volatility and cross-asset correlations are genuinely predictable**—and classical statistical models (Rolling Window, EWMA, Ledoit-Wolf, DCC-GARCH) are backward-looking and slow to adapt during regime shifts and correlation breakdowns.
- **Why two stages (Supervised JAX NN + Pure-JAX RL):**
  - **Stage 1 (Supervised):** Use `jax.grad` directly where exact realized covariance targets exist—design a custom **Permutation-Equivariant Cross-Asset Attention Network** with a **Cholesky SPD head** ($\hat{\Sigma}_{t+1} = L_t L_t^\top$) that beats classical covariance/correlation forecasters out-of-sample.
  - **Stage 2 (RL):** Once you have $\hat{\Sigma}_{t+1}$, turning forecasted covariances into actual rebalancing/hedging trades under **transaction costs** is a true sequential control problem (today's trade changes tomorrow's starting holdings and future fee drag). Train a **from-scratch Pure-JAX PPO** agent (`jit` + `vmap` + `lax.scan`) to learn dynamic no-trade bands and optimal hedging.
- **Why JAX:** Demonstrates production-grade JAX (`jit`, `vmap`, `lax.scan`, `grad`, Equinox, Optax) and avoids the Python/CPU environment bottleneck of standard PyTorch+Gym RL.

---

## Stage 1 — Dynamic Covariance & Correlation Forecasting
- **Data:** 10 liquid correlated crypto pairs (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `BNBUSDT`, `XRPUSDT`, `AVAXUSDT`, `LINKUSDT`, `ADAUSDT`, `DOGEUSDT`, `DOTUSDT`) from free **Binance Data Vision** (`data.binance.vision`, no API key). Use 5-minute klines (12–24 months) to compute clean hourly/4h/daily **realized covariance matrices** $\Sigma_t$ and intraday features (returns, realized vol, volume, high-low range, cross-asset dispersion).
- **Strict Evaluation Hygiene:** Chronological train / validation / test splits only (e.g. 60% / 20% / 20% or walk-forward). Zero lookahead leakage in normalization, shrinkage, or hyperparameter tuning.
- **Classical Baselines (`baselines.py`):**
  1. Rolling Sample Covariance
  2. EWMA (RiskMetrics)
  3. Ledoit-Wolf Shrinkage
  4. **DCC-GARCH** (via `arch` or clean two-step GARCH(1,1) + DCC estimation)
- **Custom Neural Network (`model.py`, Equinox):**
  - Shared per-asset temporal encoder (1D Causal Conv or GRU via `jax.vmap` over assets)
  - Permutation-equivariant **Cross-Asset Multi-Head Attention** (learns dynamic cross-asset lead-lag & correlation structure)
  - **Cholesky SPD Output Head:** Predicts lower-triangular $L_t$ with strictly positive diagonal ($\text{softplus}(\cdot) + \epsilon$) so $\hat{\Sigma}_{t+1} = L_t L_t^\top$ is guaranteed symmetric positive definite.
- **Loss & Metrics:**
  - Primary loss: **QLIKE / Gaussian Negative Log-Likelihood** on realized covariance $\Sigma_{t+1}$
  - Metrics: Out-of-sample QLIKE, Frobenius norm error (covariance & correlation), error during **top-10% volatility/correlation-breakdown periods**, and realized out-of-sample **Global Minimum Variance (GMV) portfolio volatility**.

---

## Stage 2 — Pure-JAX RL Dynamic Hedging & Rebalancing
- **Environment (`env.py`, pure JAX):** Vectorized multi-asset portfolio / dynamic-hedging MDP running 4,096+ parallel episodes via `jax.vmap` + `lax.scan`.
  - **State:** Current portfolio/hedge weights $w_t$, Stage 1's forecasted $\hat{\Sigma}_{t+1}$ (and GMV/hedge target weights + correlation-change signals), recent volatility, and transaction cost rate $c$.
  - **Action:** Continuous target weight adjustment $\Delta w_t$.
  - **Reward:** Negative realized portfolio variance (or risk-adjusted PnL) minus proportional transaction costs $c \|\Delta w_t\|_1$.
- **RL Algorithm (`ppo.py`):** From-scratch **PPO** in JAX (GAE, clipped surrogate objective, value loss, entropy bonus) compiled end-to-end inside `jax.jit` + `lax.scan`. No black-box RL libraries.
- **Benchmarks:**
  1. Always-rebalance using EWMA / DCC-GARCH
  2. Always-rebalance using Stage 1 `SPD-CrossAttn` *(isolates exact value added by RL)*
  3. Fixed threshold no-trade-band heuristic
  4. Pure-JAX PPO agent (plus steps/sec throughput benchmark vs. CPU/Python loop)

---

## Compute & Workflow Conventions
- **Local machine:** MacBook Pro (code editing, unit tests, small CPU sanity checks).
- **GPU cluster:** Northwestern MLDS **`mlds-deepdish3`** (RTX 2080 Ti GPUs `0`–`3`, 11 GB VRAM each, CUDA 13.0). Always run with:
  ```bash
  export CUDA_VISIBLE_DEVICES=0
  export XLA_PYTHON_CLIENT_PREALLOCATE=false
  ```
- **Engineering standards:** Clean modular `src/jax_cov_rl/` package, fixed random seeds, unit tests verifying SPD guarantees and zero data leakage, reproducible scripts generating markdown tables and publication-quality matplotlib plots.
