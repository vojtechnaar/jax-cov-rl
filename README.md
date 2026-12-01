# jax-cov-rl — Dynamic Covariance Forecasting & RL Portfolio Control in JAX

A two-stage quantitative ML research project in **JAX**:

1. **Stage 1 — Custom Neural Covariance Forecaster (`SPD-CrossAttn`):**
   A permutation-equivariant Cross-Asset Attention network with a **Cholesky SPD output head** ($\hat{\Sigma}_{t+1} = L_t L_t^\top$) that forecasts dynamic multi-asset covariance/correlation matrices.
   - **Baselines:** Rolling Sample Covariance, EWMA (RiskMetrics), Ledoit-Wolf Shrinkage, and **DCC-GARCH**.
   - **Metrics:** Out-of-sample QLIKE loss, Frobenius error, correlation-breakdown error, and realized minimum-variance / hedging variance.

2. **Stage 2 — Pure-JAX RL Dynamic Hedging & Rebalancing (`PPO`):**
   From-scratch PPO compiled inside a single `jax.jit` + `vmap` + `lax.scan` loop across thousands of parallel episodes, learning dynamic no-trade bands and optimal rebalancing under transaction costs using Stage 1's live $\hat{\Sigma}_{t+1}$.
   - **Baselines:** Always-Rebalance (EWMA / DCC-GARCH), Always-Rebalance (Stage 1 NN), and Fixed No-Trade-Band heuristic.

## Project Layout
```text
jax-cov-rl/
├── pyproject.toml
├── data/                   # Downloaded & processed multi-asset datasets (gitignored)
├── src/jax_cov_rl/
│   ├── data.py             # Free historical multi-asset data loader & realized cov builder
│   ├── baselines.py        # Rolling, EWMA, Ledoit-Wolf, DCC-GARCH + evaluation metrics
│   ├── model.py            # Custom SPD Cross-Asset Attention network (JAX)
│   ├── train_cov.py        # Stage 1 training & walk-forward evaluation
│   ├── env.py              # Stage 2 pure-JAX vectorized hedging/rebalancing env
│   └── ppo.py              # Stage 2 from-scratch Pure-JAX PPO
└── scripts/                # Experiment runners & plotting
```

## Running on Northwestern MLDS DeepDish (`mlds-deepdish3`)
`mlds-deepdish3` GPUs `0`–`3` (RTX 2080 Ti, 11 GB VRAM, CUDA 13.0) are ideal for this project.
Always pin a single idle GPU and disable JAX full-VRAM preallocation on shared machines:

```bash
export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```
