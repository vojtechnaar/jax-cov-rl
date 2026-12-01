"""Run Stage 1 classical baselines and train/evaluate SPD-CrossAttn."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from jax_cov_rl.baselines import (
    EvaluationReport,
    evaluate_forecasts,
    forecast_dcc_garch,
    forecast_ewma,
    forecast_ledoit_wolf,
    forecast_rolling,
    format_markdown_table,
)
from jax_cov_rl.config import DataConfig
from jax_cov_rl.data import CovarianceDataset
from jax_cov_rl.train_cov import TrainCovConfig, train_spd_crossattn


def run_classical_baselines(
    ds: CovarianceDataset,
) -> tuple[list[EvaluationReport], dict[str, np.ndarray]]:
    """Tune classical hyperparams strictly on val split, then evaluate on test split."""
    val_slice = slice(ds.train_end, ds.val_end)
    test_slice = slice(ds.val_end, ds.num_steps)
    true_val = ds.covariances[val_slice]
    true_test = ds.covariances[test_slice]

    # 1. Rolling Sample Covariance (tune window on val)
    best_win, best_win_qlike = 20, float("inf")
    for w in (6, 12, 20, 40, 60):
        pred = forecast_rolling(ds.covariances, window=w)
        rep = evaluate_forecasts(f"Rolling(W={w})", pred[val_slice], true_val)
        if rep.qlike < best_win_qlike:
            best_win, best_win_qlike = w, rep.qlike
    rolling_pred = forecast_rolling(ds.covariances, window=best_win)

    # 2. EWMA / RiskMetrics (tune decay on val)
    best_lam, best_lam_qlike = 0.94, float("inf")
    for lam in (0.70, 0.80, 0.85, 0.90, 0.94, 0.97):
        pred = forecast_ewma(ds.covariances, decay=lam)
        rep = evaluate_forecasts(f"EWMA(λ={lam})", pred[val_slice], true_val)
        if rep.qlike < best_lam_qlike:
            best_lam, best_lam_qlike = lam, rep.qlike
    ewma_pred = forecast_ewma(ds.covariances, decay=best_lam)

    # 3. Ledoit-Wolf Shrinkage on rolling returns (tune window on val)
    best_lw_win, best_lw_qlike = 60, float("inf")
    for w in (30, 60, 120, 180):
        pred = forecast_ledoit_wolf(ds.returns, window=w)
        rep = evaluate_forecasts(f"Ledoit-Wolf(W={w})", pred[val_slice], true_val)
        if rep.qlike < best_lw_qlike:
            best_lw_win, best_lw_qlike = w, rep.qlike
    lw_pred = forecast_ledoit_wolf(ds.returns, window=best_lw_win)

    # 4. Two-step Engle DCC-GARCH(1,1) (fitted strictly on train split)
    dcc_pred = forecast_dcc_garch(ds.returns, train_end=ds.train_end)

    reports = [
        evaluate_forecasts(f"Rolling RCov (W={best_win})", rolling_pred[test_slice], true_test),
        evaluate_forecasts(f"EWMA (λ={best_lam:.2f})", ewma_pred[test_slice], true_test),
        evaluate_forecasts(f"Ledoit-Wolf (W={best_lw_win})", lw_pred[test_slice], true_test),
        evaluate_forecasts("DCC-GARCH(1,1)", dcc_pred[test_slice], true_test),
    ]
    preds = {
        "rolling": rolling_pred,
        "ewma": ewma_pred,
        "ledoit_wolf": lw_pred,
        "dcc_garch": dcc_pred,
    }
    return reports, preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1 covariance forecasting benchmark.")
    parser.add_argument("--dataset", type=Path, default=DataConfig().dataset_path)
    parser.add_argument("--baselines-only", action="store_true", help="Skip SPD-CrossAttn training")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lookback", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-table", type=Path, default=Path("results/tables/stage1_results.md"))
    parser.add_argument("--out-preds", type=Path, default=Path("results/stage1_preds.npz"))
    args = parser.parse_args()

    ds = CovarianceDataset.load(args.dataset)
    print(
        f"Loaded {args.dataset}: {ds.num_steps} steps, {ds.num_assets} assets "
        f"(train={ds.train_end}, val={ds.val_end - ds.train_end}, test={ds.num_steps - ds.val_end})"
    )

    reports, preds = run_classical_baselines(ds)

    if not args.baselines_only:
        print("\nTraining Stage 1 SPD-CrossAttn...")
        cfg = TrainCovConfig(
            lookback=args.lookback,
            hidden_dim=args.hidden_dim,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            seed=args.seed,
        )
        _, nn_preds, _ = train_spd_crossattn(
            ds,
            cfg=cfg,
            checkpoint_path=Path("results/checkpoints/spd_crossattn.eqx"),
        )
        test_slice = slice(ds.val_end, ds.num_steps)
        reports.append(
            evaluate_forecasts("SPD-CrossAttn (Ours)", nn_preds[test_slice], ds.covariances[test_slice])
        )
        preds["spd_crossattn"] = nn_preds

    table = format_markdown_table(reports)
    print("\n=== Stage 1 Out-of-Sample Test Results ===\n")
    print(table)

    args.out_table.parent.mkdir(parents=True, exist_ok=True)
    args.out_table.write_text(
        "# Stage 1 — Out-of-Sample Covariance Forecasting Results (Test Split)\n\n" + table + "\n",
        encoding="utf-8",
    )
    args.out_preds.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_preds, **preds)
    print(f"\nSaved table to {args.out_table} and forecasts to {args.out_preds}")


if __name__ == "__main__":
    main()
