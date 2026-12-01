"""Run Stage 1 classical baselines (and later SPD-CrossAttn) with strict chronological splits."""

from __future__ import annotations

import argparse
from pathlib import Path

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


def run_classical_baselines(ds: CovarianceDataset) -> list[EvaluationReport]:
    """Tune simple classical hyperparams strictly on val split, then evaluate on test split."""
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
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1 covariance forecasting baselines.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DataConfig().dataset_path,
        help="Path to processed .npz dataset",
    )
    parser.add_argument(
        "--out-table",
        type=Path,
        default=Path("results/tables/stage1_baselines.md"),
        help="Output markdown table path",
    )
    args = parser.parse_args()

    ds = CovarianceDataset.load(args.dataset)
    print(
        f"Loaded {args.dataset}: {ds.num_steps} steps, {ds.num_assets} assets "
        f"(train={ds.train_end}, val={ds.val_end - ds.train_end}, test={ds.num_steps - ds.val_end})"
    )

    reports = run_classical_baselines(ds)
    table = format_markdown_table(reports)
    print("\n=== Stage 1 Out-of-Sample Test Results ===\n")
    print(table)

    args.out_table.parent.mkdir(parents=True, exist_ok=True)
    args.out_table.write_text(
        "# Stage 1 — Out-of-Sample Classical Baselines (Test Split)\n\n" + table + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved table to {args.out_table}")


if __name__ == "__main__":
    main()
