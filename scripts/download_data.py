"""Download 5m Binance Data Vision klines and build realized covariance datasets."""

from __future__ import annotations

import argparse
from pathlib import Path

from jax_cov_rl.config import DataConfig
from jax_cov_rl.data import build_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Binance klines & build dataset.")
    parser.add_argument("--interval", type=str, default="5m", help="Intraday bar interval (1m, 5m)")
    parser.add_argument("--start-month", type=str, default="2024-01", help="Start month (YYYY-MM)")
    parser.add_argument("--end-month", type=str, default="2025-12", help="End month (YYYY-MM)")
    parser.add_argument("--horizon", type=str, default="4h", help="Realized cov horizon (30min, 1h, 4h, 1D)")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    cfg = DataConfig(
        interval=args.interval,
        start_month=args.start_month,
        end_month=args.end_month,
        horizon=args.horizon,
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
    )
    print(
        f"Building dataset for {len(cfg.symbols)} assets "
        f"({cfg.interval} -> {cfg.horizon}, {cfg.start_month} to {cfg.end_month})..."
    )
    ds = build_dataset(cfg, download=True)
    print(f"Saved dataset to {cfg.dataset_path}")
    print(
        f"  Steps: {ds.num_steps} (train={ds.train_end}, "
        f"val={ds.val_end - ds.train_end}, test={ds.num_steps - ds.val_end})"
    )
    print(f"  Features: {ds.features.shape}, Covariances: {ds.covariances.shape}")


if __name__ == "__main__":
    main()
