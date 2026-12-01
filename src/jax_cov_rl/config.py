"""Shared project constants, asset universe, and experiment configurations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_SYMBOLS: tuple[str, ...] = (
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "ADAUSDT",
    "DOGEUSDT",
    "DOTUSDT",
)

FEATURE_NAMES: tuple[str, ...] = (
    "log_return",
    "realized_vol",
    "log_realized_var",
    "parkinson_vol",
    "log_quote_volume",
    "log_num_trades",
    "order_flow_imbalance",
    "cross_asset_dispersion",
    "avg_corr_with_market",
)


@dataclass(frozen=True)
class DataConfig:
    """Configuration for downloading and constructing realized covariance datasets."""

    symbols: tuple[str, ...] = DEFAULT_SYMBOLS
    interval: str = "5m"
    horizon: str = "4h"
    start_month: str = "2024-01"
    end_month: str = "2025-12"
    train_frac: float = 0.60
    val_frac: float = 0.20
    test_frac: float = 0.20
    cov_eps: float = 1e-8
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")

    def __post_init__(self) -> None:
        total = self.train_frac + self.val_frac + self.test_frac
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split fractions must sum to 1.0, got {total}")

    @property
    def dataset_path(self) -> Path:
        return self.processed_dir / (
            f"crypto_{len(self.symbols)}assets_{self.interval}_to_{self.horizon}_"
            f"{self.start_month}_to_{self.end_month}.npz"
        )
