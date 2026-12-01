"""Stage 1 data pipeline: Binance Data Vision downloader & realized covariance builder."""

from __future__ import annotations

import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests

from jax_cov_rl.config import DEFAULT_SYMBOLS, FEATURE_NAMES, DataConfig

BINANCE_VISION_BASE = "https://data.binance.vision/data/spot/monthly/klines"

KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "num_trades",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
]


@dataclass
class CovarianceDataset:
    """Aligned multi-asset realized covariance dataset."""

    timestamps: np.ndarray  # (T,) int64 UTC nanoseconds
    symbols: tuple[str, ...]  # length N
    feature_names: tuple[str, ...]  # length F
    features: np.ndarray  # (T, N, F) float32
    returns: np.ndarray  # (T, N) float32 block log returns
    covariances: np.ndarray  # (T, N, N) float32 realized covariance matrices (SPD)
    train_end: int
    val_end: int

    @property
    def num_steps(self) -> int:
        return int(self.covariances.shape[0])

    @property
    def num_assets(self) -> int:
        return int(self.covariances.shape[1])

    @property
    def num_features(self) -> int:
        return int(self.features.shape[2])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            timestamps=self.timestamps,
            symbols=np.array(self.symbols),
            feature_names=np.array(self.feature_names),
            features=self.features,
            returns=self.returns,
            covariances=self.covariances,
            train_end=np.int64(self.train_end),
            val_end=np.int64(self.val_end),
        )

    @classmethod
    def load(cls, path: Path) -> "CovarianceDataset":
        data = np.load(path, allow_pickle=False)
        return cls(
            timestamps=data["timestamps"],
            symbols=tuple(str(s) for s in data["symbols"]),
            feature_names=tuple(str(f) for f in data["feature_names"]),
            features=data["features"].astype(np.float32),
            returns=data["returns"].astype(np.float32),
            covariances=data["covariances"].astype(np.float32),
            train_end=int(data["train_end"]),
            val_end=int(data["val_end"]),
        )


def iter_months(start_month: str, end_month: str) -> list[str]:
    """Generate inclusive list of YYYY-MM strings from start_month to end_month."""
    start = pd.Period(start_month, freq="M")
    end = pd.Period(end_month, freq="M")
    if start > end:
        raise ValueError(f"start_month {start_month} > end_month {end_month}")
    return [str(p) for p in pd.period_range(start, end, freq="M")]


def _parse_open_time(series: pd.Series) -> pd.DatetimeIndex:
    """Parse Binance open_time handling both ms (pre-2025) and us (2025+) timestamps."""
    vals = series.astype(np.int64).to_numpy()
    # Milliseconds since epoch are ~1.7e12; microseconds are ~1.7e15
    is_micro = vals > 10**14
    ns = np.where(is_micro, vals * 1_000, vals * 1_000_000)
    return pd.to_datetime(ns, unit="ns", utc=True)


def download_month_klines(
    symbol: str,
    interval: str,
    month: str,
    raw_dir: Path,
    timeout: int = 30,
) -> Path:
    """Download and cache a single monthly kline parquet file from Binance Data Vision."""
    out_dir = raw_dir / symbol
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / f"{symbol}-{interval}-{month}.parquet"
    if parquet_path.exists():
        return parquet_path

    url = f"{BINANCE_VISION_BASE}/{symbol}/{interval}/{symbol}-{interval}-{month}.zip"
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        csv_name = zf.namelist()[0]
        with zf.open(csv_name) as f:
            df = pd.read_csv(f, header=None, names=KLINE_COLUMNS)

    df["timestamp"] = _parse_open_time(df["open_time"])
    keep_cols = [
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "num_trades",
        "taker_buy_quote",
    ]
    df = df[keep_cols].copy()
    for col in keep_cols[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    df.to_parquet(parquet_path, index=False)
    return parquet_path


def load_symbol_klines(
    symbol: str,
    interval: str,
    months: Iterable[str],
    raw_dir: Path,
    download: bool = True,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Load and concatenate monthly klines for a single symbol."""
    month_list = list(months)

    def _get_path(month: str) -> Path:
        path = raw_dir / symbol / f"{symbol}-{interval}-{month}.parquet"
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"Missing raw kline file: {path}")
            path = download_month_klines(symbol, interval, month, raw_dir)
        return path

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        paths = list(pool.map(_get_path, month_list))

    frames = [pd.read_parquet(p) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    df = df.set_index("timestamp")
    return df


def align_panel(
    symbol_frames: dict[str, pd.DataFrame],
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS,
    interval: str = "5m",
) -> dict[str, pd.DataFrame]:
    """Align all symbols onto a common regular UTC grid with forward-filled prices."""
    freq = interval.replace("m", "min")
    start = max(df.index.min() for df in symbol_frames.values())
    end = min(df.index.max() for df in symbol_frames.values())
    grid = pd.date_range(start=start, end=end, freq=freq, tz="UTC")

    fields = ["open", "high", "low", "close", "quote_volume", "num_trades", "taker_buy_quote"]
    panel: dict[str, pd.DataFrame] = {}
    for field in fields:
        cols = {}
        for sym in symbols:
            s = symbol_frames[sym][field].reindex(grid)
            if field in ("open", "high", "low", "close"):
                s = s.ffill().bfill()
            else:
                s = s.fillna(0.0)
            cols[sym] = s
        panel[field] = pd.DataFrame(cols, index=grid)
    return panel


def compute_realized_covariance_dataset(
    panel: dict[str, pd.DataFrame],
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS,
    horizon: str = "4h",
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    cov_eps: float = 1e-8,
) -> CovarianceDataset:
    """Aggregate intraday 5m panel into horizon realized covariance matrices and features.

    Strictly causal: all features and realized covariance for block b use only intraday
    bars inside block b. For forecasting, features up to block t predict covariances[t + 1].
    """
    close = panel["close"][list(symbols)]
    high = panel["high"][list(symbols)]
    low = panel["low"][list(symbols)]
    quote_vol = panel["quote_volume"][list(symbols)]
    num_trades = panel["num_trades"][list(symbols)]
    taker_buy_quote = panel["taker_buy_quote"][list(symbols)]

    # 5m log returns (first bar has NaN -> drop it before grouping)
    log_ret = np.log(close / close.shift(1)).iloc[1:]
    high = high.iloc[1:]
    low = low.iloc[1:]
    quote_vol = quote_vol.iloc[1:]
    num_trades = num_trades.iloc[1:]
    taker_buy_quote = taker_buy_quote.iloc[1:]

    # Group into complete horizon blocks
    block_ids = log_ret.index.floor(horizon)
    counts = log_ret.groupby(block_ids).size()
    expected_bars = int(counts.mode().iloc[0])
    valid_blocks = counts[counts == expected_bars].index

    n_blocks = len(valid_blocks)
    n_assets = len(symbols)
    n_features = len(FEATURE_NAMES)

    features = np.zeros((n_blocks, n_assets, n_features), dtype=np.float32)
    returns = np.zeros((n_blocks, n_assets), dtype=np.float32)
    covariances = np.zeros((n_blocks, n_assets, n_assets), dtype=np.float32)

    ret_groups = log_ret.groupby(block_ids)
    high_groups = high.groupby(block_ids)
    low_groups = low.groupby(block_ids)
    qvol_groups = quote_vol.groupby(block_ids)
    trades_groups = num_trades.groupby(block_ids)
    taker_groups = taker_buy_quote.groupby(block_ids)

    eye = np.eye(n_assets, dtype=np.float64)
    parkinson_denom = 4.0 * np.log(2.0)

    for idx, blk in enumerate(valid_blocks):
        r = ret_groups.get_group(blk).to_numpy(dtype=np.float64)  # (K, N)
        h = high_groups.get_group(blk).to_numpy(dtype=np.float64)
        lo = low_groups.get_group(blk).to_numpy(dtype=np.float64)
        qv = qvol_groups.get_group(blk).to_numpy(dtype=np.float64)
        tr = trades_groups.get_group(blk).to_numpy(dtype=np.float64)
        tb = taker_groups.get_group(blk).to_numpy(dtype=np.float64)

        # Realized covariance: sum_k r_k r_k^T + eps * I
        cov = r.T @ r + cov_eps * eye
        cov = 0.5 * (cov + cov.T)

        diag_var = np.diag(cov)
        rvol = np.sqrt(np.maximum(diag_var, cov_eps))
        corr = cov / np.outer(rvol, rvol)
        corr = np.clip(corr, -1.0, 1.0)
        avg_corr = (corr.sum(axis=1) - 1.0) / max(n_assets - 1, 1)

        block_ret = r.sum(axis=0)
        hl_ratio = np.log(np.maximum(h, 1e-12) / np.maximum(lo, 1e-12))
        parkinson_vol = np.sqrt(np.maximum(np.sum(hl_ratio**2, axis=0) / parkinson_denom, cov_eps))

        sum_qv = np.sum(qv, axis=0)
        sum_tr = np.sum(tr, axis=0)
        sum_tb = np.sum(tb, axis=0)
        ofi = (2.0 * sum_tb - sum_qv) / (sum_qv + 1e-12)
        ofi = np.clip(ofi, -1.0, 1.0)

        # Cross-asset dispersion: mean cross-sectional std of 5m returns in this block
        cs_disp = float(np.mean(np.std(r, axis=1)))
        disp_vec = np.full(n_assets, cs_disp, dtype=np.float64)

        covariances[idx] = cov.astype(np.float32)
        returns[idx] = block_ret.astype(np.float32)
        features[idx, :, 0] = block_ret
        features[idx, :, 1] = rvol
        features[idx, :, 2] = np.log(diag_var + cov_eps)
        features[idx, :, 3] = parkinson_vol
        features[idx, :, 4] = np.log1p(np.maximum(sum_qv, 0.0))
        features[idx, :, 5] = np.log1p(np.maximum(sum_tr, 0.0))
        features[idx, :, 6] = ofi
        features[idx, :, 7] = disp_vec
        features[idx, :, 8] = avg_corr

    train_end = int(n_blocks * train_frac)
    val_end = int(n_blocks * (train_frac + val_frac))
    timestamps = valid_blocks.asi8.astype(np.int64)

    return CovarianceDataset(
        timestamps=timestamps,
        symbols=tuple(symbols),
        feature_names=FEATURE_NAMES,
        features=features,
        returns=returns,
        covariances=covariances,
        train_end=train_end,
        val_end=val_end,
    )


def fit_feature_scaler(train_features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit zero-leakage per-feature mean & std on training split only (shared across assets).

    Sharing mean/std across assets preserves permutation equivariance.
    """
    mean = train_features.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    std = train_features.std(axis=(0, 1), keepdims=True).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return mean, std


def transform_features(
    features: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Standardize features using training-only scaler."""
    return ((features - mean) / std).astype(np.float32)


def build_dataset(cfg: DataConfig, download: bool = True) -> CovarianceDataset:
    """End-to-end download, alignment, realized covariance construction, and caching."""
    months = iter_months(cfg.start_month, cfg.end_month)
    symbol_frames: dict[str, pd.DataFrame] = {}
    for sym in cfg.symbols:
        symbol_frames[sym] = load_symbol_klines(
            symbol=sym,
            interval=cfg.interval,
            months=months,
            raw_dir=cfg.raw_dir,
            download=download,
        )

    panel = align_panel(symbol_frames, symbols=cfg.symbols, interval=cfg.interval)
    dataset = compute_realized_covariance_dataset(
        panel=panel,
        symbols=cfg.symbols,
        horizon=cfg.horizon,
        train_frac=cfg.train_frac,
        val_frac=cfg.val_frac,
        cov_eps=cfg.cov_eps,
    )
    dataset.save(cfg.dataset_path)
    return dataset
