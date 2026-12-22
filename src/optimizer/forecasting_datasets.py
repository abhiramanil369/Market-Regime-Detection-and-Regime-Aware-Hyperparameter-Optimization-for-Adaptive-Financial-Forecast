from pathlib import Path
import numpy as np
import pandas as pd

from src.detector import load_regime_history
from src.detector.feature_engineering import DATE_FORMAT, load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FORECAST_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "optimizer"

# Map clean config/study names -> Phase 1 canonical regime_label values
REGIME_STUDY_MAP = {
    "low_volatility": "Low_Volatility",
    "high_volatility": "High_Volatility",
    "trending": "Directional_Trending",
}

# Map clean config/study names -> Phase 1 GMM posterior probability columns
REGIME_PROB_COL_MAP = {
    "low_volatility": "prob_regime_0",
    "high_volatility": "prob_regime_1",
    "trending": "prob_regime_2",
}

VOL_EPS = 1e-6

# Image 2: Volatility prediction feature groups (scale-free where needed across 50 stocks)
VOLATILITY_FEATURES = [
    # A - NIFTY 50
    "nifty_log_return",
    "nifty_volatility_5d",
    "nifty_volatility_10d",
    "nifty_volatility_20d",
    "nifty_atr_pct_14",
    "nifty_bb_width_20d",
    "nifty_high_low_range",
    # B - Individual stocks
    "stock_log_return",
    "stock_volatility_5d",
    "stock_volatility_10d",
    "stock_volatility_20d",
    "stock_atr_pct_14",
    "stock_high_low_range",
    "stock_rel_volume_20d",
    "stock_volume_change",
    # C - India VIX
    "vix_close",
    "vix_percentage_change",
    "vix_close_lag_1d",
    "vix_close_lag_2d",
    "vix_close_lag_5d",
    "vix_rolling_mean_20d",
    "vix_rolling_vol_20d",
]

# Image 3: Stock return prediction feature groups (scale-free ratios for cross-sectional learning)
RETURN_FEATURES = [
    # A - NIFTY 50
    "nifty_log_return",
    "nifty_return_lag_1d",
    "nifty_return_lag_2d",
    "nifty_return_lag_5d",
    "nifty_sma_ratio_20d",
    "nifty_ema_ratio_20d",
    "nifty_rsi_14",
    "nifty_macd_pct",
    # B - Individual stocks
    "stock_log_return",
    "stock_return_lag_1d",
    "stock_return_lag_2d",
    "stock_return_lag_5d",
    "stock_sma_ratio_20d",
    "stock_ema_ratio_20d",
    "stock_rsi_14",
    "stock_macd_pct",
    "stock_volume_change",
    "stock_bb_position_20d",
    # C - India VIX
    "vix_close",
    "vix_percentage_change",
    "vix_close_lag_1d",
    "vix_close_lag_2d",
    "vix_close_lag_5d",
]

TASK_CONFIG = {
    "volatility": {
        "features": VOLATILITY_FEATURES,
        "target_col": "target_next_day_parkinson_vol",
        "model_target_col": "target_next_day_log_vol_ratio",
        "anchor_col": "stock_volatility_20d",
        "target_description": (
            "Next-day Parkinson OHLC range volatility modeled via scale-invariant "
            "log-ratio: ln((sigma_{t+1} + 1e-6) / (stock_volatility_20d + 1e-6))"
        ),
    },
    "stock_returns": {
        "features": RETURN_FEATURES,
        "target_col": "target_next_day_excess_log_return",
        "model_target_col": "target_next_day_excess_log_return",
        "raw_target_col": "target_next_day_log_return",
        "anchor_col": None,
        "objective": "reg:pseudohubererror",
        "huber_slope": 1.5,
        "winsorize_quantiles": [0.01, 0.99],
        "target_description": (
            "Next-day market-excess stock log return: "
            "ln(C_{t+1}/C_t) - ln(NIFTY_{t+1}/NIFTY_t) "
            "(trained with train-only 1%/99% winsorization and pseudo-Huber loss)"
        ),
    },
}


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder-smoothed RSI (14-period) computed strictly causally."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain > 0.0)), 100.0)
    rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain == 0.0)), 50.0)
    return rsi


def _compute_atr_pct(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Scale-free 14-period Wilder ATR normalized by Close price."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return atr / close


def _compute_macd_pct(close: pd.Series) -> pd.Series:
    """Scale-free MACD (EMA12 - EMA26) normalized by Close price."""
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    return (ema12 - ema26) / close


def _compute_bb_features(close: pd.Series, window: int = 20):
    """Return Bollinger Band Width (relative to SMA) and Band Position in [0, 1]."""
    sma = close.rolling(window).mean()
    std = close.rolling(window).std()
    upper = sma + 2.0 * std
    lower = sma - 2.0 * std
    band = (upper - lower).replace(0.0, np.nan)
    bb_width = band / sma.replace(0.0, np.nan)
    bb_pos = (close - lower) / band
    return bb_width, bb_pos


def _build_nifty_forecast_features() -> pd.DataFrame:
    df = load_dataset("nifty_cleaned.csv", ["Date", "Open", "High", "Low", "Close"])
    close = df["Close"]
    high = df["High"]
    low = df["Low"]

    ret = np.log(close / close.shift(1))
    bb_width, _ = _compute_bb_features(close, window=20)
    sma20 = close.rolling(20).mean()
    ema20 = close.ewm(span=20, adjust=False, min_periods=20).mean()

    out = pd.DataFrame(
        {
            "Date": df["Date"],
            "nifty_log_return": ret,
            "nifty_volatility_5d": ret.rolling(5).std(),
            "nifty_volatility_10d": ret.rolling(10).std(),
            "nifty_volatility_20d": ret.rolling(20).std(),
            "nifty_atr_pct_14": _compute_atr_pct(high, low, close, period=14),
            "nifty_bb_width_20d": bb_width,
            "nifty_high_low_range": (high - low) / close,
            "nifty_return_lag_1d": ret.shift(1),
            "nifty_return_lag_2d": ret.shift(2),
            "nifty_return_lag_5d": ret.shift(5),
            "nifty_sma_ratio_20d": close / sma20 - 1.0,
            "nifty_ema_ratio_20d": close / ema20 - 1.0,
            "nifty_rsi_14": _compute_rsi(close, period=14),
            "nifty_macd_pct": _compute_macd_pct(close),
            "nifty_fwd_1d_log_return": np.log(close.shift(-1) / close),
        }
    )
    return out


def _build_vix_forecast_features() -> pd.DataFrame:
    df = load_dataset("vix_cleaned.csv", ["Date", "Close"])
    close = df["Close"]
    vix_pct = close.pct_change(fill_method=None) * 100.0

    out = pd.DataFrame(
        {
            "Date": df["Date"],
            "vix_close": close,
            "vix_percentage_change": vix_pct,
            "vix_close_lag_1d": close.shift(1),
            "vix_close_lag_2d": close.shift(2),
            "vix_close_lag_5d": close.shift(5),
            "vix_rolling_mean_20d": close.rolling(20).mean(),
            "vix_rolling_vol_20d": vix_pct.rolling(20).std(),
        }
    )
    return out


def _build_single_stock_features(group: pd.DataFrame) -> pd.DataFrame:
    symbol = group["Symbol"].iloc[0]
    g = group.sort_values("Date").copy()
    close = g["Close"]
    high = g["High"]
    low = g["Low"]
    volume = g["Volume"]

    ret = np.log(close / close.shift(1))
    _, bb_pos = _compute_bb_features(close, window=20)
    sma20 = close.rolling(20).mean()
    ema20 = close.ewm(span=20, adjust=False, min_periods=20).mean()
    rolling_vol20 = volume.rolling(20).mean()
    # Symmetric log volume change avoids raw pct_change() right-tail explosions
    vol_change = np.log((volume + 1.0) / (volume.shift(1) + 1.0))
    # Relative volume ratio normalizes trading activity across differently sized stocks
    rel_vol20 = np.log((volume + 1.0) / (rolling_vol20 + 1.0))

    # Strictly 1-day-ahead targets (computed inside each stock independently)
    next_high = high.shift(-1)
    next_low = low.shift(-1)
    next_close = close.shift(-1)
    parkinson_factor = 1.0 / (2.0 * np.sqrt(np.log(2.0)))
    stock_vol_20d = ret.rolling(20).std()
    target_parkinson_vol = np.log(next_high / next_low) * parkinson_factor
    target_log_vol_ratio = np.log(
        (target_parkinson_vol + VOL_EPS) / (stock_vol_20d + VOL_EPS)
    )
    target_log_return = np.log(next_close / close)

    return pd.DataFrame(
        {
            "Date": g["Date"],
            "Symbol": symbol,
            "target_date": g["Date"].shift(-1),
            "stock_log_return": ret,
            "stock_volatility_5d": ret.rolling(5).std(),
            "stock_volatility_10d": ret.rolling(10).std(),
            "stock_volatility_20d": stock_vol_20d,
            "stock_atr_pct_14": _compute_atr_pct(high, low, close, period=14),
            "stock_high_low_range": (high - low) / close,
            "stock_rel_volume_20d": rel_vol20,
            "stock_volume_change": vol_change,
            "stock_return_lag_1d": ret.shift(1),
            "stock_return_lag_2d": ret.shift(2),
            "stock_return_lag_5d": ret.shift(5),
            "stock_sma_ratio_20d": close / sma20 - 1.0,
            "stock_ema_ratio_20d": close / ema20 - 1.0,
            "stock_rsi_14": _compute_rsi(close, period=14),
            "stock_macd_pct": _compute_macd_pct(close),
            "stock_bb_position_20d": bb_pos,
            "target_next_day_parkinson_vol": target_parkinson_vol,
            "target_next_day_log_vol_ratio": target_log_vol_ratio,
            "target_next_day_log_return": target_log_return,
        }
    )


def _build_stock_forecast_features() -> pd.DataFrame:
    df = load_dataset(
        "stocks_cleaned.csv",
        ["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"],
    )
    parts = [_build_single_stock_features(grp) for _, grp in df.groupby("Symbol", sort=True)]
    return pd.concat(parts, ignore_index=True)


def build_forecasting_datasets(save_csv: bool = False) -> dict[str, pd.DataFrame]:
    """
    Build clean, leakage-free forecasting datasets for both prediction tasks:
      - 'volatility': next-day Parkinson OHLC range volatility
      - 'stock_returns': next-day stock log return

    Enforces a strict split-boundary purge: rows whose t+1 target_date falls
    in a different split than Date are dropped so zero future target information
    crosses from train -> val or val -> test.
    """
    nifty_df = _build_nifty_forecast_features()
    vix_df = _build_vix_forecast_features()
    stocks_df = _build_stock_forecast_features()
    regimes_df = load_regime_history(parse_dates=True)

    date_to_split = regimes_df[["Date", "split"]].rename(
        columns={"Date": "target_date", "split": "target_split"}
    )

    merged = (
        stocks_df.merge(nifty_df, on="Date", how="inner")
        .merge(vix_df, on="Date", how="inner")
        .merge(
            regimes_df[
                [
                    "Date",
                    "split",
                    "regime_id",
                    "regime_label",
                    "regime_confidence",
                    "prob_regime_0",
                    "prob_regime_1",
                    "prob_regime_2",
                    "model_version",
                ]
            ],
            on="Date",
            how="inner",
        )
        .merge(date_to_split, on="target_date", how="inner")
    )

    # Purge boundary rows whose t+1 target crosses into the next split
    before_purge = len(merged)
    merged = merged.loc[merged["split"] == merged["target_split"]].copy()
    purged_rows = before_purge - len(merged)
    if purged_rows > 0:
        print(f"Boundary purge: dropped {purged_rows:,} row(s) whose t+1 target crossed a split boundary.")

    merged["target_next_day_excess_log_return"] = (
        merged["target_next_day_log_return"] - merged["nifty_fwd_1d_log_return"]
    )
    merged = merged.sort_values(["Date", "Symbol"]).reset_index(drop=True)

    datasets = {}
    meta_cols = [
        "Date",
        "Symbol",
        "target_date",
        "split",
        "regime_id",
        "regime_label",
        "regime_confidence",
        "prob_regime_0",
        "prob_regime_1",
        "prob_regime_2",
        "model_version",
    ]
    for task_name, cfg in TASK_CONFIG.items():
        target_cols = [cfg["target_col"]]
        if cfg["model_target_col"] != cfg["target_col"]:
            target_cols.append(cfg["model_target_col"])
        raw_tc = cfg.get("raw_target_col")
        if raw_tc and raw_tc not in target_cols:
            target_cols.append(raw_tc)
        cols = [*meta_cols, *cfg["features"], *target_cols]
        sub = merged[cols].copy()
        num_cols = [*cfg["features"], *target_cols]
        sub[num_cols] = sub[num_cols].replace([np.inf, -np.inf], np.nan)
        sub = sub.dropna(subset=num_cols).reset_index(drop=True)
        datasets[task_name] = sub

        if save_csv:
            FORECAST_DATA_DIR.mkdir(parents=True, exist_ok=True)
            out_path = FORECAST_DATA_DIR / f"{task_name}_forecast_dataset.csv"
            save_df = sub.copy()
            save_df["Date"] = save_df["Date"].dt.strftime(DATE_FORMAT)
            save_df["target_date"] = save_df["target_date"].dt.strftime(DATE_FORMAT)
            save_df.to_csv(out_path, index=False)
            print(f"Saved {task_name} forecasting dataset: {out_path} ({len(save_df):,} rows)")

    return datasets
