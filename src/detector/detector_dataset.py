from pathlib import Path
import numpy as np
import pandas as pd

from src.detector.feature_engineering import (
    DATE_FORMAT,
    load_dataset,
    check_duplicates,
    filter_research_period,
    format_dates,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURE_DIR = PROJECT_ROOT / "data" / "processed" / "feature_engineered"
DETECTOR_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "detector"
DETECTOR_OUTPUT_FILE = "regime_detector_features.csv"


def _load_engineered_csv(filename, required_columns):
    """Load an existing feature-engineered CSV and parse its Date column."""
    file_path = FEATURE_DIR / filename
    if not file_path.exists():
        raise FileNotFoundError(f"Feature dataset not found: {file_path}")

    df = pd.read_csv(file_path)
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"{filename} is missing columns: {missing}")

    df["Date"] = pd.to_datetime(df["Date"], format=DATE_FORMAT, errors="coerce")
    if df["Date"].isna().any():
        raise ValueError(f"Invalid dates found in {filename}")

    return df.sort_values("Date").reset_index(drop=True)


def build_regime_detector_dataset():
    """Merge NIFTY 50 and India VIX features into a clean regime detector dataset."""
    DETECTOR_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load existing NIFTY features
    nifty_features = _load_engineered_csv(
        "nifty_features.csv",
        [
            "Date",
            "nifty_log_return",
            "nifty_volatility_5d",
            "nifty_volatility_20d",
            "nifty_momentum_5d",
            "nifty_momentum_20d",
            "nifty_high_low_range",
        ],
    )
    check_duplicates(nifty_features, ["Date"], "NIFTY features")

    # 2. Compute symmetric log volume change from cleaned NIFTY dataset
    # Using log((V_t + 1) / (V_{t-1} + 1)) avoids the hard -1.0 lower bound and
    # extreme unbounded right-tail spikes produced by raw pct_change() after
    # low-volume special NSE sessions (e.g., Diwali Muhurat / DR rehearsals).
    nifty_cleaned = load_dataset("nifty_cleaned.csv", ["Date", "Volume"])
    check_duplicates(nifty_cleaned, ["Date"], "NIFTY cleaned")
    prev_volume = nifty_cleaned["Volume"].shift(1)
    nifty_cleaned["nifty_volume_change"] = np.log(
        (nifty_cleaned["Volume"] + 1.0) / (prev_volume + 1.0)
    )

    rolling_vol_med = nifty_cleaned["Volume"].rolling(20, min_periods=5).median()
    low_vol_sessions = nifty_cleaned["Volume"] < 0.25 * rolling_vol_med
    if low_vol_sessions.any():
        flagged_dates = (
            nifty_cleaned.loc[low_vol_sessions, "Date"].dt.strftime(DATE_FORMAT).tolist()
        )
        print(
            f"Note: {len(flagged_dates)} unusually low-volume session(s) detected "
            f"(<25% of 20d median; e.g., special short sessions): {flagged_dates[:5]}"
        )

    # 3. Load existing India VIX features
    vix_features = _load_engineered_csv(
        "vix_features.csv",
        ["Date", "vix_daily_change", "vix_percentage_change"],
    )
    check_duplicates(vix_features, ["Date"], "VIX features")

    # 4. Align on common trading dates and retain complete feature rows
    merged = (
        nifty_features
        .merge(
            nifty_cleaned[["Date", "nifty_volume_change"]],
            on="Date",
            how="inner",
        )
        .merge(vix_features, on="Date", how="inner")
    )

    ordered_columns = [
        "Date",
        "nifty_log_return",
        "nifty_volatility_5d",
        "nifty_volatility_20d",
        "nifty_momentum_5d",
        "nifty_momentum_20d",
        "nifty_high_low_range",
        "nifty_volume_change",
        "vix_daily_change",
        "vix_percentage_change",
    ]

    result = merged[ordered_columns].copy()
    result = filter_research_period(result)
    result = result.dropna().sort_values("Date").reset_index(drop=True)
    result = format_dates(result)

    output_path = DETECTOR_OUTPUT_DIR / DETECTOR_OUTPUT_FILE
    result.to_csv(output_path, index=False)

    print(f"Regime detector dataset saved: {output_path}")
    print(f"Rows: {len(result):,}, Features: {len(ordered_columns) - 1}")
    print(f"Date range: {result['Date'].iloc[0]} to {result['Date'].iloc[-1]}")

    return result


if __name__ == "__main__":
    build_regime_detector_dataset()
