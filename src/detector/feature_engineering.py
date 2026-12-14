
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Input directory: cleaned datasets
INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "cleaned"

# Output directory: feature-engineered datasets
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "feature_engineered"

# Automatically create output directory
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = pd.Timestamp("2016-12-12")
END_DATE = pd.Timestamp("2026-12-10")

DATE_FORMAT = "%d-%m-%Y"


# ============================================================
# COMMON DATA LOADING AND VALIDATION
# ============================================================

def load_dataset(filename, required_columns):
    """
    Load a cleaned CSV, parse dates, validate required columns,
    and sort chronologically.
    """

    file_path = INPUT_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)

    # Normalize column names
    df.columns = (
        df.columns
        .str.strip()
        .str.replace("\ufeff", "", regex=False)
        .str.lower()
    )

    # Convert standard column names to title case
    df.columns = [
        col.title() if col != "Symbol" else col
        for col in df.columns
    ]
    # Validate required columns
    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{filename} is missing columns: {missing_columns}"
        )

    # Handle mixed date formats
    try:
        df["Date"] = pd.to_datetime(
            df["Date"],
            format="mixed",
            dayfirst=True,
            errors="coerce"
        )
    except (TypeError, ValueError):
        df["Date"] = pd.to_datetime(
            df["Date"],
            dayfirst=True,
            errors="coerce"
        )

    if df["Date"].isna().any():
        raise ValueError(
            f"Invalid dates found in {filename}"
        )

    # Convert numerical columns
    numerical_columns = [
        col for col in required_columns
        if col not in ["Date", "Symbol"]
    ]

    for col in numerical_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    if df[numerical_columns].isna().any().any():
        raise ValueError(
            f"Missing or non-numeric values found in {filename}"
        )

    # Sort chronologically
    sort_columns = ["Date"]

    if "Symbol" in df.columns:
        sort_columns.append("Symbol")

    df = df.sort_values(sort_columns).reset_index(drop=True)

    return df


def check_duplicates(df, columns, dataset_name):
    """Check for duplicate observations."""

    duplicates = df.duplicated(subset=columns)

    if duplicates.any():
        raise ValueError(
            f"{dataset_name}: {duplicates.sum()} duplicate records found."
        )


def filter_research_period(df):
    """Retain only the required research period."""

    return df[
        (df["Date"] >= START_DATE) &
        (df["Date"] <= END_DATE)
    ].copy()


def format_dates(df):
    """Convert dates to DD-MM-YYYY."""

    df["Date"] = df["Date"].dt.strftime(DATE_FORMAT)

    return df


# ============================================================
# 1. NIFTY 50 FEATURE ENGINEERING
# ============================================================

def engineer_nifty_features():

    print("\nProcessing NIFTY 50 dataset...")

    df = load_dataset(
        "nifty_cleaned.csv",
        ["Date", "Open", "High", "Low", "Close"]
    )

    check_duplicates(df, ["Date"], "NIFTY 50")

    close = df["Close"]

    # 1. Daily log return
    df["nifty_log_return"] = np.log(
        close / close.shift(1)
    )

    # 2. Five-day rolling volatility
    df["nifty_volatility_5d"] = (
        df["nifty_log_return"]
        .rolling(window=5)
        .std()
    )

    # 3. Twenty-day rolling volatility
    df["nifty_volatility_20d"] = (
        df["nifty_log_return"]
        .rolling(window=20)
        .std()
    )

    # 4. Five-day momentum
    df["nifty_momentum_5d"] = (
        close / close.shift(5) - 1
    )

    # 5. Twenty-day momentum
    df["nifty_momentum_20d"] = (
        close / close.shift(20) - 1
    )

    # 6. High-low range
    df["nifty_high_low_range"] = (
        (df["High"] - df["Low"]) / close
    )

    feature_columns = [
        "Date",
        "nifty_log_return",
        "nifty_volatility_5d",
        "nifty_volatility_20d",
        "nifty_momentum_5d",
        "nifty_momentum_20d",
        "nifty_high_low_range"
    ]

    result = df[feature_columns].copy()

    result = filter_research_period(result)
    result = format_dates(result)

    output_path = OUTPUT_DIR / "nifty_features.csv"
    result.to_csv(output_path, index=False)

    print(f"NIFTY 50 features saved: {output_path}")
    print(f"Records: {len(result)}")

    return result


# ============================================================
# 2. INDIVIDUAL STOCK FEATURE ENGINEERING
# ============================================================

def calculate_stock_indicators(group):
    """
    Calculate indicators independently for each stock.
    """

    symbol = group.name

    group = group.sort_values("Date").copy()

    close = group["Close"]
    high = group["High"]
    low = group["Low"]
    volume = group["Volume"]

    # 1. Daily simple return
    group["daily_return"] = close.pct_change(
        fill_method=None
    )

    # 2. Daily log return
    group["log_return"] = np.log(
        close / close.shift(1)
    )

    # 3. Five-day rolling volatility
    group["volatility_5d"] = (
        group["log_return"]
        .rolling(window=5)
        .std()
    )

    # 4. Twenty-day rolling volatility
    group["volatility_20d"] = (
        group["log_return"]
        .rolling(window=20)
        .std()
    )

    # 5. Five-day momentum
    group["momentum_5d"] = (
        close / close.shift(5) - 1
    )

    # 6. Ten-day momentum
    group["momentum_10d"] = (
        close / close.shift(10) - 1
    )

    # 7. Twenty-day momentum
    group["momentum_20d"] = (
        close / close.shift(20) - 1
    )

    # 8. RSI (14-period Wilder smoothing)
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    rs = avg_gain / avg_loss

    group["rsi_14"] = 100 - (
        100 / (1 + rs)
    )

    # Handle edge cases
    group.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "rsi_14"
    ] = 100

    group.loc[
        (avg_loss == 0) & (avg_gain == 0),
        "rsi_14"
    ] = 50

    # 9. MACD (12-day EMA - 26-day EMA)
    ema_12 = close.ewm(
        span=12,
        adjust=False,
        min_periods=12
    ).mean()

    ema_26 = close.ewm(
        span=26,
        adjust=False,
        min_periods=26
    ).mean()

    group["macd"] = ema_12 - ema_26

    # 10. ATR (14-period Wilder smoothing)
    previous_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    group["atr_14"] = true_range.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    # 11. Volume percentage change
    group["volume_change"] = volume.pct_change(
        fill_method=None
    )

    group["Symbol"] = symbol

    return group


def engineer_stock_features():

    print("\nProcessing individual stocks...")

    df = load_dataset(
        "stocks_cleaned.csv",
        ["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]
    )

    check_duplicates(
        df,
        ["Date", "Symbol"],
        "Individual stocks"
    )

    # Calculate features separately for each company
    df = (
        df.groupby("Symbol", group_keys=False)
        .apply(calculate_stock_indicators)
        .reset_index(drop=True)
    )

    feature_columns = [
        "Date",
        "Symbol",
        "daily_return",
        "log_return",
        "volatility_5d",
        "volatility_20d",
        "momentum_5d",
        "momentum_10d",
        "momentum_20d",
        "rsi_14",
        "macd",
        "atr_14",
        "volume_change"
    ]

    result = df[feature_columns].copy()

    result = filter_research_period(result)

    result = result.sort_values(
        ["Date", "Symbol"]
    ).reset_index(drop=True)

    result = format_dates(result)

    output_path = OUTPUT_DIR / "stock_features.csv"
    result.to_csv(output_path, index=False)

    print(f"Stock features saved: {output_path}")
    print(f"Records: {len(result)}")
    print(f"Unique stocks: {result['Symbol'].nunique()}")

    return result


# ============================================================
# 3. INDIA VIX FEATURE ENGINEERING
# ============================================================

def engineer_vix_features():

    print("\nProcessing India VIX dataset...")

    df = load_dataset(
        "vix_cleaned.csv",
        ["Date", "Close"]
    )

    check_duplicates(df, ["Date"], "India VIX")

    close = df["Close"]

    # 1. VIX daily absolute change
    df["vix_daily_change"] = close.diff()

    # 2. VIX percentage change
    df["vix_percentage_change"] = (
        close.pct_change(fill_method=None) * 100
    )

    feature_columns = [
        "Date",
        "vix_daily_change",
        "vix_percentage_change"
    ]

    result = df[feature_columns].copy()

    result = filter_research_period(result)
    result = format_dates(result)

    output_path = OUTPUT_DIR / "vix_features.csv"
    result.to_csv(output_path, index=False)

    print(f"India VIX features saved: {output_path}")
    print(f"Records: {len(result)}")

    return result


# ============================================================
# 4. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 60)
    print("FEATURE ENGINEERING PIPELINE")
    print("=" * 60)

    nifty_features = engineer_nifty_features()

    stock_features = engineer_stock_features()

    vix_features = engineer_vix_features()

    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING COMPLETED")
    print("=" * 60)

    print("\nGenerated datasets:")

    print(
        f"NIFTY 50: {len(nifty_features)} rows, "
        f"{len(nifty_features.columns) - 1} features"
    )

    print(
        f"Stocks: {len(stock_features)} rows, "
        f"{len(stock_features.columns) - 2} features"
    )

    print(
        f"India VIX: {len(vix_features)} rows, "
        f"{len(vix_features.columns) - 1} features"
    )

    print("\nOutput directory:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
