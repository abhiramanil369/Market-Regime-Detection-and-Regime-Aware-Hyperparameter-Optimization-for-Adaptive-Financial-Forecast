
import pandas as pd
import numpy as np


# ==========================================
# COMMON FUNCTIONS
# ==========================================

def standardize_columns(df):
    df = df.copy()

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    return df


def parse_dates(df):
    df = df.copy()

    dates = df["date"].astype(str).str.strip()

    date_formats = [
        (r"^\d{4}-\d{2}-\d{2}$", "%Y-%m-%d"),
        (r"^\d{2}-\d{2}-\d{4}$", "%d-%m-%Y"),
        (r"^\d{2}-[A-Za-z]{3}-\d{4}$", "%d-%b-%Y"),
    ]

    parsed = pd.Series(
        pd.NaT,
        index=df.index,
        dtype="datetime64[ns]"
    )

    for pattern, fmt in date_formats:
        mask = dates.str.match(pattern)
        if mask.any():
            parsed.loc[mask] = pd.to_datetime(
                dates[mask],
                format=fmt,
                errors="coerce"
            )

    df["date"] = parsed

    return df


def check_duplicates(df, subset, name):

    duplicate_count = df.duplicated(
        subset=subset
    ).sum()

    print(f"{name} duplicate records: {duplicate_count}")

    if duplicate_count > 0:
        raise ValueError(
            f"Duplicate records found in {name}. "
            "Investigate before removing them."
        )


def _to_numeric_series(series):
    """Convert numeric or comma-formatted string values to numeric."""
    if pd.api.types.is_numeric_dtype(series):
        return series
    cleaned = series.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce")


def _filter_valid_ohlc(df, price_columns=("open", "high", "low", "close")):
    """Retain rows with strictly positive prices and consistent OHLC bounds."""
    positive_mask = (df[list(price_columns)] > 0).all(axis=1)

    valid_ohlc = (
        (df["high"] >= df["low"]) &
        (df["high"] >= df["open"]) &
        (df["high"] >= df["close"]) &
        (df["low"] <= df["open"]) &
        (df["low"] <= df["close"])
    )

    return df[positive_mask & valid_ohlc]


# ==========================================
# 1. CLEAN NIFTY 50
# ==========================================

def clean_nifty(df):

    df = standardize_columns(df)

    # NSE NIFTY 50 raw exports use "Shares Traded" instead of "Volume"
    if "volume" not in df.columns and "shares_traded" in df.columns:
        df = df.rename(columns={"shares_traded": "volume"})

    required_columns = [
        "date", "open", "high",
        "low", "close", "volume"
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"NIFTY missing columns: {missing}")

    df = df[required_columns].copy()

    df = parse_dates(df)

    numeric_columns = [
        "open", "high", "low", "close", "volume"
    ]

    for col in numeric_columns:
        df[col] = _to_numeric_series(df[col])

    # Remove records with invalid required values
    df = df.dropna(subset=required_columns)

    check_duplicates(df, ["date"], "NIFTY")

    # Validate prices, volume, and OHLC relationships
    df = df[df["volume"] >= 0]
    df = _filter_valid_ohlc(df)

    df = df.sort_values("date").reset_index(drop=True)

    return df


# ==========================================
# 2. CLEAN INDIVIDUAL STOCKS
# ==========================================

def clean_stocks(df):

    df = standardize_columns(df)

    # NSE stock files include debt/NCD/block series (e.g. N6, YL); retain equity series only
    if "series" in df.columns:
        df["series"] = df["series"].astype(str).str.strip().str.upper()
        df = df[df["series"].isin(["EQ", "BE"])].copy()

    nse_column_map = {
        "open_price": "open",
        "high_price": "high",
        "low_price": "low",
        "close_price": "close",
        "total_traded_quantity": "volume",
    }
    df = df.rename(
        columns={
            src: dst
            for src, dst in nse_column_map.items()
            if src in df.columns and dst not in df.columns
        }
    )

    has_adj_close = "adj_close" in df.columns
    required_columns = [
        "date", "symbol", "open", "high",
        "low", "close",
        *(["adj_close"] if has_adj_close else []),
        "volume",
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Stocks missing columns: {missing}")

    df = df[required_columns].copy()

    df = parse_dates(df)

    df["symbol"] = (
        df["symbol"].astype(str).str.strip().str.upper()
    )

    price_columns = [
        "open", "high", "low", "close",
        *(["adj_close"] if has_adj_close else []),
    ]
    numeric_columns = [*price_columns, "volume"]

    for col in numeric_columns:
        df[col] = _to_numeric_series(df[col])

    df = df.dropna(subset=required_columns)

    check_duplicates(
        df,
        ["date", "symbol"],
        "Individual stocks"
    )

    # Validate prices, volume, and raw OHLC relationships
    df = df[df["volume"] >= 0]
    df = _filter_valid_ohlc(df, price_columns=price_columns)

    df = df.sort_values(
        ["symbol", "date"]
    ).reset_index(drop=True)

    return df


# ==========================================
# 3. CLEAN INDIA VIX
# ==========================================

def clean_vix(df):

    df = standardize_columns(df)

    # Legacy Investing.com VIX exports use "Price" instead of "Close"
    if "close" not in df.columns and "price" in df.columns:
        df = df.rename(columns={"price": "close"})

    required_columns = [
        "date", "close", "open", "high", "low"
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"VIX missing columns: {missing}")

    # Keep only relevant columns
    df = df[required_columns].copy()

    df = parse_dates(df)

    numeric_columns = [
        "close", "open", "high", "low"
    ]

    for col in numeric_columns:
        df[col] = _to_numeric_series(df[col])

    df = df.dropna(subset=required_columns)

    check_duplicates(df, ["date"], "India VIX")

    df = _filter_valid_ohlc(df)

    df = df.sort_values("date").reset_index(drop=True)

    return df

def diagnose_stock_data(df):

    # Standardize column names
    df = standardize_columns(df.copy())

    # Convert columns to numeric
    numeric_cols = [
        "open", "high", "low",
        "close", "adj_close", "volume"
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Parse dates
    df = parse_dates(df)

    print("\nSTOCK DATA DIAGNOSTICS")
    print("-" * 45)

    print("Original rows:", len(df))

    conditions = {
        "Missing required values": df[
            ["date", "symbol", "open", "high", "low",
             "close", "adj_close", "volume"]
        ].isna().any(axis=1),

        "Non-positive prices": (
            (df[["open", "high", "low", "close", "adj_close"]] <= 0)
            .any(axis=1)
        ),

        "Negative volume": df["volume"] < 0,

        "High below Low": df["high"] < df["low"],

        "High below Open": df["high"] < df["open"],

        "High below Close": df["high"] < df["close"],

        "Low above Open": df["low"] > df["open"],

        "Low above Close": df["low"] > df["close"],
    }

    print("\nInvalid row counts:")

    for name, condition in conditions.items():
        print(f"{name}: {condition.sum()}")

    print("\nRows per company:")
    print(df.groupby("symbol").size().sort_values())

    print("\nDate range per company:")
    print(
        df.groupby("symbol")["date"]
        .agg(["min", "max", "count"])
    )


def inspect_stock_dates(df):

    df = standardize_columns(df.copy())

    print("\nDATE FORMAT INSPECTION")
    print("=" * 60)

    for symbol in sorted(df["symbol"].unique()):

        company = df[df["symbol"] == symbol]

        raw_dates = company["date"].head(3)

        parsed_dates = pd.to_datetime(
            raw_dates,
            dayfirst=True,
            errors="coerce"
        )

        print(f"\nCompany: {symbol}")
        print("Raw dates:", raw_dates.tolist())
        print("Parsed dates:", parsed_dates.tolist())
        print("Successfully parsed:",
              parsed_dates.notna().sum(), "/",
              len(parsed_dates))
