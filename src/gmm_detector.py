from pathlib import Path
import numpy as np
import pandas as pd

DETECTOR_DATA_PATH = Path("dataset/data/detector/regime_detector_features.csv")
DATE_FORMAT = "%d-%m-%Y"

FEATURE_COLUMNS = [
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


def prepare_gmm_inputs(csv_path: Path = DETECTOR_DATA_PATH):
    """
    Step 1: Load detector features, enforce chronological order,
    and separate the Date identifier from the 9 numeric features.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Detector dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError("Detector dataset is empty.")

    # 1. Validate required columns
    required = ["Date", *FEATURE_COLUMNS]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # 2. Parse Date and sort chronologically so Date and X stay index-aligned
    df["Date"] = pd.to_datetime(df["Date"], format=DATE_FORMAT, errors="coerce")
    if df["Date"].isna().any():
        raise ValueError("Invalid dates found in detector dataset.")

    df = df.sort_values("Date").reset_index(drop=True)

    # 3. Separate Date identifier from the 9 numerical input features
    dates = df["Date"].copy()
    X = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce").astype(np.float64)

    return dates, X


def validate_and_clean_gmm_inputs(dates: pd.Series, X: pd.DataFrame):
    """
    Step 2: Audit and handle missing values, infinities, and duplicate dates.
    - Leading warm-up NaNs (from rolling windows) are dropped.
    - Mid-series NaNs raise an inspection error (never blindly filled with 0).
    - +/-inf and duplicate/out-of-order dates are rejected.
    """
    # 1. Check duplicate or non-monotonic dates
    dup_count = dates.duplicated().sum()
    if dup_count > 0:
        raise ValueError(f"Found {dup_count} duplicate dates.")
    if not dates.is_monotonic_increasing:
        raise ValueError("Dates are not strictly chronological.")

    # 2. Check +/- infinity (e.g., from division by zero in pct_change)
    inf_mask = np.isinf(X.to_numpy())
    if inf_mask.any():
        inf_counts = pd.Series(inf_mask.sum(axis=0), index=X.columns)
        raise ValueError(f"Infinite values detected:\n{inf_counts[inf_counts > 0]}")

    # 3. Inspect missing (NaN) values per feature
    na_counts = X.isna().sum()
    print("Missing values per feature:\n", na_counts)

    row_has_na = X.isna().any(axis=1)
    if row_has_na.any():
        # Find the first row where all 9 features are valid
        valid_positions = np.flatnonzero(~row_has_na.to_numpy())
        if len(valid_positions) == 0:
            raise ValueError("All rows contain at least one NaN value.")
        first_valid_pos = int(valid_positions[0])

        # Drop leading rolling-window warm-up rows
        leading_na_rows = row_has_na.iloc[:first_valid_pos].sum()
        if leading_na_rows > 0:
            print(f"Removing {leading_na_rows} initial warm-up rows with NaN.")
            dates = dates.iloc[first_valid_pos:].reset_index(drop=True)
            X = X.iloc[first_valid_pos:].reset_index(drop=True)
            row_has_na = X.isna().any(axis=1)

        # Investigate any remaining mid-series gaps instead of filling with 0
        if row_has_na.any():
            gap_dates = dates[row_has_na].dt.strftime(DATE_FORMAT).tolist()
            raise ValueError(
                f"Mid-series missing values detected on {len(gap_dates)} date(s): {gap_dates}. "
                "Investigate upstream data (e.g., Volume == 0 causing pct_change NaN/inf) "
                "before deciding whether to drop or interpolate."
            )

    return dates, X


if __name__ == "__main__":
    # Step 1: Prepare dataset
    dates, X = prepare_gmm_inputs()

    # Step 2: Validate and clean missing/invalid values
    dates, X = validate_and_clean_gmm_inputs(dates, X)

    print(
        f"\nClean Date series: {len(dates):,} rows "
        f"({dates.iloc[0].strftime(DATE_FORMAT)} to {dates.iloc[-1].strftime(DATE_FORMAT)})"
    )
    print(f"Clean Feature matrix X shape: {X.shape}")
    print("Feature columns:", list(X.columns))