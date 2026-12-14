from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DETECTOR_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "detector" / "regime_detector_features.csv"
)
REGIME_OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "detector" / "Market_Regime_Output.csv"
)
STOCK_FEATURES_PATH = (
    PROJECT_ROOT / "data" / "processed" / "feature_engineered" / "stock_features.csv"
)
STOCK_REGIME_OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "feature_engineered" / "stock_features_with_regimes.csv"
)
MODEL_ARTIFACT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "detector" / "gmm_model.joblib"
)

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

N_COMPONENTS = 3

# Regime names mapped by cluster volatility profile:
#   0: Lowest 20d volatility (~10.0% ann.) -> Low_Volatility
#   1: Highest 20d volatility (~42.1% ann., stress/crisis) -> High_Volatility
#   2: Moderate 20d volatility (~17.3% ann., +18.3% ann. return) -> Directional_Trending
REGIME_NAMES = {
    0: "Low_Volatility",
    1: "High_Volatility",
    2: "Directional_Trending",
}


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

    required = ["Date", *FEATURE_COLUMNS]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["Date"] = pd.to_datetime(df["Date"], format=DATE_FORMAT, errors="coerce")
    if df["Date"].isna().any():
        raise ValueError("Invalid dates found in detector dataset.")

    df = df.sort_values("Date").reset_index(drop=True)
    dates = df["Date"].copy()
    X = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce").astype(np.float64)
    return dates, X


def validate_and_clean_gmm_inputs(dates: pd.Series, X: pd.DataFrame):
    """
    Step 2: Audit and handle missing values, infinities, and duplicate dates.
    """
    dup_count = dates.duplicated().sum()
    if dup_count > 0:
        raise ValueError(f"Found {dup_count} duplicate dates.")
    if not dates.is_monotonic_increasing:
        raise ValueError("Dates are not strictly chronological.")

    inf_mask = np.isinf(X.to_numpy())
    if inf_mask.any():
        inf_counts = pd.Series(inf_mask.sum(axis=0), index=X.columns)
        raise ValueError(f"Infinite values detected:\n{inf_counts[inf_counts > 0]}")

    na_counts = X.isna().sum()
    print("Missing values per feature:\n", na_counts)

    row_has_na = X.isna().any(axis=1)
    if row_has_na.any():
        valid_positions = np.flatnonzero(~row_has_na.to_numpy())
        if len(valid_positions) == 0:
            raise ValueError("All rows contain at least one NaN value.")
        first_valid_pos = int(valid_positions[0])

        leading_na_rows = row_has_na.iloc[:first_valid_pos].sum()
        if leading_na_rows > 0:
            print(f"Removing {leading_na_rows} initial warm-up rows with NaN.")
            dates = dates.iloc[first_valid_pos:].reset_index(drop=True)
            X = X.iloc[first_valid_pos:].reset_index(drop=True)
            row_has_na = X.isna().any(axis=1)

        if row_has_na.any():
            gap_dates = dates[row_has_na].dt.strftime(DATE_FORMAT).tolist()
            raise ValueError(
                f"Mid-series missing values detected on {len(gap_dates)} date(s): {gap_dates}."
            )

    return dates, X


def compute_descriptive_stats(X: pd.DataFrame) -> pd.DataFrame:
    """Step 3: Compute summary statistics including quantiles, skew, and kurtosis."""
    stats = X.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T
    stats["skew"] = X.skew()
    stats["kurtosis"] = X.kurt()
    return stats


def chronological_split(
    dates: pd.Series,
    X: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
):
    """Step 5: Split observations strictly in chronological order (no shuffling)."""
    n = len(X)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    return {
        "train": (
            dates.iloc[:train_end].reset_index(drop=True),
            X.iloc[:train_end].reset_index(drop=True),
        ),
        "val": (
            dates.iloc[train_end:val_end].reset_index(drop=True),
            X.iloc[train_end:val_end].reset_index(drop=True),
        ),
        "test": (
            dates.iloc[val_end:].reset_index(drop=True),
            X.iloc[val_end:].reset_index(drop=True),
        ),
    }


def scale_splits(splits: dict):
    """Steps 6-7: Fit StandardScaler on train only, then transform train, val, and test."""
    scaler = StandardScaler()
    scaled = {
        "train": scaler.fit_transform(splits["train"][1]),
        "val": scaler.transform(splits["val"][1]),
        "test": scaler.transform(splits["test"][1]),
    }
    return scaler, scaled


def compare_gmm_components(
    X_train_scaled: np.ndarray,
    X_val_scaled: np.ndarray,
    k_values=(2, 3, 4, 5),
    covariance_type: str = "full",
    random_state: int = 42,
) -> pd.DataFrame:
    """Step 8: Fit and compare GMMs across K = 2, 3, 4, 5."""
    rows = []
    for k in k_values:
        gmm = GaussianMixture(
            n_components=k,
            covariance_type=covariance_type,
            n_init=10,
            max_iter=500,
            reg_covar=1e-6,
            random_state=random_state,
        )
        gmm.fit(X_train_scaled)
        train_labels = gmm.predict(X_train_scaled)
        counts = np.bincount(train_labels, minlength=k)
        sil = (
            float(silhouette_score(X_train_scaled, train_labels))
            if len(np.unique(train_labels)) >= 2
            else np.nan
        )
        rows.append(
            {
                "K": k,
                "covariance_type": covariance_type,
                "train_bic": gmm.bic(X_train_scaled),
                "train_aic": gmm.aic(X_train_scaled),
                "train_log_likelihood": gmm.score(X_train_scaled),
                "val_log_likelihood": gmm.score(X_val_scaled),
                "train_silhouette": sil,
                "min_cluster_share": float(counts.min() / len(train_labels)),
                "converged": bool(gmm.converged_),
            }
        )
    return pd.DataFrame(rows)


def train_gmm(
    X_train_scaled: np.ndarray,
    n_components: int = 3,
    covariance_type: str = "full",
    n_init: int = 20,
    random_state: int = 42,
) -> GaussianMixture:
    """Step 10: Train GaussianMixture on scaled training observations."""
    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        n_init=n_init,
        max_iter=500,
        reg_covar=1e-6,
        random_state=random_state,
    )
    gmm.fit(X_train_scaled)
    return gmm


def summarize_clusters(X_unscaled: pd.DataFrame, raw_labels: np.ndarray):
    """Step 12: Compute unscaled per-cluster summary statistics sorted by 20d volatility."""
    df = X_unscaled.copy()
    df["raw_cluster"] = raw_labels
    counts = df["raw_cluster"].value_counts().sort_index()
    means = df.groupby("raw_cluster").mean(numeric_only=True)
    medians = df.groupby("raw_cluster").median(numeric_only=True)
    means["count"] = counts
    means["share_pct"] = (counts / len(df) * 100.0).round(2)
    ordered_raw_ids = means.sort_values("nifty_volatility_20d", ascending=True).index.tolist()
    return ordered_raw_ids, means.loc[ordered_raw_ids], medians.loc[ordered_raw_ids]


def assign_regime_names(ordered_raw_ids: list):
    """
    Map volatility-sorted raw cluster IDs [low_vol, mid_vol, high_vol] to canonical IDs:
      0 -> Low_Volatility (lowest 20d volatility)
      1 -> High_Volatility (highest 20d volatility)
      2 -> Directional_Trending (remaining moderate-vol active cluster)
    Returns canonical_raw_ids aligned to indices 0..K-1, raw_to_canonical, and id_to_name.
    """
    k = len(ordered_raw_ids)
    if k == N_COMPONENTS:
        # Reorder from [low, mid, high] -> [low, high, mid] to align with REGIME_NAMES
        canonical_raw_ids = [ordered_raw_ids[0], ordered_raw_ids[2], ordered_raw_ids[1]]
        id_to_name = dict(REGIME_NAMES)
    else:
        canonical_raw_ids = list(ordered_raw_ids)
        id_to_name = {idx: f"Regime_{idx}" for idx in range(k)}

    raw_to_canonical = {raw_id: idx for idx, raw_id in enumerate(canonical_raw_ids)}
    return canonical_raw_ids, raw_to_canonical, id_to_name


def evaluate_temporal_stability(labels: np.ndarray, k: int):
    """Step 13: Compute empirical transition matrix, switch count, and average regime duration."""
    transitions = np.zeros((k, k), dtype=np.float64)
    for prev_s, curr_s in zip(labels[:-1], labels[1:]):
        transitions[prev_s, curr_s] += 1

    row_sums = transitions.sum(axis=1, keepdims=True)
    transition_matrix = np.divide(
        transitions, row_sums, out=np.zeros_like(transitions), where=row_sums > 0
    )

    run_lengths = []
    current_len = 1
    for prev_s, curr_s in zip(labels[:-1], labels[1:]):
        if curr_s == prev_s:
            current_len += 1
        else:
            run_lengths.append(current_len)
            current_len = 1
    run_lengths.append(current_len)

    return {
        "transition_matrix": transition_matrix,
        "avg_regime_duration_days": float(np.mean(run_lengths)),
        "median_regime_duration_days": float(np.median(run_lengths)),
        "num_switches": int(np.sum(labels[1:] != labels[:-1])),
    }


def evaluate_cluster_quality(X_scaled: np.ndarray, labels: np.ndarray, gmm: GaussianMixture):
    """Step 13: Compute fit and separation metrics for a split."""
    has_multiple = len(np.unique(labels)) >= 2
    return {
        "log_likelihood": float(gmm.score(X_scaled)),
        "silhouette": float(silhouette_score(X_scaled, labels)) if has_multiple else np.nan,
        "davies_bouldin": float(davies_bouldin_score(X_scaled, labels)) if has_multiple else np.nan,
        "calinski_harabasz": (
            float(calinski_harabasz_score(X_scaled, labels)) if has_multiple else np.nan
        ),
    }


def predict_and_format_regimes(
    gmm: GaussianMixture,
    splits: dict,
    scaled_splits: dict,
    ordered_raw_ids: list,
    raw_to_canonical: dict,
    id_to_name: dict,
) -> pd.DataFrame:
    """Steps 11 & 14: Generate posterior probabilities, canonical labels, and combined DataFrame."""
    frames = []
    for split_name in ("train", "val", "test"):
        dates_s, _ = splits[split_name]
        X_s = scaled_splits[split_name]

        raw_probs = gmm.predict_proba(X_s)
        probs = raw_probs[:, ordered_raw_ids]
        raw_labels = gmm.predict(X_s)
        regime_ids = np.array([raw_to_canonical[r] for r in raw_labels], dtype=int)

        df_split = pd.DataFrame(
            {
                "Date": dates_s.dt.strftime(DATE_FORMAT),
                "split": split_name,
                "regime_id": regime_ids,
                "regime_label": [id_to_name[r] for r in regime_ids],
                "regime_confidence": probs.max(axis=1),
            }
        )
        for idx in range(probs.shape[1]):
            df_split[f"prob_regime_{idx}"] = probs[:, idx]

        frames.append(df_split)

    return pd.concat(frames, ignore_index=True)


def join_regimes_with_stocks(
    regime_df: pd.DataFrame,
    stock_path: Path = STOCK_FEATURES_PATH,
    output_path: Path = STOCK_REGIME_OUTPUT_PATH,
) -> pd.DataFrame:
    """Step 15: Join regime labels onto individual stock features by Date."""
    if not stock_path.exists():
        raise FileNotFoundError(f"Stock features not found: {stock_path}")

    stocks = pd.read_csv(stock_path)
    stocks["Date"] = pd.to_datetime(stocks["Date"], format=DATE_FORMAT, errors="coerce")
    if stocks["Date"].isna().any():
        raise ValueError("Invalid dates found in stock features dataset.")

    regimes = regime_df.copy()
    regimes["Date"] = pd.to_datetime(regimes["Date"], format=DATE_FORMAT, errors="coerce")

    merged = stocks.merge(regimes, on="Date", how="inner")
    merged = merged.sort_values(["Date", "Symbol"]).reset_index(drop=True)
    merged["Date"] = merged["Date"].dt.strftime(DATE_FORMAT)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False)
    return merged


def run_gmm_pipeline(n_components: int = 3, covariance_type: str = "full"):
    """Run the end-to-end GMM regime detection and stock join pipeline."""
    dates, X = prepare_gmm_inputs()
    dates, X = validate_and_clean_gmm_inputs(dates, X)

    print("\nDescriptive Statistics:")
    print(
        compute_descriptive_stats(X)[
            ["mean", "std", "min", "50%", "max", "skew", "kurtosis"]
        ].round(5).to_string()
    )

    splits = chronological_split(dates, X)
    scaler, scaled_splits = scale_splits(splits)

    comparison = compare_gmm_components(
        scaled_splits["train"],
        scaled_splits["val"],
        k_values=(2, 3, 4, 5),
        covariance_type=covariance_type,
    )
    print(f"\nGMM Component Comparison (K=2..5, covariance_type={covariance_type}):")
    print(comparison.round(4).to_string(index=False))

    gmm = train_gmm(
        scaled_splits["train"],
        n_components=n_components,
        covariance_type=covariance_type,
    )

    raw_train_labels = gmm.predict(scaled_splits["train"])
    ordered_raw_ids, cluster_means, _ = summarize_clusters(splits["train"][1], raw_train_labels)
    canonical_raw_ids, raw_to_canonical, id_to_name = assign_regime_names(ordered_raw_ids)

    print("\nTrain Cluster Summary (unscaled, canonical order 0..K-1):")
    print(cluster_means.loc[canonical_raw_ids].round(6).to_string())
    print("Assigned regime names:", id_to_name)

    regime_df = predict_and_format_regimes(
        gmm, splits, scaled_splits, canonical_raw_ids, raw_to_canonical, id_to_name
    )

    for split_name in ("train", "val", "test"):
        X_s = scaled_splits[split_name]
        labels_s = regime_df.loc[regime_df["split"] == split_name, "regime_id"].to_numpy()
        qual = evaluate_cluster_quality(X_s, labels_s, gmm)
        stab = evaluate_temporal_stability(labels_s, k=n_components)
        print(
            f"\n[{split_name.upper()}] log_lik={qual['log_likelihood']:.4f}, "
            f"silhouette={qual['silhouette']:.4f}, "
            f"DB={qual['davies_bouldin']:.4f}, "
            f"CH={qual['calinski_harabasz']:.2f}, "
            f"avg_duration={stab['avg_regime_duration_days']:.2f}d, "
            f"switches={stab['num_switches']}"
        )

    REGIME_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    regime_df.to_csv(REGIME_OUTPUT_PATH, index=False)
    print(f"\nSaved regime output: {REGIME_OUTPUT_PATH} ({len(regime_df):,} rows)")

    joblib.dump(
        {
            "scaler": scaler,
            "gmm": gmm,
            "ordered_raw_ids": canonical_raw_ids,
            "raw_to_canonical": raw_to_canonical,
            "id_to_name": id_to_name,
            "feature_columns": FEATURE_COLUMNS,
        },
        MODEL_ARTIFACT_PATH,
    )
    print(f"Saved model bundle: {MODEL_ARTIFACT_PATH}")

    merged_stocks = join_regimes_with_stocks(regime_df)
    print(
        f"Saved stock dataset with regimes: {STOCK_REGIME_OUTPUT_PATH} "
        f"({len(merged_stocks):,} rows, {merged_stocks['Symbol'].nunique()} symbols)"
    )

    return regime_df, merged_stocks


if __name__ == "__main__":
    run_gmm_pipeline(n_components=N_COMPONENTS, covariance_type="full")
