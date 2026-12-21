from datetime import datetime, timezone
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, PowerTransformer, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DETECTOR_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "detector" / "regime_detector_features.csv"
)
REGIME_OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "detector" / "Market_Regime_Output.csv"
)
REGIME_METADATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "detector" / "Market_Regime_Output.metadata.json"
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

# Full set retained for auditing and comparative experiments
ALL_FEATURE_COLUMNS = [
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

# Pruned, low-collinearity core feature set (VIF 1.00 - 1.43 across all features):
#   - Drops duplicate VIX transform (vix_daily_change, r=0.91 with vix_percentage_change)
#   - Drops overlapping 5d windows (volatility_5d r=0.76, momentum_5d r=0.50)
#   - Drops redundant intraday range proxy (high_low_range r=0.57-0.67 with vol)
# Reduces full-covariance parameters per component from 54 to 20.
FEATURE_COLUMNS = [
    "nifty_log_return",
    "nifty_volatility_20d",
    "nifty_momentum_20d",
    "nifty_volume_change",
    "vix_percentage_change",
]

# Strictly positive volatility/range features use log + StandardScaler instead of
# Yeo-Johnson so extreme crisis values stay strictly ordered instead of saturating
# under a large negative power parameter (e.g., lambda ~ -150 on vol_20d).
LOG_POSITIVE_FEATURES = (
    "nifty_volatility_5d",
    "nifty_volatility_20d",
    "nifty_high_low_range",
)

DEFAULT_SCALER_METHOD = "yeo-johnson"
DEFAULT_REG_COVAR = 1e-3
DEFAULT_N_INIT = 30
DEFAULT_MIN_CLUSTER_SHARE = 0.03
DEFAULT_SMOOTHING_METHOD = "hysteresis"
DEFAULT_CONFIRM_DAYS = 2
DEFAULT_MODEL_VERSION = "gmm_v2_logvol_yj_pruned5_hyst2"

N_COMPONENTS = 3

# Regime names mapped by cluster volatility profile for K = 3:
#   0: Lowest 20d volatility  -> Low_Volatility
#   1: Highest 20d volatility -> High_Volatility
#   2: Moderate 20d volatility -> Directional_Trending
REGIME_NAMES = {
    0: "Low_Volatility",
    1: "High_Volatility",
    2: "Directional_Trending",
}

VOL_ORDERED_NAMES = {
    2: {0: "Low_Volatility", 1: "High_Volatility"},
    4: {
        0: "Low_Volatility",
        1: "Moderate_Volatility",
        2: "Elevated_Volatility",
        3: "High_Volatility",
    },
}


def prepare_gmm_inputs(
    csv_path: Path = DETECTOR_DATA_PATH,
    feature_columns: list[str] | None = None,
):
    """
    Step 1: Load detector features, enforce chronological order,
    and separate the Date identifier from the selected numeric features.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Detector dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError("Detector dataset is empty.")

    selected_cols = list(feature_columns) if feature_columns is not None else list(FEATURE_COLUMNS)
    required = ["Date", *selected_cols]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["Date"] = pd.to_datetime(df["Date"], format=DATE_FORMAT, errors="coerce")
    if df["Date"].isna().any():
        raise ValueError("Invalid dates found in detector dataset.")

    df = df.sort_values("Date").reset_index(drop=True)
    dates = df["Date"].copy()
    X = df[selected_cols].apply(pd.to_numeric, errors="coerce").astype(np.float64)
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


def compute_vif(X: pd.DataFrame) -> pd.Series:
    """Compute Variance Inflation Factor for each numeric feature column."""
    corr = X.corr().to_numpy(dtype=np.float64)
    try:
        inv_corr = np.linalg.inv(corr)
        vifs = np.diag(inv_corr)
    except np.linalg.LinAlgError:
        vifs = np.full(len(X.columns), np.inf)
    return pd.Series(vifs, index=X.columns, name="VIF")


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


def build_split_metadata(
    splits: dict,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict:
    """Build serializable metadata describing chronological split boundaries."""
    meta = {
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": round(1.0 - train_ratio - val_ratio, 6),
        "splits": {},
    }
    for name in ("train", "val", "test"):
        d = splits[name][0]
        meta["splits"][name] = {
            "n_rows": int(len(d)),
            "start_date": d.iloc[0].strftime(DATE_FORMAT),
            "end_date": d.iloc[-1].strftime(DATE_FORMAT),
        }
    return meta


def build_preprocessor(
    method: str = DEFAULT_SCALER_METHOD,
    pca_n_components: int | float | None = None,
    feature_columns: list[str] | None = None,
):
    """
    Construct a preprocessing pipeline:
      - 'yeo-johnson': log + StandardScaler for strictly positive volatility/range
        features (preserves crisis tail ordering without Yeo-Johnson saturation),
        and PowerTransformer(yeo-johnson) for signed features.
      - 'standard': plain StandardScaler baseline.
      - Optional PCA appended after scaling.
    """
    if method == "yeo-johnson":
        cols = list(feature_columns) if feature_columns is not None else list(FEATURE_COLUMNS)
        log_cols = [c for c in cols if c in LOG_POSITIVE_FEATURES]
        yj_cols = [c for c in cols if c not in LOG_POSITIVE_FEATURES]
        if log_cols and yj_cols:
            scaler_obj = ColumnTransformer(
                transformers=[
                    (
                        "log_std",
                        Pipeline(
                            [
                                (
                                    "log",
                                    FunctionTransformer(
                                        np.log,
                                        inverse_func=np.exp,
                                        validate=False,
                                        feature_names_out="one-to-one",
                                    ),
                                ),
                                ("scaler", StandardScaler()),
                            ]
                        ),
                        log_cols,
                    ),
                    (
                        "yeo_johnson",
                        PowerTransformer(method="yeo-johnson", standardize=True),
                        yj_cols,
                    ),
                ],
                verbose_feature_names_out=False,
            )
        elif log_cols:
            scaler_obj = Pipeline(
                [
                    (
                        "log",
                        FunctionTransformer(
                            np.log,
                            inverse_func=np.exp,
                            validate=False,
                            feature_names_out="one-to-one",
                        ),
                    ),
                    ("scaler", StandardScaler()),
                ]
            )
        else:
            scaler_obj = PowerTransformer(method="yeo-johnson", standardize=True)
        scaler_step = ("scaler", scaler_obj)
    elif method == "standard":
        scaler_step = ("scaler", StandardScaler())
    else:
        raise ValueError(f"Unsupported scaling method: {method}")

    steps = [scaler_step]
    if pca_n_components is not None:
        steps.append(("pca", PCA(n_components=pca_n_components, random_state=42)))
    return Pipeline(steps)


def scale_splits(
    splits: dict,
    method: str = DEFAULT_SCALER_METHOD,
    pca_n_components: int | float | None = None,
):
    """
    Steps 6-7: Fit preprocessing strictly on train only, then transform train,
    val, and test. Defaults to log+StandardScaler on strictly positive volatility/
    range features and Yeo-Johnson on signed features.
    """
    feature_columns = list(splits["train"][1].columns)
    transformer = build_preprocessor(
        method=method,
        pca_n_components=pca_n_components,
        feature_columns=feature_columns,
    )
    scaled = {
        "train": transformer.fit_transform(splits["train"][1]),
        "val": transformer.transform(splits["val"][1]),
        "test": transformer.transform(splits["test"][1]),
    }
    return transformer, scaled


def extract_preprocessor_metadata(
    transformer: Pipeline,
    feature_columns: list[str],
    method: str,
    pca_n_components: int | float | None = None,
) -> dict:
    """Serialize fitted preprocessing parameters for self-contained provenance."""
    info = {
        "method": method,
        "feature_columns": list(feature_columns),
        "pca_n_components_requested": pca_n_components,
    }
    scaler = transformer.named_steps["scaler"] if isinstance(transformer, Pipeline) else transformer
    if isinstance(scaler, ColumnTransformer):
        output_order = []
        if "log_std" in scaler.named_transformers_:
            log_cols = [c for c in feature_columns if c in LOG_POSITIVE_FEATURES]
            log_pipe = scaler.named_transformers_["log_std"]
            log_std = log_pipe.named_steps["scaler"]
            info["log_standard_features"] = log_cols
            info["log_standard_mean"] = {
                col: float(val) for col, val in zip(log_cols, log_std.mean_)
            }
            info["log_standard_scale"] = {
                col: float(val) for col, val in zip(log_cols, log_std.scale_)
            }
            output_order.extend(log_cols)
        if "yeo_johnson" in scaler.named_transformers_:
            yj_cols = [c for c in feature_columns if c not in LOG_POSITIVE_FEATURES]
            yj_est = scaler.named_transformers_["yeo_johnson"]
            info["yeo_johnson_features"] = yj_cols
            info["yeo_johnson_lambdas"] = {
                col: float(val) for col, val in zip(yj_cols, yj_est.lambdas_)
            }
            if hasattr(yj_est, "_scaler") and yj_est._scaler is not None:
                info["yeo_johnson_standard_mean"] = {
                    col: float(val) for col, val in zip(yj_cols, yj_est._scaler.mean_)
                }
                info["yeo_johnson_standard_scale"] = {
                    col: float(val) for col, val in zip(yj_cols, yj_est._scaler.scale_)
                }
            output_order.extend(yj_cols)
        info["transformed_column_order"] = output_order
    elif isinstance(scaler, PowerTransformer):
        info["yeo_johnson_lambdas"] = {
            col: float(val) for col, val in zip(feature_columns, scaler.lambdas_)
        }
        if hasattr(scaler, "_scaler") and scaler._scaler is not None:
            info["standard_mean"] = {
                col: float(val) for col, val in zip(feature_columns, scaler._scaler.mean_)
            }
            info["standard_scale"] = {
                col: float(val) for col, val in zip(feature_columns, scaler._scaler.scale_)
            }
    elif isinstance(scaler, StandardScaler):
        info["standard_mean"] = {
            col: float(val) for col, val in zip(feature_columns, scaler.mean_)
        }
        info["standard_scale"] = {
            col: float(val) for col, val in zip(feature_columns, scaler.scale_)
        }

    if isinstance(transformer, Pipeline) and "pca" in transformer.named_steps:
        pca = transformer.named_steps["pca"]
        info["pca_n_components_fitted"] = int(pca.n_components_)
        info["pca_explained_variance_ratio"] = [
            float(v) for v in pca.explained_variance_ratio_
        ]
        info["pca_cumulative_explained_variance"] = float(
            np.sum(pca.explained_variance_ratio_)
        )
    return info


def _compute_seed_stability_ari(
    X_train_scaled: np.ndarray,
    k: int,
    covariance_type: str,
    reg_covar: float,
    n_init: int,
    seeds: tuple[int, ...] = (0, 7, 21, 42, 99),
) -> float:
    """Measure clustering stability across multiple random seeds via pairwise ARI."""
    labels_list = []
    for s in seeds:
        gmm = GaussianMixture(
            n_components=k,
            covariance_type=covariance_type,
            n_init=max(5, n_init // 3),
            max_iter=500,
            reg_covar=reg_covar,
            random_state=s,
        ).fit(X_train_scaled)
        labels_list.append(gmm.predict(X_train_scaled))

    aris = []
    for i in range(len(labels_list)):
        for j in range(i + 1, len(labels_list)):
            aris.append(adjusted_rand_score(labels_list[i], labels_list[j]))
    return float(np.mean(aris)) if aris else np.nan


def compare_gmm_components(
    X_train_scaled: np.ndarray,
    X_val_scaled: np.ndarray,
    k_values=(2, 3, 4, 5),
    covariance_type: str = "full",
    reg_covar: float = DEFAULT_REG_COVAR,
    n_init: int = DEFAULT_N_INIT,
    random_state: int = 42,
    min_cluster_share_threshold: float = DEFAULT_MIN_CLUSTER_SHARE,
    feature_set: str = "pruned5",
    scaler_type: str = DEFAULT_SCALER_METHOD,
    compute_seed_ari: bool = False,
) -> pd.DataFrame:
    """Step 8: Fit and compare regularized GMMs across K = 2, 3, 4, 5."""
    n_features = int(X_train_scaled.shape[1])
    rows = []
    for k in k_values:
        gmm = GaussianMixture(
            n_components=k,
            covariance_type=covariance_type,
            n_init=n_init,
            max_iter=500,
            reg_covar=reg_covar,
            random_state=random_state,
        )
        gmm.fit(X_train_scaled)
        train_labels = gmm.predict(X_train_scaled)
        counts = np.bincount(train_labels, minlength=k)
        min_count = int(counts.min())
        min_share = float(min_count / len(train_labels))
        sil = (
            float(silhouette_score(X_train_scaled, train_labels))
            if len(np.unique(train_labels)) >= 2
            else np.nan
        )
        train_mean_ll = float(gmm.score(X_train_scaled))
        val_mean_ll = float(gmm.score(X_val_scaled))
        seed_ari = (
            _compute_seed_stability_ari(
                X_train_scaled, k, covariance_type, reg_covar, n_init
            )
            if compute_seed_ari
            else np.nan
        )
        rows.append(
            {
                "feature_set": feature_set,
                "scaler_type": scaler_type,
                "n_features": n_features,
                "K": int(k),
                "covariance_type": covariance_type,
                "reg_covar": float(reg_covar),
                "n_init": int(n_init),
                "random_state": int(random_state),
                "n_params": int(gmm._n_parameters()),
                "train_bic": float(gmm.bic(X_train_scaled)),
                "train_aic": float(gmm.aic(X_train_scaled)),
                "train_log_likelihood": train_mean_ll,
                "val_log_likelihood": val_mean_ll,
                "train_silhouette": sil,
                "min_cluster_count": min_count,
                "min_cluster_share": min_share,
                "passes_min_share": bool(min_share >= min_cluster_share_threshold),
                "mean_seed_ari": seed_ari,
                "converged": bool(gmm.converged_),
            }
        )
    return pd.DataFrame(rows)


def train_gmm(
    X_train_scaled: np.ndarray,
    n_components: int = N_COMPONENTS,
    covariance_type: str = "full",
    n_init: int = DEFAULT_N_INIT,
    reg_covar: float = DEFAULT_REG_COVAR,
    max_iter: int = 500,
    random_state: int = 42,
) -> GaussianMixture:
    """Step 10: Train regularized GaussianMixture on scaled training observations."""
    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        n_init=n_init,
        max_iter=max_iter,
        reg_covar=reg_covar,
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
    sort_col = (
        "nifty_volatility_20d"
        if "nifty_volatility_20d" in means.columns
        else means.columns[0]
    )
    ordered_raw_ids = means.sort_values(sort_col, ascending=True).index.tolist()
    return ordered_raw_ids, means.loc[ordered_raw_ids], medians.loc[ordered_raw_ids]


def assign_regime_names(ordered_raw_ids: list):
    """
    Map volatility-sorted raw cluster IDs to canonical IDs and human-readable names.
    For K=3, preserves legacy ID ordering:
      0 -> Low_Volatility (lowest 20d volatility)
      1 -> High_Volatility (highest 20d volatility)
      2 -> Directional_Trending (moderate 20d volatility)
    For K=2 or K=4, assigns volatility-ordered names from VOL_ORDERED_NAMES.
    """
    k = len(ordered_raw_ids)
    if k == 3:
        canonical_raw_ids = [ordered_raw_ids[0], ordered_raw_ids[2], ordered_raw_ids[1]]
        id_to_name = dict(REGIME_NAMES)
    elif k in VOL_ORDERED_NAMES:
        canonical_raw_ids = list(ordered_raw_ids)
        id_to_name = dict(VOL_ORDERED_NAMES[k])
    else:
        canonical_raw_ids = list(ordered_raw_ids)
        id_to_name = {idx: f"Volatility_Regime_{idx}" for idx in range(k)}

    raw_to_canonical = {raw_id: idx for idx, raw_id in enumerate(canonical_raw_ids)}
    return canonical_raw_ids, raw_to_canonical, id_to_name


def apply_causal_smoothing(
    raw_labels: np.ndarray,
    probs: np.ndarray | None = None,
    method: str = DEFAULT_SMOOTHING_METHOD,
    confirm_days: int = DEFAULT_CONFIRM_DAYS,
    ema_alpha: float = 0.20,
) -> np.ndarray:
    """
    Apply strictly causal (past-only, zero look-ahead) regime smoothing:
      - 'none': return raw labels unchanged
      - 'hysteresis': require `confirm_days` consecutive observations of a new
        candidate regime before switching (eliminates 1-day spikes when >= 2)
      - 'ema': exponential moving average over posterior probabilities before argmax
    """
    labels = np.asarray(raw_labels, dtype=int)
    if len(labels) == 0 or method == "none":
        return labels.copy()

    if method == "hysteresis":
        if confirm_days <= 1:
            return labels.copy()
        smoothed = np.empty_like(labels)
        smoothed[0] = labels[0]
        candidate = None
        streak = 0
        for i in range(1, len(labels)):
            curr = labels[i]
            if curr == smoothed[i - 1]:
                candidate = None
                streak = 0
                smoothed[i] = curr
            else:
                if curr == candidate:
                    streak += 1
                else:
                    candidate = curr
                    streak = 1
                if streak >= confirm_days:
                    smoothed[i] = curr
                    candidate = None
                    streak = 0
                else:
                    smoothed[i] = smoothed[i - 1]
        return smoothed

    if method == "ema":
        if probs is None:
            raise ValueError("Posterior probabilities are required for EMA smoothing.")
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}")
        ema_probs = np.empty_like(probs, dtype=np.float64)
        ema_probs[0] = probs[0]
        for i in range(1, len(probs)):
            ema_probs[i] = ema_alpha * probs[i] + (1.0 - ema_alpha) * ema_probs[i - 1]
        return np.argmax(ema_probs, axis=1).astype(int)

    raise ValueError(f"Unsupported smoothing method: {method}")


def evaluate_temporal_stability(labels: np.ndarray, k: int):
    """Step 13: Compute empirical transition matrix, switch count, 1d spikes, and durations."""
    labels = np.asarray(labels, dtype=int)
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

    one_day_spikes = int(sum(1 for r in run_lengths if r == 1))
    return {
        "transition_matrix": transition_matrix,
        "avg_regime_duration_days": float(np.mean(run_lengths)),
        "median_regime_duration_days": float(np.median(run_lengths)),
        "num_switches": int(np.sum(labels[1:] != labels[:-1])),
        "num_runs": int(len(run_lengths)),
        "one_day_spikes": one_day_spikes,
        "one_day_spike_share": float(one_day_spikes / len(run_lengths)),
    }


def evaluate_cluster_quality(X_scaled: np.ndarray, labels: np.ndarray, gmm: GaussianMixture):
    """Step 13: Compute fit and separation metrics for a split."""
    has_multiple = len(np.unique(labels)) >= 2
    return {
        "mean_log_likelihood": float(gmm.score(X_scaled)),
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
    smoothing_method: str = DEFAULT_SMOOTHING_METHOD,
    confirm_days: int = DEFAULT_CONFIRM_DAYS,
    ema_alpha: float = 0.20,
    model_version: str = DEFAULT_MODEL_VERSION,
) -> pd.DataFrame:
    """
    Steps 11 & 14: Generate raw posterior probabilities, raw regime labels, and
    causally smoothed regime labels. Causal smoothing runs continuously in
    chronological order (train -> val -> test) so live inference carries state
    forward without look-ahead bias or split-boundary cold starts.
    """
    frames = []
    for split_name in ("train", "val", "test"):
        dates_s, _ = splits[split_name]
        X_s = scaled_splits[split_name]

        raw_probs = gmm.predict_proba(X_s)
        probs = raw_probs[:, ordered_raw_ids]
        raw_labels = gmm.predict(X_s)
        raw_canonical = np.array([raw_to_canonical[r] for r in raw_labels], dtype=int)

        df_split = pd.DataFrame(
            {
                "Date": dates_s.dt.strftime(DATE_FORMAT),
                "split": split_name,
                "regime_id_raw": raw_canonical,
                "regime_label_raw": [id_to_name[r] for r in raw_canonical],
                "regime_confidence": probs.max(axis=1),
            }
        )
        for idx in range(probs.shape[1]):
            df_split[f"prob_regime_{idx}"] = probs[:, idx]

        frames.append(df_split)

    combined = pd.concat(frames, ignore_index=True)
    prob_cols = [f"prob_regime_{idx}" for idx in range(len(ordered_raw_ids))]
    smoothed_ids = apply_causal_smoothing(
        raw_labels=combined["regime_id_raw"].to_numpy(),
        probs=combined[prob_cols].to_numpy(),
        method=smoothing_method,
        confirm_days=confirm_days,
        ema_alpha=ema_alpha,
    )

    combined.insert(2, "regime_id", smoothed_ids)
    combined.insert(3, "regime_label", [id_to_name[r] for r in smoothed_ids])
    combined["smoothing_method"] = (
        f"{smoothing_method}_{confirm_days}d"
        if smoothing_method == "hysteresis"
        else f"{smoothing_method}_{ema_alpha}"
        if smoothing_method == "ema"
        else "none"
    )
    combined["model_version"] = model_version
    return combined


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

    stock_dates = set(stocks["Date"].unique())
    regime_dates = set(regimes["Date"].unique())
    unmatched_stock_dates = len(stock_dates - regime_dates)
    if unmatched_stock_dates > 0:
        print(
            f"Note: {unmatched_stock_dates} stock trading date(s) had no matching regime date "
            f"and were excluded by inner join."
        )

    merged = stocks.merge(regimes, on="Date", how="inner")
    dropped_rows = len(stocks) - len(merged)
    if dropped_rows > 0:
        print(f"Stock join retained {len(merged):,} / {len(stocks):,} rows ({dropped_rows:,} dropped).")

    merged = merged.sort_values(["Date", "Symbol"]).reset_index(drop=True)
    merged["Date"] = merged["Date"].dt.strftime(DATE_FORMAT)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False)
    return merged


def _json_safe(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def write_metadata_json(path: Path, metadata: dict) -> None:
    """Persist a self-contained JSON provenance manifest alongside an output CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, default=_json_safe)


def run_gmm_pipeline(
    n_components: int = N_COMPONENTS,
    covariance_type: str = "full",
    feature_columns: list[str] | None = None,
    scaler_method: str = DEFAULT_SCALER_METHOD,
    pca_n_components: int | float | None = None,
    reg_covar: float = DEFAULT_REG_COVAR,
    n_init: int = DEFAULT_N_INIT,
    smoothing_method: str = DEFAULT_SMOOTHING_METHOD,
    confirm_days: int = DEFAULT_CONFIRM_DAYS,
    ema_alpha: float = 0.20,
    random_state: int = 42,
):
    """Run the end-to-end hardened GMM regime detection and stock join pipeline."""
    selected_cols = list(feature_columns) if feature_columns is not None else list(FEATURE_COLUMNS)
    run_timestamp = datetime.now(timezone.utc).isoformat()
    feature_tag = (
        f"pca{pca_n_components}"
        if pca_n_components is not None
        else f"pruned{len(selected_cols)}"
        if len(selected_cols) < len(ALL_FEATURE_COLUMNS)
        else "all9"
    )
    smooth_tag = (
        f"hyst{confirm_days}"
        if smoothing_method == "hysteresis"
        else f"ema{int(ema_alpha * 100)}"
        if smoothing_method == "ema"
        else "raw"
    )
    scaler_tag = "logvol_yj" if scaler_method == "yeo-johnson" else scaler_method
    model_version = f"gmm_k{n_components}_{covariance_type}_{scaler_tag}_{feature_tag}_{smooth_tag}"

    dates, X = prepare_gmm_inputs(feature_columns=selected_cols)
    dates, X = validate_and_clean_gmm_inputs(dates, X)

    print(f"\nSelected features ({len(selected_cols)}): {selected_cols}")
    print("\nDescriptive Statistics (raw, unscaled):")
    print(
        compute_descriptive_stats(X)[
            ["mean", "std", "min", "50%", "max", "skew", "kurtosis"]
        ].round(5).to_string()
    )
    print("\nFeature VIFs (raw):")
    print(compute_vif(X).round(3).to_string())

    splits = chronological_split(dates, X)
    split_meta = build_split_metadata(splits)
    transformer, scaled_splits = scale_splits(
        splits, method=scaler_method, pca_n_components=pca_n_components
    )
    preproc_meta = extract_preprocessor_metadata(
        transformer, selected_cols, method=scaler_method, pca_n_components=pca_n_components
    )

    post_cols = (
        [f"PC{i+1}" for i in range(scaled_splits["train"].shape[1])]
        if pca_n_components is not None
        else preproc_meta.get("transformed_column_order", selected_cols)
    )
    X_train_post = pd.DataFrame(scaled_splits["train"], columns=post_cols)[
        selected_cols if pca_n_components is None else post_cols
    ]
    print(f"\nTrain skewness/kurtosis after {scaler_tag}:")
    print(
        pd.DataFrame(
            {"skew": X_train_post.skew(), "kurtosis": X_train_post.kurt()}
        ).round(3).to_string()
    )

    comparison = compare_gmm_components(
        scaled_splits["train"],
        scaled_splits["val"],
        k_values=(2, 3, 4, 5),
        covariance_type=covariance_type,
        reg_covar=reg_covar,
        n_init=n_init,
        random_state=random_state,
        feature_set=feature_tag,
        scaler_type=scaler_method,
    )
    print(
        f"\nGMM Component Comparison (K=2..5, cov={covariance_type}, "
        f"scaler={scaler_method}, features={feature_tag}, reg_covar={reg_covar}):"
    )
    print(
        comparison[
            [
                "K",
                "n_params",
                "train_bic",
                "train_log_likelihood",
                "val_log_likelihood",
                "train_silhouette",
                "min_cluster_count",
                "min_cluster_share",
                "passes_min_share",
            ]
        ].round(4).to_string(index=False)
    )

    gmm = train_gmm(
        scaled_splits["train"],
        n_components=n_components,
        covariance_type=covariance_type,
        n_init=n_init,
        reg_covar=reg_covar,
        random_state=random_state,
    )

    raw_train_labels = gmm.predict(scaled_splits["train"])
    ordered_raw_ids, cluster_means, cluster_medians = summarize_clusters(
        splits["train"][1], raw_train_labels
    )
    canonical_raw_ids, raw_to_canonical, id_to_name = assign_regime_names(ordered_raw_ids)

    print("\nTrain Cluster Summary (unscaled, canonical order 0..K-1):")
    print(cluster_means.loc[canonical_raw_ids].round(6).to_string())
    print("Assigned regime names:", id_to_name)

    regime_df = predict_and_format_regimes(
        gmm,
        splits,
        scaled_splits,
        canonical_raw_ids,
        raw_to_canonical,
        id_to_name,
        smoothing_method=smoothing_method,
        confirm_days=confirm_days,
        ema_alpha=ema_alpha,
        model_version=model_version,
    )

    metrics_by_split = {}
    for split_name in ("train", "val", "test"):
        X_s = scaled_splits[split_name]
        sub = regime_df.loc[regime_df["split"] == split_name]
        raw_s = sub["regime_id_raw"].to_numpy()
        smooth_s = sub["regime_id"].to_numpy()

        qual = evaluate_cluster_quality(X_s, raw_s, gmm)
        stab_raw = evaluate_temporal_stability(raw_s, k=n_components)
        stab_smooth = evaluate_temporal_stability(smooth_s, k=n_components)
        metrics_by_split[split_name] = {
            "quality_raw": qual,
            "stability_raw": {k: v for k, v in stab_raw.items() if k != "transition_matrix"},
            "transition_matrix_raw": stab_raw["transition_matrix"],
            "stability_smoothed": {
                k: v for k, v in stab_smooth.items() if k != "transition_matrix"
            },
            "transition_matrix_smoothed": stab_smooth["transition_matrix"],
        }
        print(
            f"\n[{split_name.upper()}] mean_ll={qual['mean_log_likelihood']:.4f}, "
            f"silhouette={qual['silhouette']:.4f}, "
            f"DB={qual['davies_bouldin']:.4f}, "
            f"CH={qual['calinski_harabasz']:.2f}"
        )
        print(
            f"  RAW      : switches={stab_raw['num_switches']}, "
            f"1d_spikes={stab_raw['one_day_spikes']} ({stab_raw['one_day_spike_share']*100:.1f}%), "
            f"avg_dur={stab_raw['avg_regime_duration_days']:.2f}d, "
            f"med_dur={stab_raw['median_regime_duration_days']:.1f}d"
        )
        print(
            f"  SMOOTHED : switches={stab_smooth['num_switches']}, "
            f"1d_spikes={stab_smooth['one_day_spikes']} ({stab_smooth['one_day_spike_share']*100:.1f}%), "
            f"avg_dur={stab_smooth['avg_regime_duration_days']:.2f}d, "
            f"med_dur={stab_smooth['median_regime_duration_days']:.1f}d"
        )

    metadata = {
        "model_version": model_version,
        "created_at_utc": run_timestamp,
        "source_dataset": str(DETECTOR_DATA_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "total_rows": int(len(regime_df)),
        "date_range": {
            "start_date": dates.iloc[0].strftime(DATE_FORMAT),
            "end_date": dates.iloc[-1].strftime(DATE_FORMAT),
        },
        "split_config": split_meta,
        "preprocessing": preproc_meta,
        "model_config": {
            "n_components": int(n_components),
            "covariance_type": covariance_type,
            "reg_covar": float(reg_covar),
            "n_init": int(n_init),
            "max_iter": 500,
            "random_state": int(random_state),
            "n_parameters": int(gmm._n_parameters()),
            "converged": bool(gmm.converged_),
        },
        "smoothing_config": {
            "method": smoothing_method,
            "confirm_days": int(confirm_days),
            "ema_alpha": float(ema_alpha),
            "causal": True,
            "applied_continuously_across_splits": True,
        },
        "regime_mapping": {
            "canonical_raw_ids": [int(x) for x in canonical_raw_ids],
            "raw_to_canonical": {str(k): int(v) for k, v in raw_to_canonical.items()},
            "id_to_name": {str(k): v for k, v in id_to_name.items()},
            "train_cluster_means_unscaled": {
                id_to_name[idx]: cluster_means.loc[raw_id].round(6).to_dict()
                for idx, raw_id in enumerate(canonical_raw_ids)
            },
            "train_cluster_medians_unscaled": {
                id_to_name[idx]: cluster_medians.loc[raw_id].round(6).to_dict()
                for idx, raw_id in enumerate(canonical_raw_ids)
            },
        },
        "metrics": metrics_by_split,
        "k_comparison_current_pipeline": comparison.to_dict(orient="records"),
    }

    REGIME_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    regime_df.to_csv(REGIME_OUTPUT_PATH, index=False)
    print(f"\nSaved regime output: {REGIME_OUTPUT_PATH} ({len(regime_df):,} rows)")

    write_metadata_json(REGIME_METADATA_PATH, metadata)
    print(f"Saved metadata manifest: {REGIME_METADATA_PATH}")

    joblib.dump(
        {
            "scaler": transformer,
            "gmm": gmm,
            "ordered_raw_ids": canonical_raw_ids,
            "raw_to_canonical": raw_to_canonical,
            "id_to_name": id_to_name,
            "feature_columns": selected_cols,
            "model_version": model_version,
            "model_config": metadata["model_config"],
            "split_config": metadata["split_config"],
            "preprocessing": metadata["preprocessing"],
            "smoothing_config": metadata["smoothing_config"],
            "metadata": metadata,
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


def load_detector(model_path: Path = MODEL_ARTIFACT_PATH) -> dict:
    """Load the persisted GMM detector bundle saved by `run_gmm_pipeline`."""
    if not model_path.exists():
        raise FileNotFoundError(f"Detector model bundle not found: {model_path}")
    bundle = joblib.load(model_path)
    required_keys = {
        "scaler",
        "gmm",
        "ordered_raw_ids",
        "raw_to_canonical",
        "id_to_name",
        "feature_columns",
    }
    missing = required_keys - set(bundle.keys())
    if missing:
        raise ValueError(f"Detector bundle missing required keys: {sorted(missing)}")
    return bundle


def load_regime_metadata(metadata_path: Path = REGIME_METADATA_PATH) -> dict:
    """Load the self-contained JSON provenance manifest for detector outputs."""
    if not metadata_path.exists():
        raise FileNotFoundError(f"Regime metadata manifest not found: {metadata_path}")
    with open(metadata_path, encoding="utf-8") as fh:
        return json.load(fh)


def load_regime_history(
    csv_path: Path = REGIME_OUTPUT_PATH,
    split: str | None = None,
    parse_dates: bool = True,
) -> pd.DataFrame:
    """
    Load finalized regime assignments from `Market_Regime_Output.csv`.
    Optionally filter by split ('train', 'val', or 'test').
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Regime output CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if parse_dates:
        df["Date"] = pd.to_datetime(df["Date"], format=DATE_FORMAT, errors="coerce")
        if df["Date"].isna().any():
            raise ValueError(f"Invalid dates found in {csv_path}")
    if split is not None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split '{split}'. Expected 'train', 'val', or 'test'.")
        df = df.loc[df["split"] == split].reset_index(drop=True)
    return df


def predict_regime(
    features: pd.DataFrame | pd.Series | dict,
    bundle: dict | None = None,
    smoothing_method: str | None = None,
    confirm_days: int | None = None,
    ema_alpha: float | None = None,
) -> pd.DataFrame:
    """
    Run causal regime inference on one or more feature observations using the
    persisted train-fitted preprocessor and GMM bundle.

    Accepts a DataFrame, single-row Series, or dict containing the model's
    `feature_columns` (and an optional `Date` column, preserved if present).
    Returns a DataFrame matching the `Market_Regime_Output.csv` schema.
    """
    if bundle is None:
        bundle = load_detector()

    if isinstance(features, dict):
        df_in = pd.DataFrame([features])
    elif isinstance(features, pd.Series):
        df_in = features.to_frame().T
    elif isinstance(features, pd.DataFrame):
        df_in = features.copy()
    else:
        raise TypeError("features must be a pandas DataFrame, Series, or dict.")

    if df_in.empty:
        raise ValueError("Input features are empty.")

    feature_cols = list(bundle["feature_columns"])
    missing = [col for col in feature_cols if col not in df_in.columns]
    if missing:
        raise ValueError(f"Missing required feature columns for inference: {missing}")

    X = df_in[feature_cols].apply(pd.to_numeric, errors="coerce").astype(np.float64)
    if X.isna().any().any():
        raise ValueError("NaN values found in inference feature inputs.")
    if np.isinf(X.to_numpy()).any():
        raise ValueError("Infinite values found in inference feature inputs.")

    X_scaled = bundle["scaler"].transform(X)
    gmm = bundle["gmm"]
    ordered_raw_ids = bundle["ordered_raw_ids"]
    raw_to_canonical = bundle["raw_to_canonical"]
    id_to_name = bundle["id_to_name"]

    raw_probs = gmm.predict_proba(X_scaled)
    probs = raw_probs[:, ordered_raw_ids]
    raw_labels = gmm.predict(X_scaled)
    raw_canonical = np.array([raw_to_canonical[int(r)] for r in raw_labels], dtype=int)

    smooth_cfg = bundle.get("smoothing_config", {})
    eff_method = (
        smoothing_method
        if smoothing_method is not None
        else smooth_cfg.get("method", DEFAULT_SMOOTHING_METHOD)
    )
    eff_confirm = (
        confirm_days
        if confirm_days is not None
        else int(smooth_cfg.get("confirm_days", DEFAULT_CONFIRM_DAYS))
    )
    eff_alpha = (
        ema_alpha if ema_alpha is not None else float(smooth_cfg.get("ema_alpha", 0.20))
    )

    smoothed_ids = apply_causal_smoothing(
        raw_labels=raw_canonical,
        probs=probs,
        method=eff_method,
        confirm_days=eff_confirm,
        ema_alpha=eff_alpha,
    )

    result = pd.DataFrame(index=range(len(df_in)))
    if "Date" in df_in.columns:
        result["Date"] = df_in["Date"].to_numpy()
    result["regime_id"] = smoothed_ids
    result["regime_label"] = [id_to_name[int(r)] for r in smoothed_ids]
    result["regime_id_raw"] = raw_canonical
    result["regime_label_raw"] = [id_to_name[int(r)] for r in raw_canonical]
    result["regime_confidence"] = probs.max(axis=1)
    for idx in range(probs.shape[1]):
        result[f"prob_regime_{idx}"] = probs[:, idx]
    result["smoothing_method"] = (
        f"{eff_method}_{eff_confirm}d"
        if eff_method == "hysteresis"
        else f"{eff_method}_{eff_alpha}"
        if eff_method == "ema"
        else "none"
    )
    result["model_version"] = bundle.get("model_version", DEFAULT_MODEL_VERSION)
    return result


if __name__ == "__main__":
    run_gmm_pipeline()
