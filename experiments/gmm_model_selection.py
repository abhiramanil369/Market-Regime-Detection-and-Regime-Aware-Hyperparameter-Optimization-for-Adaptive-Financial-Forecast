from datetime import datetime, timezone
import numpy as np
import pandas as pd

from src.detector.gmm_detector import (
    ALL_FEATURE_COLUMNS,
    DATE_FORMAT,
    DEFAULT_MIN_CLUSTER_SHARE,
    DEFAULT_N_INIT,
    DEFAULT_REG_COVAR,
    DETECTOR_DATA_PATH,
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    assign_regime_names,
    build_split_metadata,
    chronological_split,
    compare_gmm_components,
    compute_descriptive_stats,
    compute_vif,
    evaluate_cluster_quality,
    evaluate_temporal_stability,
    extract_preprocessor_metadata,
    prepare_gmm_inputs,
    scale_splits,
    summarize_clusters,
    train_gmm,
    validate_and_clean_gmm_inputs,
    write_metadata_json,
)

REPORT_PATH = PROJECT_ROOT / "experiments" / "gmm_k_comparison.csv"
REPORT_METADATA_PATH = PROJECT_ROOT / "experiments" / "gmm_k_comparison.metadata.json"

PIPELINES = [
    {
        "name": "all9_standard_baseline",
        "feature_columns": ALL_FEATURE_COLUMNS,
        "scaler_method": "standard",
        "pca_n_components": None,
        "reg_covar": 1e-6,
        "compute_seed_ari": False,
    },
    {
        "name": "all9_yeo_johnson",
        "feature_columns": ALL_FEATURE_COLUMNS,
        "scaler_method": "yeo-johnson",
        "pca_n_components": None,
        "reg_covar": 1e-2,
        "compute_seed_ari": False,
    },
    {
        "name": "pruned5_yeo_johnson",
        "feature_columns": FEATURE_COLUMNS,
        "scaler_method": "yeo-johnson",
        "pca_n_components": None,
        "reg_covar": DEFAULT_REG_COVAR,
        "compute_seed_ari": True,
    },
    {
        "name": "pca5_yeo_johnson",
        "feature_columns": ALL_FEATURE_COLUMNS,
        "scaler_method": "yeo-johnson",
        "pca_n_components": 5,
        "reg_covar": DEFAULT_REG_COVAR,
        "compute_seed_ari": True,
    },
]


def inspect_k_hypothesis(
    k: int = 3,
    cov_type: str = "full",
    feature_columns: list[str] | None = None,
    scaler_method: str = "yeo-johnson",
    reg_covar: float = DEFAULT_REG_COVAR,
):
    """Fit a GMM on the selected pipeline and inspect unscaled cluster profiles."""
    cols = list(feature_columns) if feature_columns is not None else list(FEATURE_COLUMNS)
    dates, X = validate_and_clean_gmm_inputs(*prepare_gmm_inputs(feature_columns=cols))
    splits = chronological_split(dates, X)
    _, scaled = scale_splits(splits, method=scaler_method)

    gmm = train_gmm(
        scaled["train"],
        n_components=k,
        covariance_type=cov_type,
        reg_covar=reg_covar,
        n_init=DEFAULT_N_INIT,
    )
    raw_train = gmm.predict(scaled["train"])
    ordered_raw_ids, means, medians = summarize_clusters(splits["train"][1], raw_train)
    canonical_raw_ids, raw_to_canonical, id_to_name = assign_regime_names(ordered_raw_ids)
    train_canonical = np.array([raw_to_canonical[r] for r in raw_train], dtype=int)

    print(f"\n{'=' * 72}")
    print(f"K = {k} VALIDATION (cov={cov_type}, scaler={scaler_method}, n_features={len(cols)})")
    print("=" * 72)
    print("\nTrain Cluster Means (unscaled, canonical order):")
    print(means.loc[canonical_raw_ids].round(6).to_string())
    print("\nTrain Cluster Medians (unscaled, canonical order):")
    print(medians.loc[canonical_raw_ids].round(6).to_string())
    print("Regime mapping:", id_to_name)

    for split_name in ("train", "val", "test"):
        X_s = scaled[split_name]
        raw_s = gmm.predict(X_s)
        labels_s = np.array([raw_to_canonical[r] for r in raw_s], dtype=int)
        probs_s = gmm.predict_proba(X_s)[:, canonical_raw_ids]
        qual = evaluate_cluster_quality(X_s, labels_s, gmm)
        stab = evaluate_temporal_stability(labels_s, k=k)
        counts = np.bincount(labels_s, minlength=k)
        shares = np.round(counts / len(labels_s) * 100, 2)
        print(
            f"\n[{split_name.upper()}] n={len(labels_s)} "
            f"({splits[split_name][0].iloc[0].strftime(DATE_FORMAT)} to "
            f"{splits[split_name][0].iloc[-1].strftime(DATE_FORMAT)})"
        )
        print(f"  Cluster counts: {counts.tolist()} | shares (%): {shares.tolist()}")
        print(
            f"  Quality: mean_ll={qual['mean_log_likelihood']:.4f}, "
            f"silhouette={qual['silhouette']:.4f}, "
            f"DB={qual['davies_bouldin']:.4f}, "
            f"CH={qual['calinski_harabasz']:.2f}, "
            f"mean_conf={probs_s.max(axis=1).mean():.4f}"
        )
        print(
            f"  Stability (raw): switches={stab['num_switches']}, "
            f"1d_spikes={stab['one_day_spikes']} ({stab['one_day_spike_share']*100:.1f}%), "
            f"avg_dur={stab['avg_regime_duration_days']:.2f}d, "
            f"med_dur={stab['median_regime_duration_days']:.1f}d"
        )
        print("  Transition Matrix (rows=from, cols=to):")
        print(np.round(stab["transition_matrix"], 3))

    train_dates = splits["train"][0]
    covid_mask = (train_dates >= "2020-02-20") & (train_dates <= "2020-04-30")
    if covid_mask.any():
        covid_counts = np.bincount(train_canonical[covid_mask.to_numpy()], minlength=k)
        print(
            "\nCOVID-19 window (20-02-2020 to 30-04-2020) canonical cluster counts: "
            f"{covid_counts.tolist()}"
        )


def main():
    run_timestamp = datetime.now(timezone.utc).isoformat()
    dates_all, X_all = validate_and_clean_gmm_inputs(
        *prepare_gmm_inputs(feature_columns=ALL_FEATURE_COLUMNS)
    )
    print("\nDescriptive Statistics (all 9 features, after volume log-ratio fix):")
    print(
        compute_descriptive_stats(X_all)[
            ["mean", "std", "min", "50%", "max", "skew", "kurtosis"]
        ].round(5).to_string()
    )
    print("\nVIF (all 9 features):")
    print(compute_vif(X_all).round(3).to_string())

    _, X_pruned = prepare_gmm_inputs(feature_columns=FEATURE_COLUMNS)
    print("\nVIF (pruned 5 features):")
    print(compute_vif(X_pruned).round(3).to_string())

    all_results = []
    pipeline_metadata = {}
    split_meta = None

    for cfg in PIPELINES:
        dates, X = prepare_gmm_inputs(feature_columns=cfg["feature_columns"])
        splits = chronological_split(dates, X)
        if split_meta is None:
            split_meta = build_split_metadata(splits)
        transformer, scaled = scale_splits(
            splits,
            method=cfg["scaler_method"],
            pca_n_components=cfg["pca_n_components"],
        )
        pipeline_metadata[cfg["name"]] = {
            "reg_covar": cfg["reg_covar"],
            "n_init": DEFAULT_N_INIT,
            "preprocessing": extract_preprocessor_metadata(
                transformer,
                cfg["feature_columns"],
                method=cfg["scaler_method"],
                pca_n_components=cfg["pca_n_components"],
            ),
        }

        for cov in ("full", "diag", "tied"):
            res = compare_gmm_components(
                scaled["train"],
                scaled["val"],
                k_values=(2, 3, 4, 5),
                covariance_type=cov,
                reg_covar=cfg["reg_covar"],
                n_init=DEFAULT_N_INIT,
                random_state=42,
                min_cluster_share_threshold=DEFAULT_MIN_CLUSTER_SHARE,
                feature_set=cfg["name"],
                scaler_type=cfg["scaler_method"],
                compute_seed_ari=bool(cfg["compute_seed_ari"] and cov == "full"),
            )
            all_results.append(res)

    report = pd.concat(all_results, ignore_index=True)
    report.to_csv(REPORT_PATH, index=False)

    metadata = {
        "created_at_utc": run_timestamp,
        "source_dataset": str(DETECTOR_DATA_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "total_rows": int(len(dates_all)),
        "date_range": {
            "start_date": dates_all.iloc[0].strftime(DATE_FORMAT),
            "end_date": dates_all.iloc[-1].strftime(DATE_FORMAT),
        },
        "split_config": split_meta,
        "min_cluster_share_threshold": DEFAULT_MIN_CLUSTER_SHARE,
        "note_log_likelihood_comparability": (
            "train_log_likelihood and val_log_likelihood are mean per-sample log-densities "
            "within each pipeline's transformed feature space; compare K and covariance_type "
            "within the same feature_set, not raw densities across different transforms."
        ),
        "pipelines": pipeline_metadata,
        "report_columns": list(report.columns),
    }
    write_metadata_json(REPORT_METADATA_PATH, metadata)

    print(f"\nSaved comparison report: {REPORT_PATH} ({len(report)} rows)")
    print(f"Saved comparison metadata: {REPORT_METADATA_PATH}")
    print("\nFull-Covariance Comparison Summary:")
    cols_show = [
        "feature_set",
        "K",
        "n_params",
        "reg_covar",
        "train_bic",
        "train_log_likelihood",
        "val_log_likelihood",
        "min_cluster_count",
        "min_cluster_share",
        "passes_min_share",
        "mean_seed_ari",
    ]
    print(report[report["covariance_type"] == "full"][cols_show].round(4).to_string(index=False))

    for k in (3, 4):
        inspect_k_hypothesis(
            k=k,
            cov_type="full",
            feature_columns=FEATURE_COLUMNS,
            scaler_method="yeo-johnson",
            reg_covar=DEFAULT_REG_COVAR,
        )


if __name__ == "__main__":
    main()
