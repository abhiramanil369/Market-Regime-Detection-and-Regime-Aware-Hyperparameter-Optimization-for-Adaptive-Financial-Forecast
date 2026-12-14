from pathlib import Path
import numpy as np
import pandas as pd

from src.detector.gmm_detector import (
    DATE_FORMAT,
    PROJECT_ROOT,
    chronological_split,
    compare_gmm_components,
    compute_descriptive_stats,
    evaluate_cluster_quality,
    evaluate_temporal_stability,
    prepare_gmm_inputs,
    scale_splits,
    summarize_clusters,
    train_gmm,
    validate_and_clean_gmm_inputs,
)

REPORT_PATH = PROJECT_ROOT / "experiments" / "gmm_k_comparison.csv"


def inspect_k3_hypothesis(cov_type: str = "full"):
    """Fit K=3 GMM and inspect cluster profiles to validate the 3-regime hypothesis."""
    dates, X = validate_and_clean_gmm_inputs(*prepare_gmm_inputs())
    splits = chronological_split(dates, X)
    _, scaled = scale_splits(splits)

    gmm = train_gmm(scaled["train"], n_components=3, covariance_type=cov_type)
    raw_train = gmm.predict(scaled["train"])
    ordered_raw_ids, means, medians = summarize_clusters(splits["train"][1], raw_train)

    raw_to_canonical = {raw_id: idx for idx, raw_id in enumerate(ordered_raw_ids)}
    train_canonical = np.array([raw_to_canonical[r] for r in raw_train], dtype=int)

    print(f"\n{'=' * 70}")
    print(f"K = 3 VALIDATION (covariance_type={cov_type})")
    print("=" * 70)
    print("\nTrain Cluster Means (unscaled, sorted low -> high 20d volatility):")
    print(means.round(6).to_string())
    print("\nTrain Cluster Medians (unscaled):")
    print(medians.round(6).to_string())

    for split_name in ("train", "val", "test"):
        X_s = scaled[split_name]
        raw_s = gmm.predict(X_s)
        labels_s = np.array([raw_to_canonical[r] for r in raw_s], dtype=int)
        probs_s = gmm.predict_proba(X_s)[:, ordered_raw_ids]
        qual = evaluate_cluster_quality(X_s, labels_s, gmm)
        stab = evaluate_temporal_stability(labels_s, k=3)
        counts = np.bincount(labels_s, minlength=3)
        shares = np.round(counts / len(labels_s) * 100, 2)
        print(
            f"\n[{split_name.upper()}] n={len(labels_s)} "
            f"({splits[split_name][0].iloc[0].strftime(DATE_FORMAT)} to "
            f"{splits[split_name][0].iloc[-1].strftime(DATE_FORMAT)})"
        )
        print(f"  Cluster counts: {counts.tolist()} | shares (%): {shares.tolist()}")
        print(
            f"  Quality: log_lik={qual['log_likelihood']:.4f}, "
            f"silhouette={qual['silhouette']:.4f}, "
            f"DB={qual['davies_bouldin']:.4f}, "
            f"CH={qual['calinski_harabasz']:.2f}, "
            f"mean_conf={probs_s.max(axis=1).mean():.4f}"
        )
        print(
            f"  Stability: avg_duration={stab['avg_regime_duration_days']:.2f}d, "
            f"median_duration={stab['median_regime_duration_days']:.1f}d, "
            f"switches={stab['num_switches']}"
        )
        print("  Transition Matrix (rows=from, cols=to):")
        print(np.round(stab["transition_matrix"], 3))

    # Sanity check March 2020 COVID crash window in train
    train_dates = splits["train"][0]
    covid_mask = (train_dates >= "2020-02-20") & (train_dates <= "2020-04-30")
    if covid_mask.any():
        covid_counts = np.bincount(train_canonical[covid_mask.to_numpy()], minlength=3)
        print(f"\nCOVID-19 window (20-02-2020 to 30-04-2020) canonical cluster counts: {covid_counts.tolist()}")


def main():
    dates, X = validate_and_clean_gmm_inputs(*prepare_gmm_inputs())
    print("\nDescriptive Statistics:")
    print(
        compute_descriptive_stats(X)[
            ["mean", "std", "min", "50%", "max", "skew", "kurtosis"]
        ].round(5).to_string()
    )

    splits = chronological_split(dates, X)
    _, scaled = scale_splits(splits)

    results = [
        compare_gmm_components(
            scaled["train"],
            scaled["val"],
            k_values=(2, 3, 4, 5),
            covariance_type=cov,
        )
        for cov in ("full", "diag", "tied")
    ]
    report = pd.concat(results, ignore_index=True)
    report.to_csv(REPORT_PATH, index=False)
    print("\nK = 2..5 Comparison Table:")
    print(report.round(4).to_string(index=False))

    for cov in ("full", "diag", "tied"):
        inspect_k3_hypothesis(cov)


if __name__ == "__main__":
    main()
