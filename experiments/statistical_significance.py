"""
Panel Diebold-Mariano (DM) statistical significance tests on untouched test predictions.

Aggregates squared-error loss differentials by trading date (cross-sectional mean per day)
so correlated stock returns on the same day do not artificially inflate t-statistics, then
applies a Newey-West HAC variance estimator (lag L = 5 trading days) and two-sided normal
p-value. Also runs a one-sample Newey-West t-test on daily cross-sectional Spearman Rank IC.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from src.optimizer import TASK_CONFIG
from src.predictor import PREDICTOR_OUTPUT_DIR

OUTPUT_PATH = Path(__file__).resolve().parent / "statistical_significance.csv"


def _newey_west_mean_se(series: np.ndarray, max_lag: int = 5) -> float:
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 5:
        return np.nan
    dx = x - np.mean(x)
    gamma0 = float(np.dot(dx, dx) / n)
    var = gamma0
    for lag in range(1, min(max_lag, n - 1) + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        cov = float(np.dot(dx[lag:], dx[:-lag]) / n)
        var += 2.0 * weight * cov
    return float(np.sqrt(max(var, 0.0) / n))


def diebold_mariano_daily_mse(
    df: pd.DataFrame,
    target_col: str,
    model_a_col: str,
    model_b_col: str,
    max_lag: int = 5,
) -> dict:
    """
    H0: E[L(e_A) - L(e_B)] = 0 on daily cross-sectionally averaged MSE.
    Negative dm_stat means model_A has lower MSE than model_B.
    """
    y = df[target_col].to_numpy(dtype=np.float64)
    loss_a = (y - df[model_a_col].to_numpy(dtype=np.float64)) ** 2
    loss_b = (y - df[model_b_col].to_numpy(dtype=np.float64)) ** 2
    d_df = pd.DataFrame({"Date": df["Date"], "diff": loss_a - loss_b})
    daily_d = d_df.groupby("Date", sort=True)["diff"].mean().to_numpy(dtype=np.float64)

    mean_d = float(np.mean(daily_d))
    se_d = _newey_west_mean_se(daily_d, max_lag=max_lag)
    if not np.isfinite(se_d) or se_d <= 1e-18:
        return {"n_dates": int(len(daily_d)), "mean_mse_diff": mean_d, "dm_stat": np.nan, "p_value": np.nan}
    dm_stat = mean_d / se_d
    p_val = float(2.0 * (1.0 - norm.cdf(abs(dm_stat))))
    return {
        "n_dates": int(len(daily_d)),
        "mean_mse_diff": mean_d,
        "dm_stat": float(dm_stat),
        "p_value": p_val,
    }


def daily_ic_significance(
    df: pd.DataFrame,
    target_col: str,
    pred_col: str,
    min_stocks: int = 10,
    max_lag: int = 5,
) -> dict:
    ics = []
    for _, grp in df.groupby("Date", sort=True):
        if len(grp) < min_stocks or grp[pred_col].nunique() <= 1:
            continue
        corr, _ = spearmanr(grp[target_col], grp[pred_col])
        if np.isfinite(corr):
            ics.append(float(corr))
    if len(ics) < 5:
        return {"ic_n_dates": len(ics), "mean_ic": np.nan, "ic_t_stat": np.nan, "ic_p_value": np.nan}
    arr = np.asarray(ics, dtype=np.float64)
    mean_ic = float(np.mean(arr))
    se = _newey_west_mean_se(arr, max_lag=max_lag)
    t_stat = mean_ic / se if se > 1e-12 else np.nan
    p_val = float(2.0 * (1.0 - norm.cdf(abs(t_stat)))) if np.isfinite(t_stat) else np.nan
    return {
        "ic_n_dates": int(len(arr)),
        "mean_ic": mean_ic,
        "ic_t_stat": float(t_stat) if np.isfinite(t_stat) else np.nan,
        "ic_p_value": p_val,
    }


def main():
    pairs_by_task = {
        "volatility": [
            ("xgb_global", "har_rv_linear"),
            ("xgb_global", "persistence_20d"),
            ("xgb_regime_posterior_blend", "har_rv_linear"),
            ("xgb_regime_posterior_blend", "xgb_global"),
            ("xgb_regime_hard_switched", "xgb_global"),
            ("xgb_global_with_posteriors", "xgb_global"),
        ],
        "stock_returns": [
            ("xgb_global", "zero_return"),
            ("xgb_global", "ridge_linear"),
            ("xgb_regime_posterior_blend", "zero_return"),
            ("xgb_regime_posterior_blend", "ridge_linear"),
            ("xgb_regime_posterior_blend", "xgb_global"),
            ("xgb_regime_hard_switched", "xgb_global"),
        ],
    }

    rows = []
    for task, pairs in pairs_by_task.items():
        pred_path = PREDICTOR_OUTPUT_DIR / task / "test_predictions.csv"
        df = pd.read_csv(pred_path)
        df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
        target_col = TASK_CONFIG[task]["target_col"]

        print(f"\n=== DIEBOLD-MARIANO PANEL TESTS (NW lag=5): {task.upper()} ===", flush=True)
        for model_a, model_b in pairs:
            col_a = f"pred_{model_a}"
            col_b = f"pred_{model_b}"
            dm = diebold_mariano_daily_mse(df, target_col, col_a, col_b, max_lag=5)
            ic_a = daily_ic_significance(df, target_col, col_a, max_lag=5)
            better = model_a if dm["dm_stat"] < 0 else model_b
            sig = (
                "***" if dm["p_value"] < 0.001
                else "**" if dm["p_value"] < 0.01
                else "*" if dm["p_value"] < 0.05
                else ""
            )
            print(
                f"  {model_a:26s} vs {model_b:15s} | DM={dm['dm_stat']:+7.3f} (p={dm['p_value']:.4f}{sig:3s}, "
                f"lower MSE: {better}) | IC_A={ic_a['mean_ic']:+.4f} (t={ic_a['ic_t_stat']:+.2f}, "
                f"p={ic_a['ic_p_value']:.4f}, n={ic_a['ic_n_dates']})",
                flush=True,
            )
            rows.append(
                {
                    "task": task,
                    "model_a": model_a,
                    "model_b": model_b,
                    "lower_mse_model": better,
                    **dm,
                    **ic_a,
                }
            )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved statistical significance report: {OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
