"""
Controlled SNR ablation for stock return forecasting:
  - Targets: raw_1d, excess_1d (stock - nifty), excess_5d (5d stock - 5d nifty)
  - Losses/preprocessing: zero_return, ridge_linear, xgb_mse, xgb_winsor_huber
  - Metrics: RMSE, MAE, R2, Directional Accuracy, Mean Daily Spearman Rank IC, ICIR

Enforces strict forward-horizon split purging so no t+5 target crosses train -> val -> test.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.detector import load_regime_history
from src.detector.feature_engineering import load_dataset
from src.optimizer import (
    RETURN_FEATURES,
    build_forecasting_datasets,
    compute_regression_metrics,
    fit_target_scaler,
    inverse_transform_target,
    transform_target,
)
from src.predictor.baselines import compute_daily_spearman_ic

OUTPUT_PATH = Path(__file__).resolve().parent / "returns_snr_ablation.csv"
POSTERIOR_COLS = ["prob_regime_0", "prob_regime_1", "prob_regime_2"]


def _build_return_targets_df() -> pd.DataFrame:
    base_df = build_forecasting_datasets(save_csv=False)["stock_returns"].copy()

    # Load cleaned NIFTY & stocks strictly to compute forward 1d and 5d returns
    nifty = load_dataset("nifty_cleaned.csv", ["Date", "Close"]).sort_values("Date")
    nifty["nifty_fwd_1d_ret"] = np.log(nifty["Close"].shift(-1) / nifty["Close"])
    nifty["nifty_fwd_5d_ret"] = np.log(nifty["Close"].shift(-5) / nifty["Close"])

    stocks = load_dataset("stocks_cleaned.csv", ["Date", "Symbol", "Close"]).sort_values(
        ["Symbol", "Date"]
    )
    stocks["stock_fwd_5d_ret"] = stocks.groupby("Symbol")["Close"].transform(
        lambda c: np.log(c.shift(-5) / c)
    )
    stocks["target_date_5d"] = stocks.groupby("Symbol")["Date"].shift(-5)

    regimes = load_regime_history(parse_dates=True)[["Date", "split"]].rename(
        columns={"Date": "target_date_5d", "split": "target_split_5d"}
    )

    df = (
        base_df.merge(
            nifty[["Date", "nifty_fwd_1d_ret", "nifty_fwd_5d_ret"]], on="Date", how="inner"
        )
        .merge(
            stocks[["Date", "Symbol", "stock_fwd_5d_ret", "target_date_5d"]],
            on=["Date", "Symbol"],
            how="inner",
        )
        .merge(regimes, on="target_date_5d", how="left")
    )
    df["target_excess_1d"] = df["target_next_day_log_return"] - df["nifty_fwd_1d_ret"]
    df["target_excess_5d"] = df["stock_fwd_5d_ret"] - df["nifty_fwd_5d_ret"]
    return df


def _run_target_ablation(df: pd.DataFrame, target_name: str, target_col: str, purge_5d: bool) -> list[dict]:
    sub = df.dropna(subset=[target_col]).copy()
    if purge_5d:
        sub = sub.loc[sub["split"] == sub["target_split_5d"]].copy()

    feat_cols = [*RETURN_FEATURES, *POSTERIOR_COLS]
    tr = sub.loc[sub["split"] == "train"].reset_index(drop=True)
    va = sub.loc[sub["split"] == "val"].reset_index(drop=True)
    te = sub.loc[sub["split"] == "test"].reset_index(drop=True)

    X_tr = tr[feat_cols].to_numpy(dtype=np.float64)
    y_tr = tr[target_col].to_numpy(dtype=np.float64)
    X_va = va[feat_cols].to_numpy(dtype=np.float64)
    y_va = va[target_col].to_numpy(dtype=np.float64)
    X_te = te[feat_cols].to_numpy(dtype=np.float64)
    y_te = te[target_col].to_numpy(dtype=np.float64)

    # Train-only winsorization (1st / 99th percentile)
    lo, hi = np.quantile(y_tr, [0.01, 0.99])
    y_tr_win = np.clip(y_tr, lo, hi)
    scaler_raw = fit_target_scaler(y_tr)
    scaler_win = fit_target_scaler(y_tr_win)

    models_preds_test: dict[str, np.ndarray] = {}
    models_preds_val: dict[str, np.ndarray] = {}

    # 1. Zero-return baseline
    models_preds_val["zero_return"] = np.zeros_like(y_va)
    models_preds_test["zero_return"] = np.zeros_like(y_te)

    # 2. Ridge baseline (standardized, winsorized train)
    ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=5000.0))])
    ridge.fit(X_tr, y_tr_win)
    models_preds_val["ridge_winsor"] = ridge.predict(X_va)
    models_preds_test["ridge_winsor"] = ridge.predict(X_te)

    # 3. Regularized XGBoost (MSE on z-scored raw target)
    xgb_mse = XGBRegressor(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.02,
        subsample=0.7,
        colsample_bytree=0.6,
        min_child_weight=30,
        reg_alpha=0.1,
        reg_lambda=50.0,
        gamma=0.05,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
    xgb_mse.fit(X_tr, transform_target(y_tr, scaler_raw))
    models_preds_val["xgb_mse"] = inverse_transform_target(xgb_mse.predict(X_va), scaler_raw)
    models_preds_test["xgb_mse"] = inverse_transform_target(xgb_mse.predict(X_te), scaler_raw)

    # 4. Regularized XGBoost (Pseudo-Huber on z-scored winsorized target)
    xgb_huber = XGBRegressor(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.02,
        subsample=0.7,
        colsample_bytree=0.6,
        min_child_weight=30,
        reg_alpha=0.1,
        reg_lambda=50.0,
        gamma=0.05,
        objective="reg:pseudohubererror",
        huber_slope=1.5,
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
    xgb_huber.fit(X_tr, transform_target(y_tr_win, scaler_win))
    models_preds_val["xgb_winsor_huber"] = inverse_transform_target(
        xgb_huber.predict(X_va), scaler_win
    )
    models_preds_test["xgb_winsor_huber"] = inverse_transform_target(
        xgb_huber.predict(X_te), scaler_win
    )

    rows = []
    print(f"\n--- Target: {target_name} (tr={len(tr):,}, va={len(va):,}, te={len(te):,}) ---", flush=True)
    for model_name in models_preds_test:
        for split_name, y_s, p_s, d_s in [
            ("val", y_va, models_preds_val[model_name], va["Date"]),
            ("test", y_te, models_preds_test[model_name], te["Date"]),
        ]:
            m = compute_regression_metrics(y_s, p_s, task="stock_returns")
            ic = compute_daily_spearman_ic(d_s, y_s, p_s)
            rows.append(
                {
                    "target": target_name,
                    "split": split_name,
                    "model": model_name,
                    "n_rows": int(len(y_s)),
                    "rmse": m["rmse"],
                    "mae": m["mae"],
                    "r2": m["r2"],
                    "directional_accuracy": m["directional_accuracy"],
                    "mean_daily_ic": ic["mean_ic"],
                    "icir": ic["icir"],
                    "n_ic_dates": ic["n_ic_dates"],
                }
            )
            if split_name == "test":
                print(
                    f"  [test | {model_name:18s}] rmse={m['rmse']:.6f} | r2={m['r2']:+.5f} | "
                    f"DA={m['directional_accuracy']:.4f} | IC={ic['mean_ic']:+.4f} | ICIR={ic['icir']:+.3f}",
                    flush=True,
                )
    return rows


def main():
    df = _build_return_targets_df()
    rows = []
    rows.extend(_run_target_ablation(df, "raw_1d", "target_next_day_log_return", purge_5d=False))
    rows.extend(_run_target_ablation(df, "excess_1d", "target_excess_1d", purge_5d=False))
    rows.extend(_run_target_ablation(df, "excess_5d", "target_excess_5d", purge_5d=True))
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved returns SNR ablation: {OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
