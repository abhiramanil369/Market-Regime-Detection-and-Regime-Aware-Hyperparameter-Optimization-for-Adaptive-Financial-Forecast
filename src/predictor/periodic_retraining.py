"""
Periodic expanding-window retraining loop for Module 3 (XGBoost Predictor).

Simulates live deployment across the full out-of-sample val + test timeline (2024-2026)
by periodically refitting XGBoost models every `retrain_every` trading days (~1 quarter)
using the finalized Module 2 Optuna TPE hyperparameter configurations.

Strict causality: at every refit block boundary, training rows whose target_date falls
at or after the block's first prediction date are purged.
"""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.detector.feature_engineering import DATE_FORMAT
from src.optimizer import (
    OPTIMIZER_OUTPUT_DIR,
    REGIME_STUDY_MAP,
    TASK_CONFIG,
    build_forecasting_datasets,
    compute_regression_metrics,
)
from src.predictor.adaptive_predictor import (
    POSTERIOR_COLS,
    PREDICTOR_OUTPUT_DIR,
    REGIME_ORDER,
    AdaptiveRegimePredictor,
)
from src.predictor.baselines import compute_daily_spearman_ic


def run_periodic_retraining(
    tasks: list[str] | None = None,
    retrain_every: int = 63,
    output_dir: Path = PREDICTOR_OUTPUT_DIR,
    optimizer_output_dir: Path = OPTIMIZER_OUTPUT_DIR,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compare static vs periodically refit XGBoost strategies across the full val+test period:
      - static_xgb_global (fit once on train, never updated)
      - periodic_xgb_global (expanding refit every `retrain_every` days)
      - periodic_xgb_regime_hard (expanding refit, hard-switched to active regime)
      - periodic_xgb_regime_posterior_blend (expanding refit, soft GMM posterior blend)
    """
    tasks = tasks or ["volatility", "stock_returns"]
    datasets = build_forecasting_datasets(save_csv=False)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    regime_rows = []

    for task in tasks:
        df = datasets[task].sort_values(["Date", "Symbol"]).reset_index(drop=True)
        target_col = TASK_CONFIG[task]["target_col"]
        train_df = df.loc[df["split"] == "train"].reset_index(drop=True)
        oos_df = df.loc[df["split"].isin(["val", "test"])].reset_index(drop=True)
        oos_dates = np.sort(oos_df["Date"].unique())
        blocks = [
            oos_dates[i : i + retrain_every] for i in range(0, len(oos_dates), retrain_every)
        ]

        print(f"\n{'=' * 80}", flush=True)
        print(
            f"PERIODIC WALK-FORWARD RETRAINING: {task.upper()} "
            f"({len(oos_dates)} OOS days, {len(blocks)} blocks, retrain_every={retrain_every}d)",
            flush=True,
        )
        print("=" * 80, flush=True)

        # Static baseline fit once on train
        t0 = time.perf_counter()
        static_pred_obj = AdaptiveRegimePredictor(
            task=task, optimizer_output_dir=optimizer_output_dir, seed=seed
        ).fit(train_df)
        static_fit_sec = time.perf_counter() - t0
        static_global_preds = static_pred_obj.predict_strategy(oos_df, strategy="xgb_global")

        # Periodic expanding-window refits
        oos_preds = {
            "static_xgb_global": static_global_preds,
            "periodic_xgb_global": np.empty(len(oos_df), dtype=np.float64),
            "periodic_xgb_regime_hard": np.empty(len(oos_df), dtype=np.float64),
            "periodic_xgb_regime_posterior_blend": np.empty(len(oos_df), dtype=np.float64),
        }
        periodic_fit_sec = 0.0
        for block_idx, b_dates in enumerate(blocks):
            b_start = b_dates[0]
            b_end = b_dates[-1]
            # Strict causal purge: only targets strictly observed before b_start
            hist_df = df.loc[(df["Date"] < b_start) & (df["target_date"] < b_start)].reset_index(
                drop=True
            )
            cur_mask = ((oos_df["Date"] >= b_start) & (oos_df["Date"] <= b_end)).to_numpy()
            cur_df = oos_df.loc[cur_mask]

            t_blk = time.perf_counter()
            blk_pred = AdaptiveRegimePredictor(
                task=task, optimizer_output_dir=optimizer_output_dir, seed=seed
            ).fit(hist_df)
            periodic_fit_sec += time.perf_counter() - t_blk

            oos_preds["periodic_xgb_global"][cur_mask] = blk_pred.predict_strategy(
                cur_df, strategy="xgb_global"
            )
            oos_preds["periodic_xgb_regime_hard"][cur_mask] = blk_pred.predict_strategy(
                cur_df, strategy="xgb_regime_hard_switched"
            )
            oos_preds["periodic_xgb_regime_posterior_blend"][cur_mask] = blk_pred.predict_strategy(
                cur_df, strategy="xgb_regime_posterior_blend"
            )

        y_true = oos_df[target_col].to_numpy(dtype=np.float64)
        dates = oos_df["Date"]
        static_rmse = compute_regression_metrics(
            y_true, oos_preds["static_xgb_global"], task=task
        )["rmse"]

        # Save full periodic OOS predictions for plotting / analysis
        pred_export = oos_df[
            ["Date", "Symbol", "split", "regime_label", *POSTERIOR_COLS, target_col]
        ].copy()
        pred_export["Date"] = pred_export["Date"].dt.strftime(DATE_FORMAT)
        for mname, p_arr in oos_preds.items():
            pred_export[f"pred_{mname}"] = p_arr
        task_out = output_dir / task
        task_out.mkdir(parents=True, exist_ok=True)
        pred_export.to_csv(task_out / "periodic_retrain_predictions.csv", index=False)

        for model_name, y_pred in oos_preds.items():
            m = compute_regression_metrics(y_true, y_pred, task=task)
            ic = compute_daily_spearman_ic(dates, y_true, y_pred)
            imp_pct = (static_rmse - m["rmse"]) / static_rmse * 100.0
            fit_sec = static_fit_sec if model_name.startswith("static_") else periodic_fit_sec
            summary_rows.append(
                {
                    "task": task,
                    "retrain_every_days": int(retrain_every),
                    "n_refits": 1 if model_name.startswith("static_") else int(len(blocks)),
                    "model": model_name,
                    "n_rows": int(len(oos_df)),
                    "n_dates": int(len(oos_dates)),
                    "rmse": m["rmse"],
                    "mae": m["mae"],
                    "r2": m["r2"],
                    "rmse_vs_static_global_pct": imp_pct,
                    "mean_daily_ic": ic["mean_ic"],
                    "icir": ic["icir"],
                    "n_ic_dates": ic["n_ic_dates"],
                    "qlike": m.get("qlike", np.nan),
                    "directional_accuracy": m.get("directional_accuracy", np.nan),
                    "total_fit_time_sec": round(fit_sec, 2),
                }
            )
            extra = (
                f"qlike={m['qlike']:.4f}"
                if task == "volatility"
                else f"DA={m['directional_accuracy']:.4f}"
            )
            print(
                f"  [val+test | {model_name:35s}] rmse={m['rmse']:.6f} "
                f"({imp_pct:+5.2f}% vs static) | r2={m['r2']:+.4f} | "
                f"IC={ic['mean_ic']:+.4f} (n={ic['n_ic_dates']:3d}) | {extra} | "
                f"fit={fit_sec:.1f}s",
                flush=True,
            )

            for reg_name in REGIME_ORDER:
                reg_label = REGIME_STUDY_MAP[reg_name]
                mask = (oos_df["regime_label"] == reg_label).to_numpy()
                if not mask.any():
                    continue
                mr = compute_regression_metrics(y_true[mask], y_pred[mask], task=task)
                icr = compute_daily_spearman_ic(dates.iloc[mask], y_true[mask], y_pred[mask])
                st_r = compute_regression_metrics(
                    y_true[mask], oos_preds["static_xgb_global"][mask], task=task
                )["rmse"]
                regime_rows.append(
                    {
                        "task": task,
                        "retrain_every_days": int(retrain_every),
                        "regime_label": reg_label,
                        "model": model_name,
                        "n_rows": int(mask.sum()),
                        "rmse": mr["rmse"],
                        "r2": mr["r2"],
                        "rmse_vs_static_global_pct": (st_r - mr["rmse"]) / st_r * 100.0,
                        "mean_daily_ic": icr["mean_ic"],
                        "n_ic_dates": icr["n_ic_dates"],
                        "qlike": mr.get("qlike", np.nan),
                        "directional_accuracy": mr.get("directional_accuracy", np.nan),
                    }
                )

    summary_df = pd.DataFrame(summary_rows)
    regime_df = pd.DataFrame(regime_rows)
    summary_df.to_csv(output_dir / "periodic_retrain_summary.csv", index=False)
    regime_df.to_csv(output_dir / "periodic_retrain_by_regime.csv", index=False)
    print(f"\nSaved periodic summary: {output_dir / 'periodic_retrain_summary.csv'}", flush=True)
    print(f"Saved periodic regime:  {output_dir / 'periodic_retrain_by_regime.csv'}", flush=True)
    return summary_df, regime_df


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run Module 3 periodic walk-forward XGBoost retraining evaluation."
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=["volatility", "stock_returns"],
        default=["volatility", "stock_returns"],
    )
    parser.add_argument("--retrain-every", type=int, default=63)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_periodic_retraining(tasks=args.tasks, retrain_every=args.retrain_every, seed=args.seed)
