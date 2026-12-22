"""
End-to-end closed-loop orchestration for the adaptive financial forecasting framework:

    Module 1 (Detector)  -->  Module 2 (Optimizer: Optuna TPE)  -->  Module 3 (Predictor: XGBoost)
             ^                                                                   |
             +-------------- rolling error drift monitor (re-opt trigger) -------+
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.detector import REGIME_OUTPUT_PATH, run_gmm_pipeline
from src.optimizer import (
    OPTIMIZER_OUTPUT_DIR,
    TASK_CONFIG,
    run_all_studies,
)
from src.predictor import (
    PREDICTOR_OUTPUT_DIR,
    run_benchmark,
    run_periodic_retraining,
)

DRIFT_REPORT_PATH = PREDICTOR_OUTPUT_DIR / "drift_monitor_report.json"


def check_error_drift(
    tasks: list[str] | None = None,
    rolling_days: int = 42,
    drift_threshold_ratio: float = 1.20,
    predictor_output_dir: Path = PREDICTOR_OUTPUT_DIR,
    optimizer_output_dir: Path = OPTIMIZER_OUTPUT_DIR,
) -> dict:
    """
    Closed-loop feedback check: compare each task's recent rolling daily RMSE (last
    `rolling_days` trading days of test) against its validation RMSE from Module 2.
    Flags `reoptimize_recommended=True` if error exceeds `drift_threshold_ratio * val_rmse`.
    """
    tasks = tasks or list(TASK_CONFIG.keys())
    report: dict = {
        "rolling_days": int(rolling_days),
        "drift_threshold_ratio": float(drift_threshold_ratio),
        "tasks": {},
    }

    for task in tasks:
        pred_path = Path(predictor_output_dir) / task / "test_predictions.csv"
        cfg_path = Path(optimizer_output_dir) / task / "global_config.json"
        if not pred_path.exists() or not cfg_path.exists():
            report["tasks"][task] = {"status": "missing_artifacts", "reoptimize_recommended": False}
            continue

        pred_df = pd.read_csv(pred_path)
        with open(cfg_path, encoding="utf-8") as fh:
            cfg = json.load(fh)

        target_col = TASK_CONFIG[task]["target_col"]
        pred_col = "pred_xgb_regime_posterior_blend"
        if pred_col not in pred_df.columns:
            pred_col = "pred_xgb_global"

        pred_df["sq_err"] = (pred_df[target_col] - pred_df[pred_col]) ** 2
        pred_df["Date_dt"] = pd.to_datetime(pred_df["Date"], format="%d-%m-%Y")
        daily_rmse = (
            pred_df.groupby("Date_dt")["sq_err"].mean().pow(0.5).sort_index()
        )
        recent = daily_rmse.tail(rolling_days)
        recent_rmse = float(np.sqrt(np.mean(recent.to_numpy() ** 2)))
        ref_val_rmse = float(cfg["val_metrics"]["rmse"])
        ratio = recent_rmse / ref_val_rmse if ref_val_rmse > 0 else np.nan
        triggered = bool(ratio > drift_threshold_ratio)

        report["tasks"][task] = {
            "status": "ok",
            "strategy_monitored": pred_col,
            "reference_val_rmse": ref_val_rmse,
            "recent_test_rmse": recent_rmse,
            "rmse_ratio": round(ratio, 4),
            "reoptimize_recommended": triggered,
        }

    Path(predictor_output_dir).mkdir(parents=True, exist_ok=True)
    with open(DRIFT_REPORT_PATH, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report


def run_framework(
    skip_detector: bool = False,
    skip_optimizer: bool = False,
    skip_periodic: bool = False,
    n_trials: int = 25,
    cv_folds: int = 3,
    weight_floor: float = 0.15,
    retrain_every: int = 63,
    drift_threshold_ratio: float = 1.20,
    seed: int = 42,
):
    """Execute the full Detector -> Optimizer -> Predictor -> Drift Monitor pipeline."""
    print("\n" + "#" * 80, flush=True)
    print("ADAPTIVE FINANCIAL FORECASTING FRAMEWORK — END-TO-END RUN", flush=True)
    print("#" * 80, flush=True)

    if skip_detector and REGIME_OUTPUT_PATH.exists():
        print(f"\n[1/4] Skipping Detector (reusing {REGIME_OUTPUT_PATH})", flush=True)
    else:
        print("\n[1/4] Running Module 1: GMM Market Regime Detector...", flush=True)
        run_gmm_pipeline()

    if skip_optimizer:
        print(f"\n[2/4] Skipping Optimizer (reusing {OPTIMIZER_OUTPUT_DIR})", flush=True)
    else:
        print("\n[2/4] Running Module 2: Optuna TPE Regime-Aware Optimizer...", flush=True)
        run_all_studies(
            n_trials=n_trials,
            seed=seed,
            n_cv_folds=cv_folds,
            weight_floor=weight_floor,
            save_datasets=True,
        )

    print("\n[3/4] Running Module 3: XGBoost Predictor Benchmark...", flush=True)
    run_benchmark(seed=seed, save_artifacts=True)

    if not skip_periodic:
        print("\n[3b/4] Running Module 3: Periodic Walk-Forward Retraining...", flush=True)
        run_periodic_retraining(retrain_every=retrain_every, seed=seed)

    print("\n[4/4] Running Closed-Loop Error Drift Monitor...", flush=True)
    report = check_error_drift(drift_threshold_ratio=drift_threshold_ratio)
    for task, info in report["tasks"].items():
        if info.get("status") == "ok":
            flag = "TRIGGER RE-OPT" if info["reoptimize_recommended"] else "STABLE"
            print(
                f"  [{task:13s}] recent_rmse={info['recent_test_rmse']:.6f} vs "
                f"val_ref={info['reference_val_rmse']:.6f} "
                f"(ratio={info['rmse_ratio']:.2f}x) -> {flag}",
                flush=True,
            )
    print(f"Saved drift monitor report: {DRIFT_REPORT_PATH}", flush=True)


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run the end-to-end Detector -> Optimizer -> Predictor -> Drift Monitor loop."
    )
    parser.add_argument("--skip-detector", action="store_true")
    parser.add_argument("--skip-optimizer", action="store_true")
    parser.add_argument("--skip-periodic", action="store_true")
    parser.add_argument("--n-trials", type=int, default=25)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--weight-floor", type=float, default=0.15)
    parser.add_argument("--retrain-every", type=int, default=63)
    parser.add_argument("--drift-threshold-ratio", type=float, default=1.20)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_framework(
        skip_detector=args.skip_detector,
        skip_optimizer=args.skip_optimizer,
        skip_periodic=args.skip_periodic,
        n_trials=args.n_trials,
        cv_folds=args.cv_folds,
        weight_floor=args.weight_floor,
        retrain_every=args.retrain_every,
        drift_threshold_ratio=args.drift_threshold_ratio,
        seed=args.seed,
    )
