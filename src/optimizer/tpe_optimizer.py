import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import optuna
import pandas as pd

from src.detector.feature_engineering import DATE_FORMAT
from src.optimizer.forecasting_datasets import (
    REGIME_STUDY_MAP,
    TASK_CONFIG,
    build_forecasting_datasets,
)
from src.optimizer.search_spaces import (
    MODEL_FAMILY,
    build_xgb_model,
    compute_regression_metrics,
    suggest_xgb_params,
)

OPTIMIZER_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
SUMMARY_CSV_PATH = OPTIMIZER_OUTPUT_DIR / "optimization_summary.csv"

STUDY_ORDER = ["global", "low_volatility", "high_volatility", "trending"]
DEFAULT_N_TRIALS = 30
DEFAULT_SEED = 42


def _split_bounds(df: pd.DataFrame) -> dict:
    info = {}
    for sp in ("train", "val", "test"):
        sub = df.loc[df["split"] == sp]
        info[sp] = {
            "n_rows": int(len(sub)),
            "n_dates": int(sub["Date"].nunique()) if not sub.empty else 0,
            "start_date": sub["Date"].min().strftime(DATE_FORMAT) if not sub.empty else None,
            "end_date": sub["Date"].max().strftime(DATE_FORMAT) if not sub.empty else None,
        }
    return info


def _slice_by_study(df: pd.DataFrame, study_name: str) -> pd.DataFrame:
    if study_name == "global":
        return df.copy()
    regime_label = REGIME_STUDY_MAP[study_name]
    return df.loc[df["regime_label"] == regime_label].copy()


def _extract_xy(df: pd.DataFrame, feature_cols: list[str], target_col: str):
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df[target_col].to_numpy(dtype=np.float64)
    return X, y


def _run_single_study(
    task: str,
    study_name: str,
    df_study: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    n_trials: int,
    seed: int,
):
    train_df = df_study.loc[df_study["split"] == "train"]
    val_df = df_study.loc[df_study["split"] == "val"]
    test_df = df_study.loc[df_study["split"] == "test"]

    if train_df.empty or val_df.empty:
        raise ValueError(
            f"Study {task}/{study_name} has insufficient rows: "
            f"train={len(train_df)}, val={len(val_df)}"
        )

    X_train, y_train = _extract_xy(train_df, feature_cols, target_col)
    X_val, y_val = _extract_xy(val_df, feature_cols, target_col)
    X_test, y_test = _extract_xy(test_df, feature_cols, target_col)

    def objective(trial: optuna.Trial) -> float:
        params = suggest_xgb_params(trial)
        model = build_xgb_model(params, random_state=seed)
        model.fit(X_train, y_train)
        preds_val = model.predict(X_val)
        metrics_val = compute_regression_metrics(y_val, preds_val, task=task)
        for k, v in metrics_val.items():
            trial.set_user_attr(f"val_{k}", v)
        return metrics_val["rmse"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(
        study_name=f"{task}_{study_name}",
        direction="minimize",
        sampler=sampler,
    )

    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    duration_sec = round(time.perf_counter() - t0, 2)

    best_params = dict(study.best_params)
    best_model = build_xgb_model(best_params, random_state=seed)
    best_model.fit(X_train, y_train)

    val_preds = best_model.predict(X_val)
    test_preds = best_model.predict(X_test)
    val_metrics = compute_regression_metrics(y_val, val_preds, task=task)
    test_metrics = compute_regression_metrics(y_test, test_preds, task=task)

    history_rows = []
    for trial in study.trials:
        row = {
            "task": task,
            "study_name": study_name,
            "regime_label": "ALL" if study_name == "global" else REGIME_STUDY_MAP[study_name],
            "trial_number": trial.number,
            "state": trial.state.name,
            "value_val_rmse": trial.value,
            "duration_sec": trial.duration.total_seconds() if trial.duration else np.nan,
        }
        for k, v in trial.user_attrs.items():
            row[k] = v
        for k, v in trial.params.items():
            row[f"param_{k}"] = v
        history_rows.append(row)

    return {
        "best_model": best_model,
        "best_params": best_params,
        "best_trial_number": int(study.best_trial.number),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "duration_sec": duration_sec,
        "split_bounds": _split_bounds(df_study),
        "history_df": pd.DataFrame(history_rows),
    }


def _evaluate_global_on_slice(
    global_model,
    df_slice: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    task: str,
) -> tuple[dict, dict]:
    val_df = df_slice.loc[df_slice["split"] == "val"]
    test_df = df_slice.loc[df_slice["split"] == "test"]
    X_val, y_val = _extract_xy(val_df, feature_cols, target_col)
    X_test, y_test = _extract_xy(test_df, feature_cols, target_col)
    return (
        compute_regression_metrics(y_val, global_model.predict(X_val), task=task),
        compute_regression_metrics(y_test, global_model.predict(X_test), task=task),
    )


def load_optimized_config(task: str, study_name: str, output_dir: Path = OPTIMIZER_OUTPUT_DIR) -> dict:
    """Load a saved JSON hyperparameter configuration for downstream Predictor use."""
    cfg_path = output_dir / task / f"{study_name}_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Optimized config not found: {cfg_path}")
    with open(cfg_path, encoding="utf-8") as fh:
        return json.load(fh)


def run_all_studies(
    n_trials: int = DEFAULT_N_TRIALS,
    seed: int = DEFAULT_SEED,
    save_datasets: bool = True,
    output_dir: Path = OPTIMIZER_OUTPUT_DIR,
) -> pd.DataFrame:
    """
    Execute all 8 first-level Optuna TPE studies:
      - volatility: global, low_volatility, high_volatility, trending
      - stock_returns: global, low_volatility, high_volatility, trending

    Writes per-study JSON configs, per-task optimization_history.csv, and a
    combined optimization_summary.csv comparing each regime study against the
    global baseline on the same regime slice of val and untouched test.
    """
    run_timestamp = datetime.now(timezone.utc).isoformat()
    datasets = build_forecasting_datasets(save_csv=save_datasets)
    summary_rows = []

    for task, task_cfg in TASK_CONFIG.items():
        task_df = datasets[task]
        feature_cols = list(task_cfg["features"])
        target_col = task_cfg["target_col"]
        detector_version = str(task_df["model_version"].iloc[0])

        task_dir = output_dir / task
        task_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'=' * 72}")
        print(f"TASK: {task.upper()} ({len(feature_cols)} features, {n_trials} TPE trials/study)")
        print(f"Target: {task_cfg['target_description']}")
        print("=" * 72)

        global_model = None
        task_history = []

        for study_name in STUDY_ORDER:
            df_slice = _slice_by_study(task_df, study_name)
            regime_label = "ALL" if study_name == "global" else REGIME_STUDY_MAP[study_name]

            res = _run_single_study(
                task=task,
                study_name=study_name,
                df_study=df_slice,
                feature_cols=feature_cols,
                target_col=target_col,
                n_trials=n_trials,
                seed=seed,
            )

            if study_name == "global":
                global_model = res["best_model"]
                base_val = res["val_metrics"]
                base_test = res["test_metrics"]
            else:
                base_val, base_test = _evaluate_global_on_slice(
                    global_model, df_slice, feature_cols, target_col, task=task
                )

            val_imp_pct = (
                (base_val["rmse"] - res["val_metrics"]["rmse"]) / base_val["rmse"] * 100.0
            )
            test_imp_pct = (
                (base_test["rmse"] - res["test_metrics"]["rmse"]) / base_test["rmse"] * 100.0
            )

            extra_key = "qlike" if task == "volatility" else "directional_accuracy"
            config_payload = {
                "task": task,
                "study_name": study_name,
                "regime_label": regime_label,
                "model_family": MODEL_FAMILY,
                "optimizer": "optuna_tpe",
                "n_trials": int(n_trials),
                "random_seed": int(seed),
                "created_at_utc": run_timestamp,
                "detector_model_version": detector_version,
                "target_column": target_col,
                "target_description": task_cfg["target_description"],
                "feature_columns": feature_cols,
                "split_bounds": res["split_bounds"],
                "best_trial_number": res["best_trial_number"],
                "best_params": res["best_params"],
                "val_metrics": res["val_metrics"],
                "test_metrics": res["test_metrics"],
                "global_baseline_on_same_slice": {
                    "val_metrics": base_val,
                    "test_metrics": base_test,
                },
                "val_rmse_improvement_vs_global_pct": round(float(val_imp_pct), 4),
                "test_rmse_improvement_vs_global_pct": round(float(test_imp_pct), 4),
                "study_duration_sec": res["duration_sec"],
            }

            cfg_path = task_dir / f"{study_name}_config.json"
            with open(cfg_path, "w", encoding="utf-8") as fh:
                json.dump(config_payload, fh, indent=2)

            task_history.append(res["history_df"])
            summary_rows.append(
                {
                    "task": task,
                    "study_name": study_name,
                    "regime_label": regime_label,
                    "model_family": MODEL_FAMILY,
                    "n_trials": int(n_trials),
                    "train_rows": res["split_bounds"]["train"]["n_rows"],
                    "val_rows": res["split_bounds"]["val"]["n_rows"],
                    "test_rows": res["split_bounds"]["test"]["n_rows"],
                    "best_trial_number": res["best_trial_number"],
                    "best_val_rmse": res["val_metrics"]["rmse"],
                    "best_val_mae": res["val_metrics"]["mae"],
                    "best_val_r2": res["val_metrics"]["r2"],
                    "best_test_rmse": res["test_metrics"]["rmse"],
                    "best_test_mae": res["test_metrics"]["mae"],
                    "best_test_r2": res["test_metrics"]["r2"],
                    "global_val_rmse_on_slice": base_val["rmse"],
                    "global_test_rmse_on_slice": base_test["rmse"],
                    "val_rmse_improvement_pct": val_imp_pct,
                    "test_rmse_improvement_pct": test_imp_pct,
                    f"val_{extra_key}": res["val_metrics"][extra_key],
                    f"test_{extra_key}": res["test_metrics"][extra_key],
                    "study_duration_sec": res["duration_sec"],
                    "best_params_json": json.dumps(res["best_params"]),
                }
            )

            print(
                f"  [{study_name:15s}] rows(tr/va/te)="
                f"{res['split_bounds']['train']['n_rows']}/"
                f"{res['split_bounds']['val']['n_rows']}/"
                f"{res['split_bounds']['test']['n_rows']} | "
                f"val_rmse={res['val_metrics']['rmse']:.6f} "
                f"(vs global {val_imp_pct:+.2f}%) | "
                f"test_rmse={res['test_metrics']['rmse']:.6f} "
                f"(vs global {test_imp_pct:+.2f}%) | "
                f"{extra_key}_test={res['test_metrics'][extra_key]:.4f} | "
                f"{res['duration_sec']:.1f}s"
            )

        history_path = task_dir / "optimization_history.csv"
        pd.concat(task_history, ignore_index=True).to_csv(history_path, index=False)
        print(f"Saved optimization history: {history_path}")

    summary_df = pd.DataFrame(summary_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "optimization_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSaved optimization summary: {summary_path}")
    return summary_df


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run first-level Optuna TPE studies for global and regime-specific XGBoost."
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=DEFAULT_N_TRIALS,
        help=f"Optuna TPE trials per study (default: {DEFAULT_N_TRIALS})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for TPE sampler and XGBoost (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--no-save-datasets",
        action="store_true",
        help="Do not write intermediate forecasting CSV datasets to data/processed/optimizer.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_all_studies(
        n_trials=args.n_trials,
        seed=args.seed,
        save_datasets=not args.no_save_datasets,
    )
