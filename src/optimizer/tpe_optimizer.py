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
    REGIME_PROB_COL_MAP,
    REGIME_STUDY_MAP,
    TASK_CONFIG,
    VOL_EPS,
    build_forecasting_datasets,
)
from src.optimizer.search_spaces import (
    MODEL_FAMILY,
    build_xgb_model,
    compute_prediction_diagnostics,
    compute_regression_metrics,
    fit_target_scaler,
    inverse_transform_target,
    suggest_xgb_params,
    transform_target,
    winsorize_train_targets,
)

OPTIMIZER_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
SUMMARY_CSV_PATH = OPTIMIZER_OUTPUT_DIR / "optimization_summary.csv"

STUDY_ORDER = ["global", "low_volatility", "high_volatility", "trending"]
DEFAULT_N_TRIALS = 25
DEFAULT_SEED = 42
DEFAULT_CV_FOLDS = 3
DEFAULT_WEIGHT_FLOOR = 0.15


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


def _compute_sample_weights(
    df: pd.DataFrame,
    study_name: str,
    use_soft_weights: bool,
    weight_floor: float,
) -> np.ndarray | None:
    if study_name == "global" or not use_soft_weights:
        return None
    prob_col = REGIME_PROB_COL_MAP[study_name]
    probs = np.clip(df[prob_col].to_numpy(dtype=np.float64), 0.0, 1.0)
    raw_w = weight_floor + (1.0 - weight_floor) * probs
    mean_w = float(np.mean(raw_w))
    if mean_w <= 0.0:
        raise ValueError(f"Invalid mean sample weight for {study_name}: {mean_w}")
    return raw_w / mean_w


def _predict_original_units(
    model,
    X: np.ndarray,
    scaler: dict,
    anchor: np.ndarray | None = None,
    use_log_ratio: bool = False,
) -> np.ndarray:
    pred_model = inverse_transform_target(model.predict(X), scaler)
    if use_log_ratio:
        if anchor is None:
            raise ValueError("anchor array is required when use_log_ratio=True")
        pred_vol = np.exp(np.clip(pred_model, -10.0, 10.0)) * (anchor + VOL_EPS) - VOL_EPS
        return np.maximum(pred_vol, VOL_EPS)
    return pred_model


def _weighted_rmse(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray | None) -> float:
    sq_err = (np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)) ** 2
    if weights is None:
        return float(np.sqrt(np.mean(sq_err)))
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        return float(np.sqrt(np.mean(sq_err)))
    return float(np.sqrt(np.sum(w * sq_err) / w_sum))


def _build_date_cv_folds(train_df: pd.DataFrame, n_folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Build purged expanding-window date-grouped walk-forward CV folds strictly inside train_df.

    Splits unique sorted trading dates into (n_folds + 2) contiguous blocks so the first
    training window covers ~2/(n_folds+2) of the train timeline and every validation fold
    is a disjoint future block with no target_date crossing the fold boundary.
    """
    unique_dates = np.sort(train_df["Date"].unique())
    n_blocks = n_folds + 2
    if len(unique_dates) < n_blocks * 5:
        raise ValueError(
            f"Not enough unique train dates ({len(unique_dates)}) for {n_folds} CV folds."
        )
    blocks = np.array_split(unique_dates, n_blocks)
    dates = train_df["Date"].to_numpy()
    target_dates = train_df["target_date"].to_numpy()

    folds = []
    for k in range(n_folds):
        tr_end = blocks[k + 1][-1]
        va_start = blocks[k + 2][0]
        va_end = blocks[k + 2][-1]
        tr_mask = (dates <= tr_end) & (target_dates <= tr_end)
        va_mask = (dates >= va_start) & (dates <= va_end) & (target_dates <= va_end)
        tr_idx = np.flatnonzero(tr_mask)
        va_idx = np.flatnonzero(va_mask)
        if tr_idx.size > 0 and va_idx.size > 0:
            folds.append((tr_idx, va_idx))
    if not folds:
        raise ValueError("Failed to construct any valid walk-forward CV folds.")
    return folds


def _run_single_study(
    task: str,
    study_name: str,
    full_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    model_target_col: str,
    anchor_col: str | None,
    use_log_ratio: bool,
    objective_name: str,
    huber_slope: float | None,
    winsorize_quantiles: tuple[float, float] | None,
    use_soft_weights: bool,
    weight_floor: float,
    n_cv_folds: int,
    n_trials: int,
    seed: int,
):
    eval_slice_df = _slice_by_study(full_df, study_name)
    train_source_df = full_df if (study_name == "global" or use_soft_weights) else eval_slice_df

    train_df = train_source_df.loc[train_source_df["split"] == "train"].reset_index(drop=True)
    train_eval_slice = eval_slice_df.loc[eval_slice_df["split"] == "train"]
    val_eval_slice = eval_slice_df.loc[eval_slice_df["split"] == "val"]
    test_eval_slice = eval_slice_df.loc[eval_slice_df["split"] == "test"]

    if train_df.empty or val_eval_slice.empty or test_eval_slice.empty:
        raise ValueError(
            f"Study {task}/{study_name} has insufficient rows: "
            f"train={len(train_df)}, val_slice={len(val_eval_slice)}, test_slice={len(test_eval_slice)}"
        )

    X_train = train_df[feature_cols].to_numpy(dtype=np.float64)
    y_train_raw = train_df[target_col].to_numpy(dtype=np.float64)
    y_train_model = train_df[model_target_col].to_numpy(dtype=np.float64)
    anchor_train = train_df[anchor_col].to_numpy(dtype=np.float64) if anchor_col else None
    eval_probs_train = (
        None
        if study_name == "global"
        else np.clip(train_df[REGIME_PROB_COL_MAP[study_name]].to_numpy(dtype=np.float64), 0.0, 1.0)
    )
    w_train_full = _compute_sample_weights(
        train_df, study_name=study_name, use_soft_weights=use_soft_weights, weight_floor=weight_floor
    )

    # Precompute purged date-grouped walk-forward CV folds strictly inside train_df
    cv_folds_raw = _build_date_cv_folds(train_df, n_folds=n_cv_folds)
    cv_folds = []
    for tr_idx, va_idx in cv_folds_raw:
        if study_name == "global" or not use_soft_weights:
            w_tr = None
        else:
            p_tr = eval_probs_train[tr_idx]
            rw = weight_floor + (1.0 - weight_floor) * p_tr
            w_tr = rw / float(np.mean(rw))
        y_tr_fit = y_train_model[tr_idx]
        if winsorize_quantiles is not None:
            y_tr_fit, _ = winsorize_train_targets(y_tr_fit, winsorize_quantiles)
        scaler_tr = fit_target_scaler(y_tr_fit, sample_weight=w_tr)
        y_tr_scaled = transform_target(y_tr_fit, scaler_tr)
        va_weights = None if study_name == "global" else eval_probs_train[va_idx]
        cv_folds.append((tr_idx, va_idx, w_tr, scaler_tr, y_tr_scaled, va_weights))

    def objective(trial: optuna.Trial) -> float:
        params = suggest_xgb_params(trial)
        fold_rmses = []
        fold_std_ratios = []
        any_collapsed = False
        for tr_idx, va_idx, w_tr, scaler_tr, y_tr_scaled, va_weights in cv_folds:
            model = build_xgb_model(
                params,
                random_state=seed,
                objective=objective_name,
                huber_slope=huber_slope,
            )
            model.fit(X_train[tr_idx], y_tr_scaled, sample_weight=w_tr)
            anchor_va = anchor_train[va_idx] if anchor_train is not None else None
            preds_va = _predict_original_units(
                model,
                X_train[va_idx],
                scaler_tr,
                anchor=anchor_va,
                use_log_ratio=use_log_ratio,
            )
            fold_rmses.append(_weighted_rmse(y_train_raw[va_idx], preds_va, va_weights))
            diag_va = compute_prediction_diagnostics(y_train_raw[va_idx], preds_va)
            fold_std_ratios.append(diag_va["pred_std_ratio"])
            if diag_va["is_collapsed"]:
                any_collapsed = True

        mean_rmse = float(np.mean(fold_rmses))
        trial.set_user_attr("cv_mean_rmse", mean_rmse)
        trial.set_user_attr("cv_std_rmse", float(np.std(fold_rmses)))
        trial.set_user_attr("cv_fold_rmses_json", json.dumps([round(x, 6) for x in fold_rmses]))
        trial.set_user_attr("cv_mean_pred_std_ratio", float(np.mean(fold_std_ratios)))
        trial.set_user_attr("cv_any_collapsed", bool(any_collapsed))
        return mean_rmse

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

    # Final refit on full train_df with best CV hyperparameters
    best_params = dict(study.best_params)
    y_train_fit = y_train_model
    winsor_info = None
    if winsorize_quantiles is not None:
        y_train_fit, winsor_info = winsorize_train_targets(y_train_fit, winsorize_quantiles)
    target_scaler = fit_target_scaler(y_train_fit, sample_weight=w_train_full)
    y_train_scaled = transform_target(y_train_fit, target_scaler)
    best_model = build_xgb_model(
        best_params,
        random_state=seed,
        objective=objective_name,
        huber_slope=huber_slope,
    )
    best_model.fit(X_train, y_train_scaled, sample_weight=w_train_full)

    def _eval_df(df_part: pd.DataFrame) -> tuple[dict, dict, np.ndarray]:
        Xp = df_part[feature_cols].to_numpy(dtype=np.float64)
        yp = df_part[target_col].to_numpy(dtype=np.float64)
        ap = df_part[anchor_col].to_numpy(dtype=np.float64) if anchor_col else None
        preds = _predict_original_units(
            best_model, Xp, target_scaler, anchor=ap, use_log_ratio=use_log_ratio
        )
        return (
            compute_regression_metrics(yp, preds, task=task),
            compute_prediction_diagnostics(yp, preds),
            preds,
        )

    train_metrics, _, _ = _eval_df(train_eval_slice)
    val_metrics, val_diag, _ = _eval_df(val_eval_slice)
    test_metrics, test_diag, _ = _eval_df(test_eval_slice)

    # Reference baselines evaluated on the exact same regime slices
    slice_train_mean = float(train_eval_slice[target_col].mean())
    y_val_slice = val_eval_slice[target_col].to_numpy(dtype=np.float64)
    y_test_slice = test_eval_slice[target_col].to_numpy(dtype=np.float64)
    const_val_metrics = compute_regression_metrics(
        y_val_slice, np.full_like(y_val_slice, slice_train_mean), task=task
    )
    const_test_metrics = compute_regression_metrics(
        y_test_slice, np.full_like(y_test_slice, slice_train_mean), task=task
    )

    persistence_baseline = None
    if task == "volatility" and anchor_col:
        pers_val = np.maximum(val_eval_slice[anchor_col].to_numpy(dtype=np.float64), VOL_EPS)
        pers_test = np.maximum(test_eval_slice[anchor_col].to_numpy(dtype=np.float64), VOL_EPS)
        persistence_baseline = {
            "val_metrics": compute_regression_metrics(y_val_slice, pers_val, task=task),
            "test_metrics": compute_regression_metrics(y_test_slice, pers_test, task=task),
        }

    n_collapsed_trials = sum(
        1 for t in study.trials if bool(t.user_attrs.get("cv_any_collapsed", False))
    )

    history_rows = []
    for trial in study.trials:
        row = {
            "task": task,
            "study_name": study_name,
            "regime_label": "ALL" if study_name == "global" else REGIME_STUDY_MAP[study_name],
            "trial_number": trial.number,
            "state": trial.state.name,
            "value_cv_rmse": trial.value,
            "duration_sec": trial.duration.total_seconds() if trial.duration else np.nan,
        }
        for k, v in trial.user_attrs.items():
            row[k] = v
        for k, v in trial.params.items():
            row[f"param_{k}"] = v
        history_rows.append(row)

    return {
        "best_model": best_model,
        "target_scaler": target_scaler,
        "winsor_info": winsor_info,
        "best_params": best_params,
        "best_trial_number": int(study.best_trial.number),
        "best_cv_rmse": float(study.best_value),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "val_diagnostics": val_diag,
        "test_diagnostics": test_diag,
        "n_collapsed_trials": int(n_collapsed_trials),
        "const_baseline": {
            "val_metrics": const_val_metrics,
            "test_metrics": const_test_metrics,
        },
        "persistence_baseline": persistence_baseline,
        "duration_sec": duration_sec,
        "train_fit_rows": int(len(train_df)),
        "train_fit_dates": int(train_df["Date"].nunique()),
        "split_bounds": _split_bounds(eval_slice_df),
        "history_df": pd.DataFrame(history_rows),
    }


def _evaluate_global_on_slice(
    global_model,
    global_scaler: dict,
    df_slice: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    anchor_col: str | None,
    use_log_ratio: bool,
    task: str,
) -> tuple[dict, dict]:
    val_df = df_slice.loc[df_slice["split"] == "val"]
    test_df = df_slice.loc[df_slice["split"] == "test"]
    X_val = val_df[feature_cols].to_numpy(dtype=np.float64)
    y_val = val_df[target_col].to_numpy(dtype=np.float64)
    X_test = test_df[feature_cols].to_numpy(dtype=np.float64)
    y_test = test_df[target_col].to_numpy(dtype=np.float64)
    a_val = val_df[anchor_col].to_numpy(dtype=np.float64) if anchor_col else None
    a_test = test_df[anchor_col].to_numpy(dtype=np.float64) if anchor_col else None
    val_preds = _predict_original_units(
        global_model, X_val, global_scaler, anchor=a_val, use_log_ratio=use_log_ratio
    )
    test_preds = _predict_original_units(
        global_model, X_test, global_scaler, anchor=a_test, use_log_ratio=use_log_ratio
    )
    return (
        compute_regression_metrics(y_val, val_preds, task=task),
        compute_regression_metrics(y_test, test_preds, task=task),
    )


def load_optimized_config(task: str, study_name: str, output_dir: Path = OPTIMIZER_OUTPUT_DIR) -> dict:
    """Load a saved JSON hyperparameter configuration for downstream Predictor use."""
    cfg_path = output_dir / task / f"{study_name}_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Optimized config not found: {cfg_path}")
    with open(cfg_path, encoding="utf-8") as fh:
        return json.load(fh)


def run_all_studies(
    tasks: list[str] | None = None,
    n_trials: int = DEFAULT_N_TRIALS,
    seed: int = DEFAULT_SEED,
    n_cv_folds: int = DEFAULT_CV_FOLDS,
    use_soft_weights: bool = True,
    weight_floor: float = DEFAULT_WEIGHT_FLOOR,
    use_log_vol_ratio: bool = True,
    save_datasets: bool = True,
    output_dir: Path = OPTIMIZER_OUTPUT_DIR,
) -> pd.DataFrame:
    """
    Execute first-level Optuna TPE studies for selected tasks (default: both):
      - volatility: global, low_volatility, high_volatility, trending
      - stock_returns: global, low_volatility, high_volatility, trending

    Uses purged date-grouped walk-forward CV inside train, optional soft GMM posterior
    sample weighting (so small regimes retain full market dynamics), scale-invariant
    log-ratio volatility targeting, and train-only winsorization + pseudo-Huber loss
    for excess stock returns.
    """
    run_timestamp = datetime.now(timezone.utc).isoformat()
    datasets = build_forecasting_datasets(save_csv=save_datasets)
    selected_tasks = set(tasks or list(TASK_CONFIG.keys()))
    summary_rows = []
    existing_summary_path = output_dir / "optimization_summary.csv"
    existing_df = (
        pd.read_csv(existing_summary_path) if existing_summary_path.exists() else pd.DataFrame()
    )

    for task, task_cfg in TASK_CONFIG.items():
        if task not in selected_tasks:
            if not existing_df.empty and (existing_df["task"] == task).any():
                summary_rows.extend(existing_df.loc[existing_df["task"] == task].to_dict("records"))
            continue
        task_df = datasets[task]
        feature_cols = list(task_cfg["features"])
        target_col = task_cfg["target_col"]
        use_log_ratio = bool(task == "volatility" and use_log_vol_ratio)
        model_target_col = task_cfg["model_target_col"] if use_log_ratio else target_col
        anchor_col = task_cfg["anchor_col"] if use_log_ratio else None
        objective_name = str(task_cfg.get("objective", "reg:squarederror"))
        huber_slope = task_cfg.get("huber_slope")
        wq_cfg = task_cfg.get("winsorize_quantiles")
        winsorize_quantiles = tuple(wq_cfg) if wq_cfg else None
        detector_version = str(task_df["model_version"].iloc[0])

        task_dir = output_dir / task
        task_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'=' * 78}", flush=True)
        print(
            f"TASK: {task.upper()} ({len(feature_cols)} features, {n_trials} TPE trials, "
            f"{n_cv_folds}-fold walk-forward CV, objective={objective_name}, "
            f"winsor={winsorize_quantiles}, soft_weights={use_soft_weights} "
            f"[floor={weight_floor}], log_ratio={use_log_ratio})",
            flush=True,
        )
        print(f"Model target: {model_target_col} | Eval target: {target_col}", flush=True)
        print("=" * 78, flush=True)

        global_model = None
        global_scaler = None
        task_history = []

        for study_name in STUDY_ORDER:
            eval_slice_df = _slice_by_study(task_df, study_name)
            regime_label = "ALL" if study_name == "global" else REGIME_STUDY_MAP[study_name]

            res = _run_single_study(
                task=task,
                study_name=study_name,
                full_df=task_df,
                feature_cols=feature_cols,
                target_col=target_col,
                model_target_col=model_target_col,
                anchor_col=anchor_col,
                use_log_ratio=use_log_ratio,
                objective_name=objective_name,
                huber_slope=huber_slope,
                winsorize_quantiles=winsorize_quantiles,
                use_soft_weights=use_soft_weights,
                weight_floor=weight_floor,
                n_cv_folds=n_cv_folds,
                n_trials=n_trials,
                seed=seed,
            )

            if study_name == "global":
                global_model = res["best_model"]
                global_scaler = res["target_scaler"]
                base_val = res["val_metrics"]
                base_test = res["test_metrics"]
            else:
                base_val, base_test = _evaluate_global_on_slice(
                    global_model,
                    global_scaler,
                    eval_slice_df,
                    feature_cols,
                    target_col,
                    anchor_col,
                    use_log_ratio,
                    task=task,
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
                "training_strategy": {
                    "use_soft_weights": bool(use_soft_weights),
                    "weight_floor": float(weight_floor),
                    "n_cv_folds": int(n_cv_folds),
                    "cv_method": "purged_expanding_date_walk_forward",
                    "use_log_vol_ratio": bool(use_log_ratio),
                    "objective": objective_name,
                    "huber_slope": huber_slope,
                    "winsorize_quantiles": list(winsorize_quantiles) if winsorize_quantiles else None,
                    "winsor_bounds_full_train": res["winsor_info"],
                },
                "n_trials": int(n_trials),
                "random_seed": int(seed),
                "created_at_utc": run_timestamp,
                "detector_model_version": detector_version,
                "target_column": target_col,
                "model_target_column": model_target_col,
                "anchor_column": anchor_col,
                "target_description": task_cfg["target_description"],
                "target_scaler": res["target_scaler"],
                "feature_columns": feature_cols,
                "train_fit_rows": res["train_fit_rows"],
                "train_fit_dates": res["train_fit_dates"],
                "split_bounds": res["split_bounds"],
                "best_trial_number": res["best_trial_number"],
                "best_cv_rmse": res["best_cv_rmse"],
                "best_params": res["best_params"],
                "train_metrics": res["train_metrics"],
                "val_metrics": res["val_metrics"],
                "test_metrics": res["test_metrics"],
                "val_diagnostics": res["val_diagnostics"],
                "test_diagnostics": res["test_diagnostics"],
                "n_collapsed_trials": res["n_collapsed_trials"],
                "constant_train_mean_baseline": res["const_baseline"],
                "persistence_baseline": res["persistence_baseline"],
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
            row = {
                "task": task,
                "study_name": study_name,
                "regime_label": regime_label,
                "model_family": MODEL_FAMILY,
                "soft_weights": bool(use_soft_weights),
                "weight_floor": float(weight_floor),
                "use_log_vol_ratio": bool(use_log_ratio),
                "n_cv_folds": int(n_cv_folds),
                "n_trials": int(n_trials),
                "n_collapsed_trials": res["n_collapsed_trials"],
                "train_fit_rows": res["train_fit_rows"],
                "train_rows": res["split_bounds"]["train"]["n_rows"],
                "val_rows": res["split_bounds"]["val"]["n_rows"],
                "test_rows": res["split_bounds"]["test"]["n_rows"],
                "best_trial_number": res["best_trial_number"],
                "best_cv_rmse": res["best_cv_rmse"],
                "train_r2": res["train_metrics"]["r2"],
                "best_val_rmse": res["val_metrics"]["rmse"],
                "best_val_mae": res["val_metrics"]["mae"],
                "best_val_r2": res["val_metrics"]["r2"],
                "best_test_rmse": res["test_metrics"]["rmse"],
                "best_test_mae": res["test_metrics"]["mae"],
                "best_test_r2": res["test_metrics"]["r2"],
                "val_pred_std_ratio": res["val_diagnostics"]["pred_std_ratio"],
                "test_pred_std_ratio": res["test_diagnostics"]["pred_std_ratio"],
                "val_is_collapsed": res["val_diagnostics"]["is_collapsed"],
                "const_val_rmse": res["const_baseline"]["val_metrics"]["rmse"],
                "const_test_rmse": res["const_baseline"]["test_metrics"]["rmse"],
                "pers_val_rmse": (
                    res["persistence_baseline"]["val_metrics"]["rmse"]
                    if res["persistence_baseline"]
                    else np.nan
                ),
                "pers_test_rmse": (
                    res["persistence_baseline"]["test_metrics"]["rmse"]
                    if res["persistence_baseline"]
                    else np.nan
                ),
                "global_val_rmse_on_slice": base_val["rmse"],
                "global_test_rmse_on_slice": base_test["rmse"],
                "val_rmse_improvement_pct": val_imp_pct,
                "test_rmse_improvement_pct": test_imp_pct,
                f"val_{extra_key}": res["val_metrics"][extra_key],
                f"test_{extra_key}": res["test_metrics"][extra_key],
                "study_duration_sec": res["duration_sec"],
                "best_params_json": json.dumps(res["best_params"]),
            }
            summary_rows.append(row)

            print(
                f"  [{study_name:15s}] fit={res['train_fit_rows']:5d} | "
                f"tr_r2={res['train_metrics']['r2']:+.3f} | "
                f"va_r2={res['val_metrics']['r2']:+.3f} ({val_imp_pct:+.2f}% vs gl) | "
                f"te_r2={res['test_metrics']['r2']:+.3f} ({test_imp_pct:+.2f}% vs gl) | "
                f"te_rmse={res['test_metrics']['rmse']:.6f} | "
                f"{extra_key}_te={res['test_metrics'][extra_key]:.4f} | "
                f"std_r={res['test_diagnostics']['pred_std_ratio']:.2f} | "
                f"coll={res['n_collapsed_trials']}/{n_trials} | {res['duration_sec']:.1f}s",
                flush=True,
            )

        history_path = task_dir / "optimization_history.csv"
        pd.concat(task_history, ignore_index=True).to_csv(history_path, index=False)
        print(f"Saved optimization history: {history_path}", flush=True)

    summary_df = pd.DataFrame(summary_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "optimization_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSaved optimization summary: {summary_path}", flush=True)
    return summary_df


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run first-level Optuna TPE studies with purged date-grouped walk-forward CV, "
            "soft GMM posterior sample weighting, and scale-invariant log-ratio volatility targeting."
        )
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
        "--cv-folds",
        type=int,
        default=DEFAULT_CV_FOLDS,
        help=f"Expanding date-grouped walk-forward CV folds inside train (default: {DEFAULT_CV_FOLDS})",
    )
    parser.add_argument(
        "--weight-floor",
        type=float,
        default=DEFAULT_WEIGHT_FLOOR,
        help=f"Minimum sample weight floor for soft GMM posterior weighting (default: {DEFAULT_WEIGHT_FLOOR})",
    )
    parser.add_argument(
        "--hard-slice",
        action="store_true",
        help="Disable soft posterior weighting and train each regime model on its hard slice only.",
    )
    parser.add_argument(
        "--raw-vol-target",
        action="store_true",
        help="Train volatility models on raw next-day Parkinson vol instead of log-ratio residual.",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=list(TASK_CONFIG.keys()),
        default=list(TASK_CONFIG.keys()),
        help="Tasks to optimize (default: volatility stock_returns)",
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
        tasks=args.tasks,
        n_trials=args.n_trials,
        seed=args.seed,
        n_cv_folds=args.cv_folds,
        use_soft_weights=not args.hard_slice,
        weight_floor=args.weight_floor,
        use_log_vol_ratio=not args.raw_vol_target,
        save_datasets=not args.no_save_datasets,
    )
