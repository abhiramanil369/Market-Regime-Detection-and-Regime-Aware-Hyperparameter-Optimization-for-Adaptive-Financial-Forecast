import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from src.detector.feature_engineering import DATE_FORMAT
from src.optimizer import (
    OPTIMIZER_OUTPUT_DIR,
    REGIME_PROB_COL_MAP,
    REGIME_STUDY_MAP,
    TASK_CONFIG,
    VOL_EPS,
    build_forecasting_datasets,
    build_xgb_model,
    compute_regression_metrics,
    fit_target_scaler,
    inverse_transform_target,
    load_optimized_config,
    transform_target,
    winsorize_train_targets,
)
from src.predictor.baselines import (
    HARRVBaseline,
    RidgeReturnBaseline,
    compute_daily_spearman_ic,
)

PREDICTOR_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
REGIME_ORDER = ["low_volatility", "high_volatility", "trending"]
POSTERIOR_COLS = [REGIME_PROB_COL_MAP[name] for name in REGIME_ORDER]
ADAPTIVE_STRATEGIES = (
    "xgb_global",
    "xgb_global_with_posteriors",
    "xgb_regime_hard_switched",
    "xgb_regime_posterior_blend",
)


def compute_soft_regime_weights(
    df: pd.DataFrame,
    study_name: str,
    weight_floor: float,
) -> np.ndarray | None:
    """Compute normalized soft GMM posterior sample weights (mean = 1.0)."""
    if study_name == "global":
        return None
    probs = np.clip(df[REGIME_PROB_COL_MAP[study_name]].to_numpy(dtype=np.float64), 0.0, 1.0)
    raw_w = weight_floor + (1.0 - weight_floor) * probs
    mean_w = float(np.mean(raw_w))
    if mean_w <= 0.0:
        raise ValueError(f"Invalid mean sample weight for {study_name}: {mean_w}")
    return raw_w / mean_w


def fit_xgb_from_config(
    train_df: pd.DataFrame,
    cfg: dict,
    feature_cols: list[str],
    model_target_col: str,
    weight_floor: float,
    seed: int,
):
    """Fit an XGBRegressor strictly using Module 2 TPE-optimized hyperparameters."""
    w_tr = compute_soft_regime_weights(train_df, cfg["study_name"], weight_floor=weight_floor)
    strat = cfg.get("training_strategy", {})
    objective_name = str(strat.get("objective", "reg:squarederror"))
    huber_slope = strat.get("huber_slope")
    wq = strat.get("winsorize_quantiles")

    y_raw = train_df[model_target_col].to_numpy(dtype=np.float64)
    if wq is not None:
        y_raw, _ = winsorize_train_targets(y_raw, tuple(wq))
    scaler = fit_target_scaler(y_raw, sample_weight=w_tr)
    y_scaled = transform_target(y_raw, scaler)
    X_tr = train_df[feature_cols].to_numpy(dtype=np.float64)
    model = build_xgb_model(
        cfg["best_params"],
        random_state=seed,
        objective=objective_name,
        huber_slope=huber_slope,
    )
    model.fit(X_tr, y_scaled, sample_weight=w_tr)
    return model, scaler


def predict_xgb_original_units(
    model,
    scaler: dict,
    df: pd.DataFrame,
    feature_cols: list[str],
    anchor_col: str | None,
    use_log_ratio: bool,
) -> np.ndarray:
    """Predict with a fitted XGBoost model and map back to original target units."""
    X = df[feature_cols].to_numpy(dtype=np.float64)
    pred = inverse_transform_target(model.predict(X), scaler)
    if use_log_ratio:
        if anchor_col is None:
            raise ValueError("anchor_col is required when use_log_ratio=True")
        anchor = df[anchor_col].to_numpy(dtype=np.float64)
        pred_vol = np.exp(np.clip(pred, -10.0, 10.0)) * (anchor + VOL_EPS) - VOL_EPS
        return np.maximum(pred_vol, VOL_EPS)
    return pred


class AdaptiveRegimePredictor:
    """
    Module 3 XGBoost Predictor consuming finalized Module 2 Optuna TPE JSON configs.

    Supports four XGBoost inference strategies:
      - xgb_global: pooled global model
      - xgb_global_with_posteriors: global model augmented with GMM posteriors as features
      - xgb_regime_hard_switched: routes each day to its active regime specialist
      - xgb_regime_posterior_blend: smooth posterior-weighted ensemble across the 3 specialists
    """

    def __init__(
        self,
        task: str,
        optimizer_output_dir: Path = OPTIMIZER_OUTPUT_DIR,
        seed: int = 42,
    ):
        if task not in TASK_CONFIG:
            raise ValueError(f"Unknown task: {task}. Choose from {list(TASK_CONFIG)}")
        self.task = task
        self.task_cfg = TASK_CONFIG[task]
        self.optimizer_output_dir = Path(optimizer_output_dir)
        self.seed = seed

        self.configs = {
            name: load_optimized_config(task, name, output_dir=self.optimizer_output_dir)
            for name in ["global", *REGIME_ORDER]
        }
        strat = self.configs["global"].get("training_strategy", {})
        self.use_log_ratio = bool(strat.get("use_log_vol_ratio", task == "volatility"))
        self.weight_floor = float(strat.get("weight_floor", 0.15))
        self.feature_cols = list(self.task_cfg["features"])
        self.target_col = self.task_cfg["target_col"]
        self.model_target_col = (
            self.task_cfg["model_target_col"] if self.use_log_ratio else self.target_col
        )
        self.anchor_col = self.task_cfg["anchor_col"] if self.use_log_ratio else None

        self.models: dict = {}
        self.scalers: dict = {}
        self.fit_times_sec: dict[str, float] = {}
        self.train_mean: float = 0.0
        self.baseline_model = None
        self.fitted_at_utc: str | None = None
        self.train_bounds: dict = {}

    def fit(self, train_df: pd.DataFrame):
        self.train_mean = float(train_df[self.target_col].mean())
        self.fitted_at_utc = datetime.now(timezone.utc).isoformat()
        self.train_bounds = {
            "n_rows": int(len(train_df)),
            "n_dates": int(train_df["Date"].nunique()),
            "start_date": train_df["Date"].min().strftime(DATE_FORMAT),
            "end_date": train_df["Date"].max().strftime(DATE_FORMAT),
        }

        if self.task == "volatility":
            self.baseline_model = HARRVBaseline(alpha=10.0).fit(
                train_df, model_target_col="target_next_day_log_vol_ratio"
            )
        else:
            self.baseline_model = RidgeReturnBaseline(
                alpha=1000.0, features=self.feature_cols
            ).fit(train_df, target_col=self.target_col)

        # Global & 3 soft-weighted regime specialists (XGBoost)
        for name in ["global", *REGIME_ORDER]:
            t0 = time.perf_counter()
            m, s = fit_xgb_from_config(
                train_df=train_df,
                cfg=self.configs[name],
                feature_cols=self.feature_cols,
                model_target_col=self.model_target_col,
                weight_floor=self.weight_floor,
                seed=self.seed,
            )
            self.models[name] = m
            self.scalers[name] = s
            self.fit_times_sec[name] = round(time.perf_counter() - t0, 3)

        # Global XGBoost augmented with GMM posterior probabilities as input features
        t0 = time.perf_counter()
        aug_features = [*self.feature_cols, *POSTERIOR_COLS]
        m_aug, s_aug = fit_xgb_from_config(
            train_df=train_df,
            cfg=self.configs["global"],
            feature_cols=aug_features,
            model_target_col=self.model_target_col,
            weight_floor=self.weight_floor,
            seed=self.seed,
        )
        self.models["global_with_posteriors"] = m_aug
        self.scalers["global_with_posteriors"] = s_aug
        self.fit_times_sec["global_with_posteriors"] = round(time.perf_counter() - t0, 3)
        return self

    def predict_strategy(
        self,
        df: pd.DataFrame,
        strategy: str = "xgb_regime_posterior_blend",
    ) -> np.ndarray:
        """Run inference for a single named XGBoost forecasting strategy."""
        if strategy not in ADAPTIVE_STRATEGIES:
            raise ValueError(f"Unknown strategy '{strategy}'. Choose from {ADAPTIVE_STRATEGIES}")
        if strategy == "xgb_global":
            return predict_xgb_original_units(
                self.models["global"],
                self.scalers["global"],
                df,
                self.feature_cols,
                self.anchor_col,
                self.use_log_ratio,
            )
        if strategy == "xgb_global_with_posteriors":
            return predict_xgb_original_units(
                self.models["global_with_posteriors"],
                self.scalers["global_with_posteriors"],
                df,
                [*self.feature_cols, *POSTERIOR_COLS],
                self.anchor_col,
                self.use_log_ratio,
            )

        spec_preds = np.column_stack(
            [
                predict_xgb_original_units(
                    self.models[name],
                    self.scalers[name],
                    df,
                    self.feature_cols,
                    self.anchor_col,
                    self.use_log_ratio,
                )
                for name in REGIME_ORDER
            ]
        )
        if strategy == "xgb_regime_hard_switched":
            out = np.empty(len(df), dtype=np.float64)
            labels = df["regime_label"].to_numpy()
            for idx, name in enumerate(REGIME_ORDER):
                mask = labels == REGIME_STUDY_MAP[name]
                out[mask] = spec_preds[mask, idx]
            return out

        probs = np.clip(df[POSTERIOR_COLS].to_numpy(dtype=np.float64), 0.0, 1.0)
        row_sums = probs.sum(axis=1, keepdims=True)
        probs = np.where(row_sums > 1e-12, probs / row_sums, 1.0 / len(REGIME_ORDER))
        return np.sum(probs * spec_preds, axis=1)

    def predict_all(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        preds: dict[str, np.ndarray] = {}
        preds["const_train_mean"] = np.full(len(df), self.train_mean, dtype=np.float64)

        if self.task == "volatility":
            preds["persistence_20d"] = np.maximum(
                df["stock_volatility_20d"].to_numpy(dtype=np.float64), VOL_EPS
            )
            preds["har_rv_linear"] = self.baseline_model.predict(df)
        else:
            preds["zero_return"] = np.zeros(len(df), dtype=np.float64)
            preds["ridge_linear"] = self.baseline_model.predict(df)

        for strat in ADAPTIVE_STRATEGIES:
            preds[strat] = self.predict_strategy(df, strategy=strat)
        return preds

    def save(self, output_dir: Path = PREDICTOR_OUTPUT_DIR) -> tuple[Path, Path]:
        """Persist trained XGBoost predictor bundle and JSON metadata."""
        task_dir = Path(output_dir) / self.task
        task_dir.mkdir(parents=True, exist_ok=True)
        bundle_path = task_dir / "predictor_bundle.joblib"
        meta_path = task_dir / "predictor_bundle.metadata.json"

        joblib.dump(self, bundle_path)
        meta = {
            "task": self.task,
            "model_family": "xgboost",
            "fitted_at_utc": self.fitted_at_utc,
            "seed": self.seed,
            "detector_model_version": self.configs["global"].get("detector_model_version"),
            "use_log_ratio": self.use_log_ratio,
            "weight_floor": self.weight_floor,
            "target_column": self.target_col,
            "model_target_column": self.model_target_col,
            "anchor_column": self.anchor_col,
            "feature_columns": self.feature_cols,
            "posterior_columns": POSTERIOR_COLS,
            "train_bounds": self.train_bounds,
            "fit_times_sec": self.fit_times_sec,
            "config_best_params": {k: v["best_params"] for k, v in self.configs.items()},
        }
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
        return bundle_path, meta_path

    @classmethod
    def load(cls, task: str, output_dir: Path = PREDICTOR_OUTPUT_DIR) -> "AdaptiveRegimePredictor":
        """Load a persisted trained XGBoost predictor bundle for inference."""
        bundle_path = Path(output_dir) / task / "predictor_bundle.joblib"
        if not bundle_path.exists():
            raise FileNotFoundError(f"Predictor bundle not found: {bundle_path}")
        return joblib.load(bundle_path)


def _flag_transition_dates(df: pd.DataFrame, window: int = 2) -> np.ndarray:
    """Return boolean mask identifying rows within +/- `window` trading days of a regime switch."""
    day_regimes = (
        df[["Date", "regime_label"]].drop_duplicates().sort_values("Date").reset_index(drop=True)
    )
    switches = day_regimes["regime_label"] != day_regimes["regime_label"].shift(1)
    switches.iloc[0] = False
    switch_idx = np.flatnonzero(switches.to_numpy())
    trans_mask = np.zeros(len(day_regimes), dtype=bool)
    for idx in switch_idx:
        lo = max(0, idx - window)
        hi = min(len(day_regimes), idx + window + 1)
        trans_mask[lo:hi] = True
    trans_dates = set(day_regimes.loc[trans_mask, "Date"])
    return df["Date"].isin(trans_dates).to_numpy()


def _model_fit_time(predictor: AdaptiveRegimePredictor, model_name: str) -> float:
    if model_name == "xgb_global":
        return predictor.fit_times_sec["global"]
    if model_name == "xgb_global_with_posteriors":
        return predictor.fit_times_sec["global_with_posteriors"]
    if model_name in ("xgb_regime_hard_switched", "xgb_regime_posterior_blend"):
        return round(sum(predictor.fit_times_sec[n] for n in REGIME_ORDER), 3)
    return np.nan


def run_benchmark(
    tasks: list[str] | None = None,
    output_dir: Path = PREDICTOR_OUTPUT_DIR,
    seed: int = 42,
    save_artifacts: bool = True,
    transition_window: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Train Module 3 XGBoost predictors, persist model bundles and test predictions, and
    evaluate accuracy, rank IC (with active date coverage), regime stability, transition
    robustness, and fit time across both tasks.
    """
    tasks = tasks or ["volatility", "stock_returns"]
    datasets = build_forecasting_datasets(save_csv=False)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    overall_rows = []
    regime_rows = []
    transition_rows = []

    for task in tasks:
        df = datasets[task]
        train_df = df.loc[df["split"] == "train"].reset_index(drop=True)
        val_df = df.loc[df["split"] == "val"].reset_index(drop=True)
        test_df = df.loc[df["split"] == "test"].reset_index(drop=True)
        target_col = TASK_CONFIG[task]["target_col"]

        predictor = AdaptiveRegimePredictor(task=task, seed=seed).fit(train_df)
        if save_artifacts:
            bundle_path, _ = predictor.save(output_dir=output_dir)
            print(f"\nSaved Module 3 bundle: {bundle_path}", flush=True)

        print(f"\n{'=' * 80}", flush=True)
        print(f"MODULE 3 XGBOOST BENCHMARK: {task.upper()}", flush=True)
        print("=" * 80, flush=True)

        for split_name, split_df in [("val", val_df), ("test", test_df)]:
            y_true = split_df[target_col].to_numpy(dtype=np.float64)
            dates = split_df["Date"]
            preds_map = predictor.predict_all(split_df)
            global_rmse = compute_regression_metrics(
                y_true, preds_map["xgb_global"], task=task
            )["rmse"]
            trans_mask = _flag_transition_dates(split_df, window=transition_window)

            if split_name == "test" and save_artifacts:
                pred_export = split_df[
                    [
                        "Date",
                        "Symbol",
                        "target_date",
                        "regime_id",
                        "regime_label",
                        "regime_confidence",
                        *POSTERIOR_COLS,
                        target_col,
                    ]
                ].copy()
                pred_export["Date"] = pred_export["Date"].dt.strftime(DATE_FORMAT)
                pred_export["target_date"] = pred_export["target_date"].dt.strftime(DATE_FORMAT)
                pred_export["is_transition_window"] = trans_mask
                for mname, y_pred in preds_map.items():
                    pred_export[f"pred_{mname}"] = y_pred
                pred_path = output_dir / task / "test_predictions.csv"
                pred_path.parent.mkdir(parents=True, exist_ok=True)
                pred_export.to_csv(pred_path, index=False)

            for model_name, y_pred in preds_map.items():
                m = compute_regression_metrics(y_true, y_pred, task=task)
                ic = compute_daily_spearman_ic(dates, y_true, y_pred)
                imp_vs_global = (global_rmse - m["rmse"]) / global_rmse * 100.0
                overall_rows.append(
                    {
                        "task": task,
                        "split": split_name,
                        "model": model_name,
                        "n_rows": int(len(split_df)),
                        "rmse": m["rmse"],
                        "mae": m["mae"],
                        "r2": m["r2"],
                        "rmse_vs_xgb_global_pct": imp_vs_global,
                        "mean_daily_ic": ic["mean_ic"],
                        "icir": ic["icir"],
                        "n_ic_dates": ic["n_ic_dates"],
                        "qlike": m.get("qlike", np.nan),
                        "directional_accuracy": m.get("directional_accuracy", np.nan),
                        "fit_time_sec": _model_fit_time(predictor, model_name),
                    }
                )

                if split_name == "test":
                    extra = (
                        f"qlike={m['qlike']:.4f}"
                        if task == "volatility"
                        else f"DA={m['directional_accuracy']:.4f}"
                    )
                    print(
                        f"  [test | {model_name:26s}] rmse={m['rmse']:.6f} "
                        f"({imp_vs_global:+6.2f}% vs gl) | r2={m['r2']:+.4f} | "
                        f"IC={ic['mean_ic']:+.4f} (n={ic['n_ic_dates']:3d}) | {extra}",
                        flush=True,
                    )

                # Per-regime slice breakdown
                for reg_name in REGIME_ORDER:
                    reg_label = REGIME_STUDY_MAP[reg_name]
                    mask = (split_df["regime_label"] == reg_label).to_numpy()
                    if not mask.any():
                        continue
                    mr = compute_regression_metrics(y_true[mask], y_pred[mask], task=task)
                    icr = compute_daily_spearman_ic(dates.iloc[mask], y_true[mask], y_pred[mask])
                    gl_r = compute_regression_metrics(
                        y_true[mask], preds_map["xgb_global"][mask], task=task
                    )["rmse"]
                    regime_rows.append(
                        {
                            "task": task,
                            "split": split_name,
                            "regime_label": reg_label,
                            "model": model_name,
                            "n_rows": int(mask.sum()),
                            "rmse": mr["rmse"],
                            "mae": mr["mae"],
                            "r2": mr["r2"],
                            "rmse_vs_xgb_global_pct": (gl_r - mr["rmse"]) / gl_r * 100.0,
                            "mean_daily_ic": icr["mean_ic"],
                            "n_ic_dates": icr["n_ic_dates"],
                            "qlike": mr.get("qlike", np.nan),
                            "directional_accuracy": mr.get("directional_accuracy", np.nan),
                        }
                    )

                # Regime transition vs stable evaluation
                for period_name, pmask in [("transition", trans_mask), ("stable", ~trans_mask)]:
                    if not pmask.any():
                        continue
                    mt = compute_regression_metrics(y_true[pmask], y_pred[pmask], task=task)
                    ict = compute_daily_spearman_ic(dates.iloc[pmask], y_true[pmask], y_pred[pmask])
                    gl_t = compute_regression_metrics(
                        y_true[pmask], preds_map["xgb_global"][pmask], task=task
                    )["rmse"]
                    transition_rows.append(
                        {
                            "task": task,
                            "split": split_name,
                            "period": period_name,
                            "window_days": int(transition_window),
                            "model": model_name,
                            "n_rows": int(pmask.sum()),
                            "n_dates": int(dates.iloc[pmask].nunique()),
                            "rmse": mt["rmse"],
                            "mae": mt["mae"],
                            "r2": mt["r2"],
                            "rmse_vs_xgb_global_pct": (gl_t - mt["rmse"]) / gl_t * 100.0,
                            "mean_daily_ic": ict["mean_ic"],
                            "n_ic_dates": ict["n_ic_dates"],
                            "qlike": mt.get("qlike", np.nan),
                            "directional_accuracy": mt.get("directional_accuracy", np.nan),
                        }
                    )

    overall_df = pd.DataFrame(overall_rows)
    regime_df = pd.DataFrame(regime_rows)
    transition_df = pd.DataFrame(transition_rows)
    overall_df.to_csv(output_dir / "benchmark_summary.csv", index=False)
    regime_df.to_csv(output_dir / "benchmark_by_regime.csv", index=False)
    transition_df.to_csv(output_dir / "transition_evaluation.csv", index=False)
    print(f"\nSaved benchmark summary:     {output_dir / 'benchmark_summary.csv'}", flush=True)
    print(f"Saved regime breakdown:      {output_dir / 'benchmark_by_regime.csv'}", flush=True)
    print(f"Saved transition evaluation: {output_dir / 'transition_evaluation.csv'}", flush=True)
    return overall_df, regime_df, transition_df


def _parse_args():
    parser = argparse.ArgumentParser(description="Run Module 3 Adaptive XGBoost Predictor suite.")
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=["volatility", "stock_returns"],
        default=["volatility", "stock_returns"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--transition-window", type=int, default=2)
    parser.add_argument("--no-save-artifacts", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_benchmark(
        tasks=args.tasks,
        seed=args.seed,
        save_artifacts=not args.no_save_artifacts,
        transition_window=args.transition_window,
    )
