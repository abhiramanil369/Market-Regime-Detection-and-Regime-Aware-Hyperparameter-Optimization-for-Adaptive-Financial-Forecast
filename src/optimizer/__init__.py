"""Regime-aware hyperparameter optimization and model selection modules."""

from src.optimizer.forecasting_datasets import (
    FORECAST_DATA_DIR,
    REGIME_PROB_COL_MAP,
    REGIME_STUDY_MAP,
    RETURN_FEATURES,
    TASK_CONFIG,
    VOL_EPS,
    VOLATILITY_FEATURES,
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
from src.optimizer.tpe_optimizer import (
    OPTIMIZER_OUTPUT_DIR,
    STUDY_ORDER,
    SUMMARY_CSV_PATH,
    load_optimized_config,
    run_all_studies,
)

__all__ = [
    "FORECAST_DATA_DIR",
    "MODEL_FAMILY",
    "OPTIMIZER_OUTPUT_DIR",
    "REGIME_PROB_COL_MAP",
    "REGIME_STUDY_MAP",
    "RETURN_FEATURES",
    "STUDY_ORDER",
    "SUMMARY_CSV_PATH",
    "TASK_CONFIG",
    "VOL_EPS",
    "VOLATILITY_FEATURES",
    "build_forecasting_datasets",
    "build_xgb_model",
    "compute_prediction_diagnostics",
    "compute_regression_metrics",
    "fit_target_scaler",
    "inverse_transform_target",
    "load_optimized_config",
    "run_all_studies",
    "suggest_xgb_params",
    "transform_target",
    "winsorize_train_targets",
]
