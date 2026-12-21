"""Regime-aware hyperparameter optimization and model selection modules."""

from src.optimizer.forecasting_datasets import (
    FORECAST_DATA_DIR,
    REGIME_STUDY_MAP,
    RETURN_FEATURES,
    TASK_CONFIG,
    VOLATILITY_FEATURES,
    build_forecasting_datasets,
)
from src.optimizer.search_spaces import (
    MODEL_FAMILY,
    build_xgb_model,
    compute_regression_metrics,
    suggest_xgb_params,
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
    "REGIME_STUDY_MAP",
    "RETURN_FEATURES",
    "STUDY_ORDER",
    "SUMMARY_CSV_PATH",
    "TASK_CONFIG",
    "VOLATILITY_FEATURES",
    "build_forecasting_datasets",
    "build_xgb_model",
    "compute_regression_metrics",
    "load_optimized_config",
    "run_all_studies",
    "suggest_xgb_params",
]
