"""Module 3: XGBoost Predictor consuming Module 2 Optuna TPE regime-aware configs."""

from src.predictor.adaptive_predictor import (
    ADAPTIVE_STRATEGIES,
    POSTERIOR_COLS,
    PREDICTOR_OUTPUT_DIR,
    REGIME_ORDER,
    AdaptiveRegimePredictor,
    compute_soft_regime_weights,
    fit_xgb_from_config,
    predict_xgb_original_units,
    run_benchmark,
)
from src.predictor.baselines import (
    HAR_RV_FEATURES,
    HARRVBaseline,
    RidgeReturnBaseline,
    compute_daily_spearman_ic,
)
from src.predictor.periodic_retraining import run_periodic_retraining

__all__ = [
    "ADAPTIVE_STRATEGIES",
    "HAR_RV_FEATURES",
    "POSTERIOR_COLS",
    "PREDICTOR_OUTPUT_DIR",
    "REGIME_ORDER",
    "AdaptiveRegimePredictor",
    "HARRVBaseline",
    "RidgeReturnBaseline",
    "compute_daily_spearman_ic",
    "compute_soft_regime_weights",
    "fit_xgb_from_config",
    "predict_xgb_original_units",
    "run_benchmark",
    "run_periodic_retraining",
]
