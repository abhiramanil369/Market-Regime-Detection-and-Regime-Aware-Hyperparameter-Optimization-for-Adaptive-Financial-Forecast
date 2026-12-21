import numpy as np
import optuna
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from xgboost import XGBRegressor

MODEL_FAMILY = "xgboost"


def suggest_xgb_params(trial: optuna.Trial) -> dict:
    """First-level TPE search space for XGBRegressor on noisy financial panels."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 500, step=25),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 30),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-5, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 20.0, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 2.0),
    }


def build_xgb_model(
    params: dict,
    random_state: int = 42,
    n_jobs: int = -1,
) -> XGBRegressor:
    """Instantiate a reproducible histogram-based XGBRegressor."""
    return XGBRegressor(
        **params,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=random_state,
        n_jobs=n_jobs,
    )


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task: str,
) -> dict:
    """
    Compute RMSE, MAE, R2, plus a task-specific metric:
      - volatility: QLIKE proxy loss (on variance scale, lower is better)
      - stock_returns: directional accuracy (sign agreement, higher is better)
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    metrics = {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }

    if task == "volatility":
        eps = 1e-8
        var_true = np.maximum(y_true, eps) ** 2
        var_pred = np.maximum(y_pred, eps) ** 2
        ratio = var_true / var_pred
        metrics["qlike"] = float(np.mean(ratio - np.log(ratio) - 1.0))
    elif task == "stock_returns":
        metrics["directional_accuracy"] = float(np.mean(np.sign(y_true) == np.sign(y_pred)))

    return metrics
