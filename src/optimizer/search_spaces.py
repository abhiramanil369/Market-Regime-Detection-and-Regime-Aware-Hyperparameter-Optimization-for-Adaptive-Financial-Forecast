import numpy as np
import optuna
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from xgboost import XGBRegressor

MODEL_FAMILY = "xgboost"


def suggest_xgb_params(trial: optuna.Trial) -> dict:
    """
    First-level TPE search space for XGBRegressor on z-score standardized targets.

    Standardizing y on the training fold puts total SSE on O(n_train) regardless of
    task scale (volatility ~1e-2, returns ~1e-2), keeping gamma / reg_alpha / reg_lambda
    properly scaled so trees do not collapse to a constant mean predictor.
    max_depth is capped at 6 to curb variance on noisy financial panels.
    """
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=25),
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 5, 50),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-5, 5.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 100.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-6, 5.0, log=True),
    }


def fit_target_scaler(y_train: np.ndarray, sample_weight: np.ndarray | None = None) -> dict:
    """Fit a (possibly weighted) z-score target scaler strictly on training targets."""
    y_train = np.asarray(y_train, dtype=np.float64)
    if sample_weight is None:
        mean = float(np.mean(y_train))
        std = float(np.std(y_train))
    else:
        w = np.asarray(sample_weight, dtype=np.float64)
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            raise ValueError("sample_weight sum must be positive")
        mean = float(np.sum(w * y_train) / w_sum)
        var = float(np.sum(w * (y_train - mean) ** 2) / w_sum)
        std = float(np.sqrt(var))
    if std <= 0.0 or not np.isfinite(std):
        raise ValueError(f"Invalid training target std for scaling: {std}")
    return {"method": "zscore", "mean": mean, "std": std}


def transform_target(y: np.ndarray, scaler: dict) -> np.ndarray:
    """Standardize target values using a fitted train-only z-score scaler."""
    y = np.asarray(y, dtype=np.float64)
    return (y - scaler["mean"]) / scaler["std"]


def inverse_transform_target(y_scaled: np.ndarray, scaler: dict) -> np.ndarray:
    """Map standardized predictions back to original target units."""
    y_scaled = np.asarray(y_scaled, dtype=np.float64)
    return y_scaled * scaler["std"] + scaler["mean"]


def compute_prediction_diagnostics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Measure prediction dispersion to detect constant-mean collapse."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    true_std = float(np.std(y_true))
    pred_std = float(np.std(y_pred))
    ratio = float(pred_std / true_std) if true_std > 0.0 else 0.0
    n_unique = int(np.unique(np.round(y_pred, 10)).size)
    return {
        "pred_std": pred_std,
        "true_std": true_std,
        "pred_std_ratio": ratio,
        "n_unique_preds": n_unique,
        "is_collapsed": bool(ratio < 1e-3 or n_unique <= 2),
    }


def build_xgb_model(
    params: dict,
    random_state: int = 42,
    n_jobs: int = -1,
    objective: str = "reg:squarederror",
    huber_slope: float | None = None,
) -> XGBRegressor:
    """Instantiate a reproducible histogram-based XGBRegressor."""
    extra = {}
    if objective == "reg:pseudohubererror" and huber_slope is not None:
        extra["huber_slope"] = float(huber_slope)
    return XGBRegressor(
        **params,
        objective=objective,
        tree_method="hist",
        random_state=random_state,
        n_jobs=n_jobs,
        **extra,
    )


def winsorize_train_targets(
    y_train: np.ndarray,
    quantiles: tuple[float, float] = (0.01, 0.99),
) -> tuple[np.ndarray, dict]:
    """Clip extreme training targets using train-only quantiles to stabilize tree splits."""
    y_train = np.asarray(y_train, dtype=np.float64)
    q_lo, q_hi = float(quantiles[0]), float(quantiles[1])
    lo, hi = np.quantile(y_train, [q_lo, q_hi])
    return np.clip(y_train, lo, hi), {"q_lo": q_lo, "q_hi": q_hi, "lo": float(lo), "hi": float(hi)}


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
