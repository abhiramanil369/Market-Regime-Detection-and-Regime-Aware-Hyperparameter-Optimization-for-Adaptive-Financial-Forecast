import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.optimizer.forecasting_datasets import VOL_EPS

HAR_RV_FEATURES = [
    "stock_volatility_5d",
    "stock_volatility_10d",
    "stock_volatility_20d",
    "stock_high_low_range",
    "stock_atr_pct_14",
    "nifty_volatility_5d",
    "nifty_volatility_20d",
    "vix_close",
]


class HARRVBaseline:
    """
    Heterogeneous Autoregressive (HAR-RV-X) Ridge baseline for next-day Parkinson volatility.

    Fits on log-volatility ratio `ln((sigma_{t+1} + eps) / (stock_vol_20d + eps))`
    so predictions remain strictly positive and scale-invariant across volatility regimes.
    """

    def __init__(self, alpha: float = 10.0, features: list[str] | None = None):
        self.alpha = alpha
        self.features = list(features or HAR_RV_FEATURES)
        self.model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=alpha)),
            ]
        )

    def fit(self, df: pd.DataFrame, model_target_col: str = "target_next_day_log_vol_ratio"):
        X = df[self.features].to_numpy(dtype=np.float64)
        y = df[model_target_col].to_numpy(dtype=np.float64)
        self.model.fit(X, y)
        return self

    def predict(self, df: pd.DataFrame, anchor_col: str = "stock_volatility_20d") -> np.ndarray:
        X = df[self.features].to_numpy(dtype=np.float64)
        anchor = df[anchor_col].to_numpy(dtype=np.float64)
        pred_log_ratio = self.model.predict(X)
        pred_vol = np.exp(np.clip(pred_log_ratio, -10.0, 10.0)) * (anchor + VOL_EPS) - VOL_EPS
        return np.maximum(pred_vol, VOL_EPS)


class RidgeReturnBaseline:
    """Standardized Ridge regression baseline for stock return forecasting."""

    def __init__(self, alpha: float = 1000.0, features: list[str] | None = None):
        self.alpha = alpha
        self.features = list(features or [])
        self.model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=alpha)),
            ]
        )

    def fit(self, df: pd.DataFrame, target_col: str):
        X = df[self.features].to_numpy(dtype=np.float64)
        y = df[target_col].to_numpy(dtype=np.float64)
        self.model.fit(X, y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.features].to_numpy(dtype=np.float64)
        return self.model.predict(X)


def compute_daily_spearman_ic(
    dates: pd.Series | np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    min_stocks: int = 10,
) -> dict:
    """
    Compute cross-sectional Spearman rank IC per trading date and summarize mean, std, and ICIR.

    Note: ICIR is unannualized (mean / std across daily cross-sections).
    """
    tmp = pd.DataFrame(
        {
            "Date": np.asarray(dates),
            "y_true": np.asarray(y_true, dtype=np.float64),
            "y_pred": np.asarray(y_pred, dtype=np.float64),
        }
    )
    ics = []
    for _, grp in tmp.groupby("Date", sort=False):
        if len(grp) < min_stocks:
            continue
        if grp["y_pred"].nunique() <= 1 or grp["y_true"].nunique() <= 1:
            continue
        corr, _ = spearmanr(grp["y_true"], grp["y_pred"])
        if np.isfinite(corr):
            ics.append(float(corr))

    if not ics:
        return {"mean_ic": np.nan, "std_ic": np.nan, "icir": np.nan, "n_ic_dates": 0}
    arr = np.asarray(ics, dtype=np.float64)
    std = float(np.std(arr))
    return {
        "mean_ic": float(np.mean(arr)),
        "std_ic": std,
        "icir": float(np.mean(arr) / std) if std > 1e-12 else 0.0,
        "n_ic_dates": int(arr.size),
    }
