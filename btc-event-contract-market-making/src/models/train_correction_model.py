from __future__ import annotations

import argparse
import pickle

import numpy as np
import pandas as pd

try:
    import joblib
except Exception:  # pragma: no cover
    joblib = None

try:
    from lightgbm import LGBMClassifier
except Exception:  # pragma: no cover
    LGBMClassifier = None

try:
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
except Exception:  # pragma: no cover
    GradientBoostingClassifier = None
    RandomForestClassifier = None

from src.analytics.metrics import brier_score, expected_calibration_error, probability_log_loss
from src.data.io import read_table, write_table
from src.features.build_features import FEATURE_COLUMNS
from src.utils.config import ensure_parent, load_config, resolve_path


MODEL_FEATURES = ["mc_probability", "mc_annual_volatility", "strike_offset", "time_to_expiry_minutes"] + FEATURE_COLUMNS


class NumpyLogisticCorrection:
    def __init__(self, learning_rate: float = 0.05, epochs: int = 1200, l2: float = 0.01) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None

    def fit(self, x: pd.DataFrame, y: pd.Series) -> "NumpyLogisticCorrection":
        arr = x.to_numpy(dtype=float)
        self.mean_ = arr.mean(axis=0)
        self.std_ = arr.std(axis=0)
        self.std_[self.std_ == 0] = 1
        z = (arr - self.mean_) / self.std_
        z = np.c_[np.ones(len(z)), z]
        target = y.to_numpy(dtype=float)
        self.coef_ = np.zeros(z.shape[1])
        for _ in range(self.epochs):
            pred = 1 / (1 + np.exp(-z @ self.coef_))
            grad = z.T @ (pred - target) / len(z)
            grad[1:] += self.l2 * self.coef_[1:]
            self.coef_ -= self.learning_rate * grad
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        if self.mean_ is None or self.std_ is None or self.coef_ is None:
            raise RuntimeError("Model has not been fitted")
        arr = (x.to_numpy(dtype=float) - self.mean_) / self.std_
        z = np.c_[np.ones(len(arr)), arr]
        p = 1 / (1 + np.exp(-z @ self.coef_))
        return np.c_[1 - p, p]


def time_split(df: pd.DataFrame, validation_fraction: float, test_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered = df.sort_values("start_time").reset_index(drop=True)
    n = len(ordered)
    test_start = int(n * (1 - test_fraction))
    val_start = int(test_start * (1 - validation_fraction))
    return ordered.iloc[:val_start], ordered.iloc[val_start:test_start], ordered.iloc[test_start:]


def make_model(cfg: dict) -> object:
    params = cfg.get("model", {})
    if LGBMClassifier is not None:
        return LGBMClassifier(
            n_estimators=int(params.get("n_estimators", 250)),
            max_depth=int(params.get("max_depth", 3)),
            learning_rate=float(params.get("learning_rate", 0.04)),
            random_state=int(params.get("random_state", 7)),
            verbose=-1,
        )
    if GradientBoostingClassifier is not None and int(params.get("n_estimators", 250)) > 200:
        return GradientBoostingClassifier(
            n_estimators=int(params.get("n_estimators", 250)),
            max_depth=int(params.get("max_depth", 3)),
            learning_rate=float(params.get("learning_rate", 0.04)),
            random_state=int(params.get("random_state", 7)),
        )
    if RandomForestClassifier is not None:
        return RandomForestClassifier(n_estimators=250, min_samples_leaf=20, random_state=int(params.get("random_state", 7)))
    return NumpyLogisticCorrection(learning_rate=float(params.get("learning_rate", 0.04)))


def train_and_predict(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, object, dict[str, float]]:
    df = df.copy()
    df["start_time"] = pd.to_datetime(df["start_time"], utc=True)
    train, val, test = time_split(
        df,
        float(cfg["model"].get("validation_fraction", 0.2)),
        float(cfg["model"].get("test_fraction", 0.2)),
    )
    model = make_model(cfg)
    train_fit = pd.concat([train, val], ignore_index=True)
    model.fit(train_fit[MODEL_FEATURES], train_fit["outcome"])
    df["ml_probability"] = np.clip(model.predict_proba(df[MODEL_FEATURES])[:, 1], 0.001, 0.999)
    df["ml_fair_value"] = df["ml_probability"]
    test_pred = df.loc[test.index]
    metrics = {
        "mc_brier": brier_score(test_pred["outcome"], test_pred["mc_probability"]),
        "ml_brier": brier_score(test_pred["outcome"], test_pred["ml_probability"]),
        "mc_log_loss": probability_log_loss(test_pred["outcome"], test_pred["mc_probability"]),
        "ml_log_loss": probability_log_loss(test_pred["outcome"], test_pred["ml_probability"]),
        "mc_ece": expected_calibration_error(test_pred["outcome"], test_pred["mc_probability"]),
        "ml_ece": expected_calibration_error(test_pred["outcome"], test_pred["ml_probability"]),
    }
    metrics["brier_improvement_pct"] = 100 * (metrics["mc_brier"] - metrics["ml_brier"]) / metrics["mc_brier"]
    metrics["calibration_bins"] = 10.0
    return df, model, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/btc_hourly.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    predictions, model, metrics = train_and_predict(read_table(resolve_path(cfg, "monte_carlo")), cfg)
    write_table(predictions, resolve_path(cfg, "predictions"))
    model_path = resolve_path(cfg, "model")
    ensure_parent(model_path)
    if joblib is not None:
        joblib.dump(model, model_path)
    else:
        with model_path.open("wb") as fh:
            pickle.dump(model, fh)
    print("Model evaluation on time-ordered test set:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.6f}")


if __name__ == "__main__":
    main()
