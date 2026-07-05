from __future__ import annotations

from pathlib import Path

import numpy as np


class XGBoostWrapper:
    model_name = "xgboost"

    def __init__(self, **params):
        self.params = params
        self.model = None

    def fit(self, features: np.ndarray, y: np.ndarray):
        try:
            from sklearn.multioutput import MultiOutputRegressor
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise ImportError("xgboost is required for XGBoostWrapper and is not installed") from exc
        base = XGBRegressor(**({"n_estimators": 100, "max_depth": 3, "learning_rate": 0.05} | self.params))
        self.model = MultiOutputRegressor(base)
        self.model.fit(features, y)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("XGBoostWrapper.predict called before fit")
        return self.model.predict(features)

    def save(self, path: str | Path) -> None:
        import joblib

        joblib.dump(self.model, path)

