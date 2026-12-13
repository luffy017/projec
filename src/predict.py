"""Shared inference used by the app and the tests."""
import json
import numpy as np, pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from config import *
from data import load
from features import History, features_for

class Predictor:
    def __init__(self):
        self.meta = json.loads((MODELS/"meta.json").read_text())
        self.data = load(); self.history = History(self.data)
        self.clf = CatBoostClassifier().load_model(MODELS/"classifier.cbm")
        self.reg = CatBoostRegressor().load_model(MODELS/"regressor.cbm")

    def options(self, column):
        return sorted({x for v in self.data[column] for x in v})

    def predict(self, movie):
        if not movie["budget"] >= MIN_MONEY: raise ValueError(f"Budget must be at least ${MIN_MONEY:,}.")
        X = pd.DataFrame([features_for(movie, self.history)])[self.meta["features"]]
        pool = Pool(X, cat_features=self.meta["categorical"])
        p = float(self.clf.predict_proba(pool)[0,1]); z = float(self.reg.predict(pool)[0])
        lo, hi = self.meta["residual_q"]
        contrib = pd.Series(self.clf.get_feature_importance(pool, type="ShapValues")[0][:-1], index=X.columns)
        return {"probability": p, "success": p >= self.meta["threshold"], "revenue": float(np.exp(z)),
                "low": float(np.exp(z+lo)), "high": float(np.exp(z+hi)), "features": X,
                "drivers": contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:8]}

    def predict_many(self, movies):
        """Probability and revenue for many what-if versions of a film at once."""
        X = pd.DataFrame([features_for(m, self.history) for m in movies])[self.meta["features"]]
        pool = Pool(X, cat_features=self.meta["categorical"])
        return pd.DataFrame({"probability": self.clf.predict_proba(pool)[:,1], "revenue": np.exp(self.reg.predict(pool))})
