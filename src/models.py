"""
Model building blocks shared by training (src/train.py) and serving (src/predictor.py).

  Ensemble   the deployed model: weighted sum of LightGBM and CatBoost predictions of log(rent)
             (+ an intercept). An average has weights 0.5/0.5; a stacked model has weights
             learned by a Ridge meta-model; a single model has weight 1.
  TextModel  TF-IDF + Ridge on the ad description -> "text_score" (its guess of log rent),
             which the full model uses as one extra feature (stacking).

Everything here works in LOG space, because the models were trained on log1p(rent).
"""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from lightgbm import LGBMRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from src.features import CAT


def for_lightgbm(X: pd.DataFrame) -> pd.DataFrame:
    """LightGBM handles categories natively when the columns have pandas 'category' dtype.
    At prediction time LightGBM maps them back to the categories it saw in training."""
    X = X.copy()
    for c in CAT:
        X[c] = X[c].astype(str).astype("category")
    return X


def for_catboost(X: pd.DataFrame) -> pd.DataFrame:
    """CatBoost takes categories as plain strings (it encodes them itself)."""
    X = X.copy()
    for c in CAT:
        X[c] = X[c].astype(str)
    return X


def predict_member(kind: str, model, X: pd.DataFrame) -> np.ndarray:
    return model.predict(for_lightgbm(X) if kind == "lightgbm" else for_catboost(X))


def shap_member(kind: str, model, X: pd.DataFrame) -> np.ndarray:
    """SHAP values in log space, one column per feature (the bias column is dropped)."""
    if kind == "lightgbm":
        return model.predict(for_lightgbm(X), pred_contrib=True)[:, :-1]
    pool = Pool(for_catboost(X), cat_features=[c for c in CAT if c in X.columns])
    return model.get_feature_importance(pool, type="ShapValues")[:, :-1]


class Ensemble:
    """log_rent = intercept + sum(weight_i * model_i(X))."""

    def __init__(self, features, members, weights, intercept=0.0, name="ensemble"):
        self.features = list(features)
        self.members = members                    # list of (kind, fitted model)
        self.weights = [float(w) for w in weights]
        self.intercept = float(intercept)
        self.name = name

    def predict_log(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.features]
        return self.intercept + sum(w * predict_member(k, m, X)
                                    for (k, m), w in zip(self.members, self.weights, strict=True))

    def shap_log(self, X: pd.DataFrame) -> np.ndarray:
        """SHAP values are additive, so the ensemble's are the weighted sum of its members'."""
        X = X[self.features]
        return sum(w * shap_member(k, m, X)
                   for (k, m), w in zip(self.members, self.weights, strict=True))


def make_lightgbm(params: dict, seed: int) -> LGBMRegressor:
    return LGBMRegressor(random_state=seed, verbose=-1, subsample_freq=1, **params)


def make_catboost(params: dict, seed: int) -> CatBoostRegressor:
    return CatBoostRegressor(random_seed=seed, verbose=0, allow_writing_files=False, **params)


class TextModel:
    """TF-IDF (words and word pairs) + Ridge regression on log rent."""

    def __init__(self, seed: int = 42):
        self.vectorizer = TfidfVectorizer(min_df=5, max_features=20_000, ngram_range=(1, 2),
                                          sublinear_tf=True)
        self.ridge = Ridge(alpha=3.0, random_state=seed)

    def fit(self, texts, y_log):
        self.ridge.fit(self.vectorizer.fit_transform(texts), y_log)
        return self

    def score(self, texts) -> np.ndarray:
        return self.ridge.predict(self.vectorizer.transform(texts))
