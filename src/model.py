import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import Pipeline
from catboost import CatBoostRegressor


CAT_FEATURES = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type",]

class LogTargetCatBoost(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        iterations=700,
        depth=7,
        learning_rate=0.09082660862611698,
        l2_leaf_reg=12.557537814075522,
        random_strength=2.9133599393870324,
        random_seed=42,
        thread_count=8,
        verbose=100,
    ):
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.random_strength = random_strength
        self.random_seed = random_seed
        self.thread_count = thread_count
        self.verbose = verbose

    def fit(self, X, y):
        self.model_ = CatBoostRegressor(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            l2_leaf_reg=self.l2_leaf_reg,
            random_strength=self.random_strength,
            loss_function="RMSE",
            random_seed=self.random_seed,
            thread_count=self.thread_count,
            verbose=self.verbose,
            allow_writing_files=False,
            cat_features=CAT_FEATURES,
        )

        self.model_.fit(X, np.log1p(y))
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def predict(self, X):
        predictions = self.model_.predict(X)
        return np.maximum(np.expm1(predictions), 0)


def build_catboost_log_pipeline():
    return Pipeline([
        ("preprocessor", CatBoostPreprocessor()),
        ("model", LogTargetCatBoost()),
    ])


class CatBoostPreprocessor(BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        for col in CAT_FEATURES:
            X[col] = X[col].fillna("__MISSING__").astype(str)

        return X
