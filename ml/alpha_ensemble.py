import lightgbm as lgb
import xgboost as xgb
import numpy as np


class AlphaEnsemble:

    def __init__(self):
        self.lgb_model = None
        self.xgb_model = None

    def train(self, X, y):

        self.lgb_model = lgb.LGBMRegressor(
            n_estimators=500,
            learning_rate=0.01,
            max_depth=6
        )

        self.xgb_model = xgb.XGBRegressor(
            n_estimators=500,
            learning_rate=0.01,
            max_depth=6
        )

        self.lgb_model.fit(X, y)
        self.xgb_model.fit(X, y)

    def predict(self, X):

        p1 = self.lgb_model.predict(X)
        p2 = self.xgb_model.predict(X)

        return (p1 + p2) / 2