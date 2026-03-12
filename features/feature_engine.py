import pandas as pd
import numpy as np


class FeatureEngine:

    def __init__(self, df):
        self.df = df.copy()

    def returns(self):

        self.df["ret_1"] = self.df["close"].pct_change(1)
        self.df["ret_5"] = self.df["close"].pct_change(5)
        self.df["ret_20"] = self.df["close"].pct_change(20)

    def momentum(self):

        self.df["mom_20"] = self.df["close"].pct_change(20)
        self.df["mom_60"] = self.df["close"].pct_change(60)
        self.df["mom_120"] = self.df["close"].pct_change(120)

    def moving_average(self):

        self.df["ma_10"] = self.df["close"].rolling(10).mean()
        self.df["ma_20"] = self.df["close"].rolling(20).mean()
        self.df["ma_50"] = self.df["close"].rolling(50).mean()

    def ma_distance(self):

        self.df["dist_ma20"] = self.df["close"] / self.df["ma_20"] - 1
        self.df["dist_ma50"] = self.df["close"] / self.df["ma_50"] - 1

    def volatility(self):

        self.df["vol_10"] = self.df["ret_1"].rolling(10).std()
        self.df["vol_20"] = self.df["ret_1"].rolling(20).std()
        self.df["vol_60"] = self.df["ret_1"].rolling(60).std()

    def trend(self):

        self.df["trend_20"] = np.sign(self.df["close"] - self.df["ma_20"])
        self.df["trend_50"] = np.sign(self.df["close"] - self.df["ma_50"])

    def rsi(self, window=14):

        delta = self.df["close"].diff()

        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        avg_gain = gain.rolling(window).mean()
        avg_loss = loss.rolling(window).mean()

        rs = avg_gain / avg_loss

        self.df["rsi"] = 100 - (100 / (1 + rs))

    def volume_features(self):

        if "volume" not in self.df.columns:
            return

        self.df["vol_mean_20"] = self.df["volume"].rolling(20).mean()
        self.df["vol_ratio"] = self.df["volume"] / self.df["vol_mean_20"]

    def build(self):

        self.returns()
        self.momentum()
        self.moving_average()
        self.ma_distance()
        self.volatility()
        self.trend()
        self.rsi()
        self.volume_features()

        return self.df