import pandas as pd
import numpy as np

def breakout_signal(price, window=50):

    high = price.rolling(window).max()
    low = price.rolling(window).min()

    signal = np.where(price > high.shift(1), 1,
             np.where(price < low.shift(1), -1, 0))

    return pd.Series(signal, index=price.index)


def momentum_signal(price, lookback=252):

    ret = price.pct_change(lookback)

    signal = np.sign(ret)

    return signal