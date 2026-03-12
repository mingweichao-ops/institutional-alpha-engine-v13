import pandas as pd
import numpy as np

def momentum_factor(returns, window=252):

    score = returns.rolling(window).sum()

    return score.rank(axis=1)


def value_factor(price, fundamentals):

    value = fundamentals / price

    return value.rank(axis=1)