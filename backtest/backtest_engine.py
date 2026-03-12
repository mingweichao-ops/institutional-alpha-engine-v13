import numpy as np

def backtest(signals, returns):

    strat = signals.shift(1) * returns

    equity = (1 + strat).cumprod()

    sharpe = strat.mean() / strat.std() * np.sqrt(252)

    return equity, sharpe