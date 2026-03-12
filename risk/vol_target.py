import numpy as np


def vol_target(returns, target_vol=0.15):

    vol = returns.rolling(20).std() * np.sqrt(252)

    scale = target_vol / vol

    return returns * scale