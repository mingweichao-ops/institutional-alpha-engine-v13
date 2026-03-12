import numpy as np


def risk_parity_weights(cov):

    vol = np.sqrt(np.diag(cov))

    inv_vol = 1 / vol

    weights = inv_vol / inv_vol.sum()

    return weights