import numpy as np

# Deprecated
def get_aic(y,y_hat,par):
    n = len(y)
    rss = np.sum((y - y_hat)**2)
    aic_val = n * np.log(rss/n) + 2 * par
    return np.mean(aic_val)
