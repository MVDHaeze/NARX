import numpy as np
import pandas as pd


def get_narx1_data(n=1000, var=1, split=0.8):
    if split < 0 or split > 1:
        raise ValueError("split should be between 0 and 1")
    if var < 0:
        raise ValueError("var should be larger than 0")
    lag = 1
    # White Noise
    wn1 = np.random.normal(0, var, n)
    wn2 = np.random.normal(0, var, n)
    # Single Input (à revoir)
    mu = 0
    sigma = 0.4
    u = np.random.normal(mu, sigma, n + lag)  # need refinement, cf: exploration
    # Dual Output
    y1, y2 = np.zeros(n + lag), np.zeros(n + lag)
    for t in range(lag, n - lag):
        y1[t + 1] = (0.5 * y2[t - 1]) + np.sin(y2[t]) + 0.3 * u[t - 1] + wn1[t + 1]
        y2[t + 1] = (0.5 * y1[t - 1]) + np.sin(y1[t]) + 0.2 * u[t] + wn2[t + 1]
    Y = list(zip(y1, y2))
    cutoff_p = int(len(Y) * split)
    df_Y = pd.DataFrame(Y)
    df_U = pd.DataFrame(u)
    Ytr, Yts = df_Y.loc[:cutoff_p], df_Y.loc[
        cutoff_p:]  # Needed, cannot using train_test_split from sk due to the temporal nature of the data
    Utr, Uts = df_U.loc[:cutoff_p], df_U.loc[cutoff_p:]
    return Ytr, Yts, Utr, Uts
