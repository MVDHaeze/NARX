import numpy as np
import pandas as pd

def get_narx2_data(n=1000, var=1, split=0.8):
    if split < 0 or split > 1:
        raise ValueError("split should be between 0 and 1")
    if var < 0:
        raise ValueError("var should be larger than 0")
    lag = 2
    # White Noise
    wn1 = np.random.normal(0, var, n)
    wn2 = np.random.normal(0, var, n)
    # Dual Input
    mu1 = 0  # np.mean(Utr_1)
    sigma1 = 0.4  # np.var(Utr_1)
    mu2 = 0  # np.mean(Utr_2)
    sigma2 = 0.4  # np.var(Utr_2)
    u1, u2 = np.random.normal(mu1, sigma1, n + lag), np.random.normal(mu2, sigma2,
                                                                      n + lag)  # need refinement, cf: exploration
    # Dual Output
    y1, y2 = np.zeros(n + lag), np.zeros(n + lag)
    for t in range(lag, n - lag):  # refactor for lisibility (still painful)
        num_y1_l = [y1[t], y1[t - 1], y1[t - 2], (y1[t - 2] - 1), u2[t - 1]]
        num_y1 = np.prod(num_y1_l) + u2[t]
        den_y1 = 1 + y2[t - 1] ** 2 + y2[t - 2] ** 2  # run overflow
        y1[t + 1] = num_y1 / den_y1 + wn1[t + 1]

        num_y2_l = [y2[t], y2[t - 1], y2[t - 2], (y2[t - 2] - 1), u1[t - 1]]
        num_y2 = np.prod(num_y2_l) + u1[t]
        den_y2 = 1 + y1[t - 1] ** 2 + y1[t - 2] ** 2
        y2[t + 1] = num_y2 / den_y2 + wn2[t + 1]

    Y = list(zip(y1, y2))
    U = list(zip(u1, u2))
    cutoff_p = len(Y) * split
    df_Y = pd.DataFrame(Y)
    df_U = pd.DataFrame(U)
    Ytr, Yts = df_Y.loc[:cutoff_p], df_Y.loc[
        cutoff_p:]  # Needed, cannot using train_test_spli from sk due to the temporal nature of the data
    Utr, Uts = df_U.loc[:cutoff_p], df_U.loc[cutoff_p:]
    return Ytr, Yts, Utr, Uts
