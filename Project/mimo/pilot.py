import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from .features import delay_estimation

def get_narx1_data(var=1, split=0.8):
    """
    Generate data for the first NARX Pilot, specifying the variance for the white noise and the split between train/test data

    :param var: variance of the white noise
    :param split: percentage of data to be used for training

    :return: 4 dataframes (Output train, output test, input train, input test)
    """
    if split < 0 or split > 1:
        raise ValueError("split should be between 0 and 1")
    if var < 0:
        raise ValueError("var should be larger than 0")
    max_lag = 1
    n = 1000
    # White Noise
    wn1 = np.random.normal(0, np.sqrt(var), n)
    wn2 = np.random.normal(0, np.sqrt(var), n)
    # Single Input (à revoir)
    mu = 0
    sigma_u = 0.4
    u = np.random.normal(mu, sigma_u, n + max_lag)  # need refinement, cf: exploration
    # Dual Output
    y1, y2 = np.zeros(n + max_lag), np.zeros(n + max_lag) #pre-populate the arrays
    for t in range(max_lag, n - 1):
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

def softsign_transform(x):
    """
    Rescale data point between [-1, 1] using a softsign transformation.

    :param x: array to transform
    :return: transformed array
    """
    return x / (1 + abs(x))

def get_narx2_data(var=1, split=0.8):
    """
    Generate data for the second NARX Pilot, specifying the variance for the white noise and the split between train/test data

    :param var: variance of the white noise
    :param split: percentage of data to be used for training

    :return: 4 dataframes (Output train, output test, input train, input test)
    """

    if split < 0 or split > 1:
        raise ValueError("split should be between 0 and 1")
    if var < 0:
        raise ValueError("var should be larger than 0")
    lag = 2
    n = 1000
    # White Noise
    wn1 = np.random.normal(0, np.sqrt(var), n)
    wn2 = np.random.normal(0, np.sqrt(var), n)
    # Dual Input
    mu1 = 0  # np.mean(Utr_1)
    sigma1 = 0.4  # np.var(Utr_1)
    mu2 = 0  # np.mean(Utr_2)
    sigma2 = 0.4  # np.var(Utr_2)
    u1, u2 = np.random.normal(mu1, sigma1, n + lag), np.random.normal(mu2, sigma2,
                                                                      n + lag)  # need refinement, cf: exploration
    # Dual Output
    y1, y2 = np.zeros(n + lag), np.zeros(n + lag)  # pre-populate the arrays
    for t in range(lag, n - lag):  # to refactor
        num_y1_l = [y1[t], y1[t - 1], y1[t - 2], y1[t - 2] - 1, u2[t - 1]]
        num_y1_l = list(map(lambda x: softsign_transform(x), num_y1_l))
        num_y1 = (np.prod(num_y1_l) + u2[t])
        den_y1 = 1 + y2[t - 1] ** 2 + y2[t - 2] ** 2  # run overflow, exploding value -> normalize denominator? -> softsign num
        y1[t + 1] = num_y1 / den_y1 + wn1[t + 1]

        num_y2_l = [y2[t], y2[t - 1], y2[t - 2], y2[t - 2] - 1, u1[t - 1]]
        num_y2_l = list(map(lambda x: softsign_transform(x), num_y2_l))
        num_y2 = (np.prod(num_y2_l) + u1[t])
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

def get_matrix_lagged(y, u, y_lag, u_lag):
        """
        Generate a regressors matrix based on specified output lags and input lags

        :param y: output array
        :param u: intput array
        :param y_lag: chosen output lag
        :param u_lag: chosen input lag

        :return: 2 arrays for the output and input lagged datapoints
        """
        y = y.to_numpy()
        u = u.to_numpy()
        y_n, y_s = y.shape  # n for #observations, s for #signal
        u_n, u_s = u.shape
        n = len(y)  # 801
        max_lag = max(y_lag, u_lag)  # 2 ou 3 par ex

        rows = []
        # lag = max_lag if excludeFirst else
        for k in range(max_lag, n):
            row = {}
            for l in range(1, y_lag + 1):
                for i in range(y_s):
                    row[f"Y{i}_minus{l}"] = y[k - l, i]
            for m in range(1, u_lag + 1):
                for i in range(u_s):
                    row[f"U{i}_minus{m}"] = u[k - m, i]
            rows.append(row)

        df = pd.DataFrame(rows)

        y_col = [f"Y{i}_minus{l}" for i in range(y_s) for l in range(1, y_lag + 1)]
        u_col = [f"U{i}_minus{l}" for i in range(u_s) for l in range(1, u_lag + 1)]

        df = df[y_col + u_col]

        return df[y_col], df[u_col]