import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from .features import delay_estimation
import statsmodels.api as sm
from sklearn.preprocessing import PolynomialFeatures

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
    max_lag = 2
    n = 1000
    # White Noise
    wn1 = np.random.normal(0, np.sqrt(var), n)
    wn2 = np.random.normal(0, np.sqrt(var), n)
    # Single Input (à revoir)
    mu = 0
    sigma_u = 0.4
    u = np.random.normal(mu, sigma_u, n)  # need refinement, cf: exploration
    # Dual Output
    y1, y2 = np.zeros(n), np.zeros(n)  # pre-populate the arrays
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
        den_y1 = 1 + y2[t - 1] ** 2 + y2[
            t - 2] ** 2  # run overflow, exploding value -> normalize denominator? -> softsign num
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

class Pilot:
    def __init__(self, Y, U):
        self.Y = Y
        self.U = U

    def get_lagged_matrix(self, y_lag, u_lag):
        """
        Generate a regressors matrix based on specified output lags and input lags

        :param y_lag: chosen output lag
        :param u_lag: chosen input lag

        :return: 4 df ( 2 for the output and 2 for input lagged datapoints)
        """
        y = np.asarray(self.Y)
        u = np.asarray(self.U)

        y_n, y_s = y.shape  # n for #observations, s for #signal
        u_n, u_s = u.shape
        n = len(y)  # 801
        max_lag = max(y_lag, u_lag)  # 2 ou 3 par ex

        rows = []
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
        y1 = df[y_col].iloc[:, :y_lag]
        y2 = df[y_col].iloc[:, y_lag:]
        u1 = df[u_col].iloc[:, :u_lag]
        u2 = df[u_col].iloc[:, u_lag:]

        return y1, y2, u1, u2

    def fit_ols(self, y_lag, u_lag):
        """
        Fit a OLS regression model

        :param y_lag: lag estimation for the output or arbitrary value
        :param u_lag: lag estimation for the input or arbitrary value
        :return: OLS object for the 2 output
        """
        y1,y2,u1,u2 = self.get_lagged_matrix(y_lag, u_lag)
        X = np.column_stack([y1,y2,u1,u2])
        X = sm.add_constant(X)
        Y_true = np.asarray(self.Y)
        Y_true = Y_true[-len(X):]
        model_y1 = sm.OLS(Y_true[:,0],X).fit()
        model_y2 = sm.OLS(Y_true[:,1],X).fit()
        return model_y1, model_y2

    def fit_poly(self, y_lag, u_lag, poly_d):
        """

        :param y_lag:
        :param u_lag:
        :param poly_d:
        :return:
        """
        y1,y2,u1,u2 = self.get_lagged_matrix(y_lag, u_lag)
        X = np.column_stack([y1,y2,u1,u2])

        poly = PolynomialFeatures(degree=poly_d)
        X_poly = poly.fit_transform(X)
        X_poly = sm.add_constant(X_poly) # // au tp
        Y_true = np.asarray(self.Y)
        Y_true = Y_true[-len(X_poly):]
        model_poly_y1 = sm.OLS(Y_true[:, 0], X_poly).fit()
        model_poly_y2 = sm.OLS(Y_true[:, 1], X_poly).fit()
        return model_poly_y1, model_poly_y2