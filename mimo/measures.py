import numpy as np


def get_aic(y_true, y_pred, par):
    n = len(y_true)
    rss = np.sum((y_true - y_pred) ** 2)
    aic_val = n * np.log(rss / n) + 2 * par
    return np.mean(aic_val)


def get_mse(y_true, y_pred):
    mse = np.mean((y_true - y_pred) ** 2, axis=0)
    rmse = np.sqrt(mse)
    nmse = mse / np.var(y_true, axis=0)
    return rmse, nmse


def standardize(x):
    x = (x - np.mean(x)) / np.var(x)
    return x


def softsign(x):
    return x / (1 + np.abs(x))
