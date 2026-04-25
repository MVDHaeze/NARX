from statsmodels.tsa.stattools import pacf
import pandas as pd
import numpy as np
from scipy.signal import correlate, medfilt
import matplotlib.pyplot as plt
from itertools import product
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import PolynomialFeatures
from .measures import get_aic


# Partial auto-correlation function for lag estimation
def lag_estimation(x):
    values = pacf(x)[1:]  # PACF always = 1 at lag 0 -> exclusion
    cut = 2 / np.sqrt(len(x))  # for WN, IC @95% lies within +-2/sqrt(length of the ts x)
    lag_hat = 0  # count values while outside IC (best way to do from a CS pov? ifelse? while? itertools?)
    for v in values:
        if abs(v) > cut:
            lag_hat += 1
        else:
            break
    lag_low = int(np.floor(
        lag_hat - cut * lag_hat))  # reuse of the cut treshold (no objective reason except it is already computed)
    lag_high = int(np.ceil(lag_hat + cut * lag_hat))  # bigger range with ceil/floor than simply closest integers
    return lag_hat, lag_low, lag_high


def delay_estimation(y, u):
    """
    Identify the delay (dead time) between inputs and outputs
    :param y: Output df
    :param u: Input df
    :return: df with output estimated delay for each inputs

    Comment: negative value for some pairing, change for having only positive value (questionable, but fixed temp)
    """
    y_n, y_s = y.shape  # n for #observations, s for #signal
    u_n, u_s = u.shape
    delays_df = pd.DataFrame()
    timeline = np.arange(-u_n + 1, y_n)
    for i in range(y_s):
        for j in range(u_s):
            y_centered = y[i] - np.mean(y[i])
            u_centered = u[j] - np.mean(u[j])
            corr = correlate(y_centered, u_centered, method='fft')
            delay_hat = timeline[np.argmax(np.abs(corr))] #I guess negative value are non causal? (cf: causal ARMA in TSA)
            delays_df.at["Utr_{}".format(j), "Ytr_{}".format(i)] = delay_hat
    return delays_df


def dict_iter(d):
    for v in product(*d.values()):
        yield dict(zip(d.keys(), v))


def grid_param(y, u, max_poly_d=2, max_lag=4):
    """
    Generate a dataframe containing combinaison of lags for the output and the input, plus a value for the polynomial degree to be used in polynomial adjustment

    :param y: output df
    :param u: input df
    :param max_poly_d: maximum of polynomial degree for polynomial adjustment
    :param max_lag: if estimated lag on observation return zero lags, arbitrarily generate some
    :return: a dataframe containing the polynome degree, the output (y_1 and y_2) lags and the input (u_1 and u_2) lags

    Comment: could be improved with vectorization instead of loops ^^
    """

    if max_poly_d > 5:
        raise ValueError("risk of overfitting")
    if len(u) != len(y):
        raise ValueError("input and output must have same length")

    hyperparam_dict = {}
    poly_d = range(0, max_poly_d + 1)  # to include max poly in the iteration
    hyperparam_dict["poly_d"] = poly_d

    for i in range(0, len(list(y))):
        lag, low, high = lag_estimation(y[i])
        if lag != 0:
            lag_range = range(low, high + 1)
            hyperparam_dict["lag_ytr{}".format(i)] = lag_range
        else:  # generate arbitrary grid of lags if the estimation is zero
            lag_range = range(1,max_lag) # forced to initiate the grid, should find a way to make it work without excluding lag (1,0) ot (0,1)
            hyperparam_dict["lag_ytr{}".format(i)] = lag_range
    for j in range(0, len(list(u))):
        lag, low, high = lag_estimation(u[j])
        if lag != 0:
            lag_range = range(low, high + 1)
            hyperparam_dict["lag_utr{}".format(j)] = lag_range
        else:  # generate arbitrary grid of lags if the estimation is zero
            lag_range = range(1,max_lag)
            hyperparam_dict["lag_utr{}".format(j)] = lag_range

    param_grid = []
    for param in dict_iter(hyperparam_dict):
        param_grid.append(param)

    param_grid_df = pd.DataFrame(param_grid)

    return param_grid_df


# WIP
def search_best(y, u, max_poly_d=2):
    """
    Comppute the AIC and the MSE for various combinations of lags and polynomes

    :param y: output df
    :param u: input df
    :param max_poly_d: maximum of polynomial degree for polynomial adjustment
    :return: a dataframe containing the polynome degree, the output (y_1 and y_2) lags, the input (u_1 and u_2) lags, their AIC based on polynomial regression and the MSE
    """
    from Project.mimo.pilot import get_matrix_lagged
    grid_list = grid_param(y, u, max_poly_d)

    aic_grid_df = grid_list.reindex(grid_list.columns.tolist() + ['aic', 'mse'], axis=1)
    for index, row in grid_list.iterrows():
        max_y_lag = max(row["lag_ytr0"], row["lag_ytr1"])
        opt_input = row["lag_utr1"] if "lag_utr1" in grid_list.columns else 0 # diff entre NARX1 et deux et pas le temps de gerer ca autrement
        max_u_lag = max(row["lag_utr0"], opt_input)
        y_lagged, u_lagged = get_matrix_lagged(y, u, max_y_lag, max_u_lag)

        poly_adj = PolynomialFeatures(degree=row["poly_d"])
        y_fit_poly = poly_adj.fit_transform(y_lagged)
        y_cut = y[max_y_lag:(max_y_lag + len(y_fit_poly))] # quick fix, clairement pas terrible
        model = Ridge(alpha=1).fit(y_fit_poly, y_cut)
        y_pred = model.predict(y_fit_poly)

        mse = mean_squared_error(y_cut, y_pred)
        par = y_fit_poly.shape[1]
        aic_val = get_aic(y_cut, y_pred, par)
        aic_grid_df.at[index, "aic"] = aic_val
        aic_grid_df.at[index, "mse"] = mse

    return aic_grid_df
