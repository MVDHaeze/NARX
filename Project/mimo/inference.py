from statsmodels.tsa.stattools import pacf
import pandas as pd
import numpy as np
from scipy.signal import correlate
from itertools import product
from sklearn.linear_model import LinearRegression
from Project.mimo.model import get_lagged_matrix
import statsmodels.api as sm

def lag_estimation_pacf(Ytr):
    """
    Estimate the lags between outputs using the partial autocorrelation function from time series analysis
    The estimations are calculated as the count of significant value "while" above a threshold (define by a standard WN)
    :param Ytr: Output variables as df
    :return: df with lags estimated for each combination of outputs variable
    """
    values = pacf(Ytr)[1:]  # PACF at lag 0 = 1 -> exclusion for the following count
    cut = 2 / np.sqrt(len(Ytr))  # for WN, IC @95% lies within +-2/sqrt(length of the ts Ytr)
    lag_hat = 0  # count values while outside IC (best way to do from a CS pov? ifelse? while? itertools?)
    for v in values:
        if abs(v) > cut:
            lag_hat += 1
        else:
            break
    lag_low = int(np.floor(
        lag_hat - cut * lag_hat))  # reuse of the cut threshold (no objective reason except it is already computed)
    lag_high = int(np.ceil(lag_hat + cut * lag_hat))  # bigger range with ceil/floor than simply closest integers
    return lag_hat, lag_low, lag_high

def lag_estimation_ccf_mimo(Ytr, Utr):
    """
    Estimate the lags between combinaisons of outputs Ytr and inputs Utr
    Compute the cross-correlation and take the argmax (=at what lag it is highest)
    :param Ytr: Output variables as df
    :param Utr: Intput variables as df
    :return: df with output estimated lags for each combinaison of output/input

    Comment:
    negative value for some pairing, change for having only positive value? (cf: causality in class TSA)
    fast fourier transform use in case computation become heavy downhill
    """
    y_n, y_s = Ytr.shape  # n for #observations, s for #signal
    u_n, u_s = Utr.shape
    delays_df = pd.DataFrame()
    timeline = np.arange(-u_n+1, y_n)
    for i in range(y_s):
        for j in range(u_s):
            y_centered = Ytr[:,i] - np.mean(Ytr[:,i])
            u_centered = Utr[:,j] - np.mean(Utr[:,j])
            corr = correlate(y_centered, u_centered, method='fft')
            delay_hat = timeline[np.argmax(np.abs(corr))]
            delays_df.at["Utr_{}".format(j), "Ytr_{}".format(i)] = delay_hat
    return delays_df

def lag_estimation_ccf_output(Ytr):
    """
    Similar to lag_estimation_ccf_mimo except only for outputs (no inputs)
    Estimate the lags between combinaisons of outputs Ytr
    Compute the cross-correlation and take the argmax (=at what lag it is highest)
    :param Ytr: Output variables as df
    :return: df with output estimated lags for each outputs

    Comment:
    negative value for some pairing
    fast fourier transform use in case computation become heavy downhill
    """
    Ytr_n, Ytr_s = Ytr.shape  # n for #observations, s for #signal
    lag_df = pd.DataFrame()
    timeline = np.arange(-Ytr_n+1, Ytr_n)
    for i,j in product(range(Ytr_s),range(Ytr_s)):
        Ytr_i_centered = Ytr[:,i] - np.mean(Ytr[:,i])
        Ytr_j_centered = Ytr[:,j] - np.mean(Ytr[:,j])
        corr = correlate(Ytr_i_centered, Ytr_j_centered, method='fft')
        lag_hat = timeline[np.argmax(np.abs(corr))]
        lag_df.at["Ytr_{}".format(i),"Ytr_{}".format(j)] = lag_hat
    return lag_df

#grid param mais avec delay + donne meilleur combi
def lag_grid_search(Ytr, Utr, d_values=[0,1,2], na_values=[1,2,3,4],
                nb_values=[1,2,3,4], val_split=0.8):

    cutoff  = int(len(Ytr) * val_split)
    Ytr_tr  = Ytr[:cutoff,]
    Ytr_val = Ytr[cutoff:,]
    Utr_tr  = Utr[:cutoff,]
    Utr_val = Utr[cutoff:,]

    results = []

    for d, na, nb in product(d_values, na_values, nb_values):
        # Get regressors
        y1_tr, y2_tr, u1_tr, u2_tr = get_lagged_matrix(Ytr_tr, Utr_tr, na, nb, dt=d)
        y1_vl, y2_vl, u1_vl, u2_vl = get_lagged_matrix(Ytr_val, Utr_val, na, nb, dt=d)

        X_tr  = np.column_stack([y1_tr, y2_tr, u1_tr, u2_tr])
        X_vl  = np.column_stack([y1_vl, y2_vl, u1_vl, u2_vl])
        Y_tr  = np.asarray(Ytr_tr)[-len(X_tr):]
        Y_vl  = np.asarray(Ytr_val)[-len(X_vl):]

        # On fit une regression sur chaque output individuellement
        reg_y1 = sm.OLS(Y_tr[:, 0], X_tr).fit()
        reg_y2 = sm.OLS(Y_tr[:, 0], X_tr).fit()

        pred_y1 = reg_y1.predict(X_vl)
        pred_y2 = reg_y2.predict(X_vl)

        nmse_y1 = (np.mean((Y_vl[:, 0] - pred_y1)**2)/ np.var(Y_vl[:, 0]))
        nmse_y2 = (np.mean((Y_vl[:, 1] - pred_y2)**2)/ np.var(Y_vl[:, 1]))

        results.append({
            'd'        : d,
            'na'       : na,
            'nb'       : nb,
            'nmse_y1'  : nmse_y1,
            'nmse_y2'  : nmse_y2,
            'nmse_mean': (nmse_y1 + nmse_y2) / 2
        })

    # Trie par NMSE moyen
    results_df = (pd.DataFrame(results)
                    .sort_values('nmse_mean')
                    .reset_index(drop=True))

    print(results_df.head())

    best = results_df.iloc[0]
    best_params = {'d': int(best['d']), 
                   'na': int(best['na']), 
                   'nb': int(best['nb'])}
    print(f"\nBest params : d={best_params['d']}, "
          f"na={best_params['na']}, nb={best_params['nb']}")

    return best_params, results_df