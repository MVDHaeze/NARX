
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from Project.mimo.model import model_pilot

# Deprecated
def get_aic(y,y_hat,par):
    n = len(y)
    rss = np.sum((y - y_hat)**2)
    aic_val = n * np.log(rss/n) + 2 * par
    return np.mean(aic_val)


    # Cross-validation
def evaluate_cv(Ytr, Utr, y_lag, u_lag, d=0,
                model_list=None):
    if model_list is None:
        raise ValueError("list of models to be cross validated")

    # Construire la matrice de features complète
    y1, y2, u1, u2 = model_pilot.get_lagged_matrix(Ytr, Utr, y_lag, u_lag, dt=d)
    X = np.column_stack([y1, y2, u1, u2])
    Y = np.asarray(Ytr)[-len(X):]

    tscv = TimeSeriesSplit()
    results = []

    for train_idx, test_idx in tscv.split(X):
        X_tr, X_ts = X[train_idx], X[test_idx]
        Y_tr, Y_ts = Y[train_idx], Y[test_idx]

        if model_list == "poly_ridge":
            poly = PolynomialFeatures(degree=2, include_bias=False)
            X_tr_poly = np.column_stack([np.ones(len(X_tr)),
                                         poly.fit_transform(X_tr)])
            X_ts_poly = np.column_stack([np.ones(len(X_ts)),
                                         poly.transform(X_ts)])
            m_y1 = Ridge(alpha=1.0, fit_intercept=False).fit(X_tr_poly, Y_tr[:, 0])
            m_y2 = Ridge(alpha=1.0, fit_intercept=False).fit(X_tr_poly, Y_tr[:, 1])
            y_pred1 = m_y1.predict(X_ts_poly)
            y_pred2 = m_y2.predict(X_ts_poly)

        elif model_list == "random_forest":
            m_y1 = RandomForestRegressor(n_estimators=100,
                                         random_state=42).fit(X_tr, Y_tr[:, 0])
            m_y2 = RandomForestRegressor(n_estimators=100,
                                         random_state=42).fit(X_tr, Y_tr[:, 1])
            y_pred1 = m_y1.predict(X_ts)
            y_pred2 = m_y2.predict(X_ts)

        else:
            raise ValueError("model_name must be 'poly_ridge' or 'random_forest'")

        nmse_y1 = np.mean((Y_ts[:, 0] - y_pred1) ** 2) / np.var(Y_ts[:, 0])
        nmse_y2 = np.mean((Y_ts[:, 1] - y_pred2) ** 2) / np.var(Y_ts[:, 1])
        results.append((nmse_y1 + nmse_y2) / 2)

    return np.mean(results), np.std(results)
