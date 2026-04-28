
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from Project.mimo.model import get_lagged_matrix

# Deprecated
def get_aic(y,y_hat,par):
    n = len(y)
    rss = np.sum((y - y_hat)**2)
    aic_val = n * np.log(rss/n) + 2 * par
    return np.mean(aic_val)