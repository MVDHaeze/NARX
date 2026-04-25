import numpy as np
import pandas as pd


class MIMO_pipeline:
    def __init__(self, y_lag, u_lag):
        self.y_lag = y_lag
        self.u_lag = u_lag

    def get_regressors(self, Y,U):
        y = np.asarray(Y)
        u = np.asarray(U)
        y_n, y_s = y.shape  # n for #observations, s for #signal
        u_n, u_s = u.shape
        n = len(y)  # 801
        max_lag = max(self.y_lag, self.u_lag)  # 2 ou 3 par ex

        rows = []
        # lag = max_lag if excludeFirst else
        for k in range(max_lag, n):
            row = {}
            for l in range(1, self.y_lag + 1):
                for i in range(y_s):
                    row[f"Y{i}_minus{l}"] = y[k - l, i]
            for m in range(1, self.u_lag + 1):
                for i in range(u_s):
                    row[f"U{i}_minus{m}"] = u[k - m, i]
            rows.append(row)

        df = pd.DataFrame(rows)

        y_col = [f"Y{i}_minus{l}" for i in range(y_s) for l in range(1, self.y_lag + 1)]
        u_col = [f"U{i}_minus{l}" for i in range(u_s) for l in range(1, self.u_lag + 1)]

        df = df[y_col + u_col]

        return df
