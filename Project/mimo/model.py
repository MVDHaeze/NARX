from Project.mimo.pilot import get_matrix_lagged
from Project.mimo.features import grid_param

class MIMO_Model:
    def __init__(self, Y, U):
        self.Y = Y
        self.U = U

    def polyReg (self, max_poly_d):
        grid_list = grid_param(y, u, max_poly_d)

        count = 1
        aic_grid_df = grid_list.reindex(grid_list.columns.tolist() + ['aic', 'mse'], axis=1)
        for index, row in grid_list.iterrows():
            max_y_lag = max(row["lag_ytr0"], row["lag_ytr1"])
            max_u_lag = max(row["lag_utr0"], row["lag_utr0"])
            y_lagged, u_lagged = get_matrix_lagged(y, u, max_y_lag, max_u_lag)

            poly_adj = PolynomialFeatures(degree=row["poly_d"])
            y_fit_poly = poly_adj.fit_transform(y_lagged)
            model = Ridge(alpha=1).fit(y_fit_poly, y[max_y_lag:])  # un peu violent
            y_pred = model.predict(y_fit_poly)

            mse = mean_squared_error(y[max_y_lag:], y_pred)
            par = y_fit_poly.shape[1]
            aic_val = get_aic(y[max_y_lag:], y_pred, par)
            aic_grid_df.at[index, "aic"] = aic_val
            aic_grid_df.at[index, "mse"] = mse

        return aic_grid_df