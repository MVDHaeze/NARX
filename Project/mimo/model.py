import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from scipy.stats import probplot
from sklearn.kernel_approximation import RBFSampler
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge


class model_pilot:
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
        y1, y2, u1, u2 = self.get_lagged_matrix(y_lag, u_lag)
        X = np.column_stack([y1, y2, u1, u2])
        X = sm.add_constant(X)
        Y_true = np.asarray(self.Y)
        Y_true = Y_true[-len(X):]
        self.model_y1 = sm.OLS(Y_true[:, 0], X).fit()
        self.model_y2 = sm.OLS(Y_true[:, 1], X).fit()
        return self

    def fit_poly(self, y_lag, u_lag, poly_d=2):
        """

        :param y_lag:
        :param u_lag:
        :param poly_d:
        :return:
        """
        y1, y2, u1, u2 = self.get_lagged_matrix(y_lag, u_lag)
        X = np.column_stack([y1, y2, u1, u2])

        poly = PolynomialFeatures(degree=poly_d)
        X_poly = poly.fit_transform(X)
        X_poly = sm.add_constant(X_poly)  # // au tp
        Y_true = np.asarray(self.Y)
        Y_true = Y_true[-len(X_poly):]
        self.model_y1 = sm.OLS(Y_true[:, 0], X_poly).fit()
        self.model_y2 = sm.OLS(Y_true[:, 1], X_poly).fit()
        return self

    def fit_poly_ridge(self, y_lag, u_lag, poly_d=2,
                       lambda_ridge=1):  # on pourait tout à fait merge les deux mais par soucis de visibilité je les distingue (par pour la rbf - enfaitsi pcq c'est pas le meme format de return))
        """

        :param y_lag:
        :param u_lag:
        :param poly_d:
        :param lambda_ridge:
        :return:
        """
        y1, y2, u1, u2 = self.get_lagged_matrix(y_lag, u_lag)
        X = np.column_stack([y1, y2, u1, u2])

        poly = PolynomialFeatures(degree=poly_d)
        X_poly = poly.fit_transform(X)
        X_poly = sm.add_constant(X_poly)  # // au tp
        Y_true = np.asarray(self.Y)
        Y_true = Y_true[-len(X_poly):]

        model_poly_ridge_y1 = Ridge(alpha=lambda_ridge).fit(X_poly, Y_true[:, 0])
        model_poly_ridge_y2 = Ridge(alpha=lambda_ridge).fit(X_poly, Y_true[:, 1])
        return model_poly_ridge_y1, model_poly_ridge_y2

    def fit_rbf(self, y_lag, u_lag):
        """

        :param y_lag:
        :param u_lag:
        :return:
        """
        y1, y2, u1, u2 = self.get_lagged_matrix(y_lag, u_lag)
        X = np.column_stack([y1, y2, u1, u2])
        rbf = RBFSampler(gamma='scale')
        X_rbf = rbf.fit_transform(X)
        Y_true = np.asarray(self.Y)
        Y_true = Y_true[-len(X_rbf):]
        self.model_y1 = sm.OLS(Y_true[:, 0], X_rbf).fit()
        self.model_y2 = sm.OLS(Y_true[:, 1], X_rbf).fit()

        return self

    def fit_rbf_ridge(self, y_lag, u_lag, lambda_ridge=1):
        """

        :param y_lag:
        :param u_lag:
        :return:
        """
        y1, y2, u1, u2 = self.get_lagged_matrix(y_lag, u_lag)
        X = np.column_stack([y1, y2, u1, u2])
        rbf = RBFSampler(gamma='scale')
        X_rbf = rbf.fit_transform(X)
        Y_true = np.asarray(self.Y)
        Y_true = Y_true[-len(X_rbf):]
        model_rbf_ridge_y1 = Ridge(alpha=lambda_ridge).fit(X_rbf, Y_true[:, 0])
        model_rbf_ridge_y2 = Ridge(alpha=lambda_ridge).fit(X_rbf, Y_true[:, 1])

        return model_rbf_ridge_y1, model_rbf_ridge_y2

    def plot_residuals(self):
        """

        :return:
        """
        residuals_y1 = self.model_y1.resid
        residuals_y2 = self.model_y2.resid
        fitted_vals_y1 = self.model_y1.fittedvalues
        fitted_vals_y2 = self.model_y2.fittedvalues

        # for fun
        theta = np.linspace(0, 2 * np.pi, 200)
        cx1 = np.mean(fitted_vals_y1)
        cy1 = np.mean(residuals_y1)
        r1 = np.std(residuals_y1) * 2
        cx2 = np.mean(fitted_vals_y2)
        cy2 = np.mean(residuals_y2)
        r2 = np.std(residuals_y2) * 2

        fig, axes = plt.subplots(2, 2, figsize=(20, 20), sharex=True)

        # Output Y1
        axes[0, 0].scatter(fitted_vals_y1, residuals_y1, alpha=0.5)
        axes[0, 0].axhline(y=0, color='green', linestyle='--')
        axes[0, 0].axvline(x=0, color='green', linestyle='--')
        axes[0, 0].set_xlabel("Fitted Values for Y1")
        axes[0, 0].set_ylabel("Residuals for Y1")
        axes[0, 0].set_title("Residuals vs. Fitted for Y1")
        axes[0, 0].grid("on")
        axes[0, 0].plot(cx1 + r1 * np.cos(theta), cy1 + r1 * np.sin(theta), color="red",
                        label="Circle centered on residuals of Y1 mean with r=2*std")
        axes[0, 0].scatter(cx1, cy1, color="red")
        probplot(residuals_y1, dist="norm", plot=axes[1, 0])
        axes[0, 0].legend(loc="upper right")
        axes[1, 0].set_title("Q-Q plot for Y1")

        # Output Y2
        axes[0, 1].scatter(fitted_vals_y2, residuals_y2, alpha=0.5)
        axes[0, 1].axhline(y=0, color='green', linestyle='--')
        axes[0, 1].axvline(x=0, color='green', linestyle='--')
        axes[0, 1].set_xlabel("Fitted Values for Y2")
        axes[0, 1].set_ylabel("Residuals for Y2")
        axes[0, 1].set_title("Residuals vs. Fitted for Y2")
        axes[0, 1].grid("on")
        axes[0, 1].plot(cx2 + r2 * np.cos(theta), cy2 + r2 * np.sin(theta), color="red",
                        label="Circle centered on residuals of Y2 mean with r=2*std")
        axes[0, 1].scatter(cx2, cy2, color="red")
        axes[0, 1].legend(loc="upper right")
        probplot(residuals_y2, dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title("Q-Q plot for Y2")

        plt.show()

    def test(self):
        return None