import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from scipy.stats import probplot
from sklearn.kernel_approximation import RBFSampler
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer
from sklearn.linear_model import Ridge
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit



class model_pilot:
    def __init__(self):
        self.Y = None
        self.U = None
        self.y_lag = None
        self.u_lag = None
        self.model_y1 = None
        self.model_y2 = None
        self.model = None
        self.model_transform = None
        self.df = None

    def get_lagged_matrix(self, Y_matrix, U_matrix, y_lag, u_lag):
        """
        Generate a regressors matrix based on specified output lags and input lags

        :param y_lag: chosen output lag
        :param u_lag: chosen input lag

        :return: 4 df ( 2 for the output and 2 for input lagged datapoints)
        """
        y = np.asarray(Y_matrix)
        u = np.asarray(U_matrix)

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
    
    def get_lagged_matrix2(self, Y_matrix, U_matrix, y_lag, u_lag, d=0):
    
        y = np.asarray(Y_matrix)
        u = np.asarray(U_matrix)
    
        y_n, y_s = y.shape
        u_n, u_s = u.shape
        n = len(y)
        max_lag = max(y_lag + d, u_lag)
        # Premier instant tient compte mtn du délai
    
        rows = []
        for k in range(max_lag, n):
            row = {}
    
            # Sorties décalées de d pas (y(k-d-1), y(k-d-2), ..., y(k-d-y_lag))
            for l in range(1, y_lag + 1):
                for i in range(y_s):
                    idx = k - d - l
                    row[f"Y{i}_minus{d+l}"] = y[idx, i] if idx >= 0 else 0.0
    
            for m in range(1, u_lag + 1):
                for i in range(u_s):
                    idx = k - m
                    row[f"U{i}_minus{m}"] = u[idx, i] if idx >= 0 else 0.0
    
            rows.append(row)
    
        df = pd.DataFrame(rows)
    
        y_col = [f"Y{i}_minus{d+l}" for i in range(y_s) for l in range(1, y_lag + 1)]
        u_col = [f"U{i}_minus{m}"   for i in range(u_s) for m in range(1, u_lag + 1)]
    
        df   = df[y_col + u_col]
        y1   = df[y_col].iloc[:, :y_lag]
        y2   = df[y_col].iloc[:, y_lag:]
        u1   = df[u_col].iloc[:, :u_lag]
        u2   = df[u_col].iloc[:, u_lag:]
    
        return y1, y2, u1, u2

    def fit_ols(self, Ytr, Utr, y_lag, u_lag):
        """
        Fit an OLS regression model using training data.

        :param Ytr: training outputs
        :param Utr: training inputs
        :param y_lag: lag estimation for the output
        :param u_lag: lag estimation for the input
        :return: self with fitted OLS models
        """
        y1, y2, u1, u2 = self.get_lagged_matrix(Ytr, Utr, y_lag, u_lag)
        X = np.column_stack([y1, y2, u1, u2])
        reg = LinearRegression()

        Y_true = np.asarray(Ytr)
        Y_true = Y_true[-len(X):]

        self.model_y1 = sm.OLS(Y_true[:, 0], X).fit()
        self.model_y2 = sm.OLS(Y_true[:, 1], X).fit()
        self.y_lag = y_lag
        self.u_lag = u_lag
        self.model = "reg"
        self.model_transform = reg

        return self

    def fit_poly(self, Ytr, Utr, y_lag, u_lag, poly_d=2):
        """

        :param y_lag:
        :param u_lag:
        :param poly_d:
        :return:
        """
        y1, y2, u1, u2 = self.get_lagged_matrix(Ytr, Utr, y_lag, u_lag)
        X = np.column_stack([y1, y2, u1, u2])

        poly = PolynomialFeatures(degree=poly_d)
        X_poly = poly.fit_transform(X)

        Y_true = np.asarray(Ytr)
        Y_true = Y_true[-len(X_poly):]

        self.model_y1 = sm.OLS(Y_true[:, 0], X_poly).fit()
        self.model_y2 = sm.OLS(Y_true[:, 1], X_poly).fit()
        self.y_lag = y_lag
        self.u_lag = u_lag
        self.model = "poly"
        self.model_transform = poly
        return self

    def fit_poly_ridge(self, Ytr, Utr, y_lag, u_lag, poly_d=2,
                       lambda_ridge=1):  # on pourait tout à fait merge les deux mais par soucis de visibilité je les distingue (par pour la rbf - enfaitsi pcq c'est pas le meme format de return))
        """

        :param y_lag:
        :param u_lag:
        :param poly_d:
        :param lambda_ridge:
        :return:
        """
        y1, y2, u1, u2 = self.get_lagged_matrix(Ytr, Utr, y_lag, u_lag)
        X = np.column_stack([y1, y2, u1, u2])

        poly = PolynomialFeatures(degree=poly_d)
        X_poly = poly.fit_transform(X)
        Y_true = np.asarray(Ytr)
        Y_true = Y_true[-len(X_poly):]

        self.model_y1 = Ridge(alpha=lambda_ridge).fit(X_poly, Y_true[:, 0])
        self.model_y2 = Ridge(alpha=lambda_ridge).fit(X_poly, Y_true[:, 1])
        self.y_lag = y_lag
        self.u_lag = u_lag
        self.model = "poly"
        self.model_transform = poly
        return self

    #Rajout du delay en param
    def fit_poly_ridge2(self, Ytr, Utr, y_lag, u_lag, d=0, poly_d=2, lambda_ridge=1.0):

        y1, y2, u1, u2 = self.get_lagged_matrix2(Ytr, Utr, y_lag, u_lag, d=d)
        X = np.column_stack([y1, y2, u1, u2])

        Y_true = np.asarray(Ytr)
        Y_true = Y_true[-len(X):]

        # Pas de biais car on l'ajoute manuellement après (sm.add_constant(X_poly) ou np.ones)
        poly = PolynomialFeatures(degree=poly_d, include_bias=False)
        X_poly = poly.fit_transform(X)

        # Même chose que sm.add_constant(X_poly) mais pour rester en numpy
        X_poly_mat = np.column_stack([np.ones(len(X_poly)), X_poly])

        # Ridge avec fit_intercept=False car on a déjà la colonne de 1 ci-dessus
        self.model_y1 = Ridge(alpha=lambda_ridge, fit_intercept=False).fit(X_poly_mat, Y_true[:, 0])
        self.model_y2 = Ridge(alpha=lambda_ridge, fit_intercept=False).fit(X_poly_mat, Y_true[:, 1])

        self.y_lag = y_lag
        self.u_lag = u_lag
        self.d = d
        self.model = "poly_ridge"
        self.model_transform = poly

        return self

    def fit_random_forest(self, Ytr, Utr, y_lag, u_lag, d=0, 
                      n_estimators=100, max_depth=None, random_state=42):
        
        y1, y2, u1, u2 = self.get_lagged_matrix2(Ytr, Utr, y_lag, u_lag, d=d)
        X = np.column_stack([y1, y2, u1, u2])

        Y_true = np.asarray(Ytr)
        Y_true = Y_true[-len(X):]

        # Deux modèles séparés — un pour f1, un pour f2
        self.model_y1 = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state
        ).fit(X, Y_true[:, 0])

        self.model_y2 = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state
        ).fit(X, Y_true[:, 1])

        self.y_lag = y_lag
        self.u_lag = u_lag
        self.d = d
        self.model = "random_forest"
        self.model_transform = None  # pas de transformation des features

        return self

    def fit_rbf(self, Ytr, Utr, y_lag, u_lag):
        """

        :param y_lag:
        :param u_lag:
        :return:
        """
        y1, y2, u1, u2 = self.get_lagged_matrix(Ytr, Utr, y_lag, u_lag)
        X = np.column_stack([y1, y2, u1, u2])
        rbf = RBFSampler(gamma='scale')
        X_rbf = rbf.fit_transform(X)

        Y_true = np.asarray(Ytr)
        Y_true = Y_true[-len(X_rbf):]

        self.model_y1 = sm.OLS(Y_true[:, 0], X_rbf).fit()
        self.model_y2 = sm.OLS(Y_true[:, 1], X_rbf).fit()
        self.y_lag = y_lag
        self.u_lag = u_lag
        self.model = "rbf"
        self.model_transform = rbf
        return self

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

    def fit_spline(self, Ytr, Utr, y_lag, u_lag, poly_d=2, n_knots=4):
        """

        :param Ytr:
        :param Utr:
        :param y_lag:
        :param u_lag:
        :return:
        """
        y1, y2, u1, u2 = self.get_lagged_matrix(Ytr, Utr, y_lag, u_lag)
        X = np.column_stack([y1, y2, u1, u2])

        spline = SplineTransformer(degree=poly_d, n_knots=n_knots)
        X_spline = spline.fit_transform(X)
        Y_true = np.asarray(Ytr)
        Y_true = Y_true[-len(X_spline):]

        self.model_y1 = sm.OLS(Y_true[:, 0], X_spline).fit()
        self.model_y2 = sm.OLS(Y_true[:, 1], X_spline).fit()
        self.y_lag = y_lag
        self.u_lag = u_lag
        self.model = "spline"
        self.model_transform = spline
        return self

    def test_fit(self, Yts, Uts):
        """
        Test the fitted model using test data.

        :param Yts: test outputs
        :param Uts: test inputs
        :param y_lag: optional output lag to use for testing
        :param u_lag: optional input lag to use for testing
        :return: DataFrame with true and predicted outputs
        """

        y_lag = self.y_lag
        u_lag = self.u_lag

        y1, y2, u1, u2 = self.get_lagged_matrix(Yts, Uts, y_lag, u_lag)
        X = np.column_stack([y1, y2, u1, u2])
        if self.model == "reg":
            X = X  # y a une manière moins étrange de changer ca? xD
        else:
            X = self.model_transform.transform(X)
        y_pred1 = self.model_y1.predict(X)
        y_pred2 = self.model_y2.predict(X)

        Y_true = np.asarray(Yts)
        Y_true = Y_true[-len(X):]
        df = pd.DataFrame({"y1_true": Y_true[:, 0], "y1_pred": y_pred1, "y2_true": Y_true[:, 1], "y2_pred": y_pred2})
        self.df = df

        return self
    
    def test_fit2(self, Yts, Uts):

        y1, y2, u1, u2 = self.get_lagged_matrix2(
            Yts, Uts, self.y_lag, self.u_lag, d=self.d
        )
        X = np.column_stack([y1, y2, u1, u2])

        if self.model == "poly_ridge":
            X_transformed = self.model_transform.transform(X)
            X_transformed = np.column_stack([np.ones(len(X_transformed)), X_transformed])
        elif self.model == "random_forest":
            X_transformed = X
        elif self.model in ("rbf", "spline"):
            X_transformed = self.model_transform.transform(X)
            X_transformed = sm.add_constant(X_transformed)
        else:
            X_transformed = sm.add_constant(X)

        y_pred1 = self.model_y1.predict(X_transformed)
        y_pred2 = self.model_y2.predict(X_transformed)

        Y_true = np.asarray(Yts)
        Y_true = Y_true[-len(X_transformed):]

        self.df = pd.DataFrame({
            "y1_true": Y_true[:, 0],
            "y1_pred": y_pred1,
            "y2_true": Y_true[:, 1],
            "y2_pred": y_pred2
        })

        return self.df

    def predict_multistep(self, Uts):
        u = np.asarray(Uts)
        if u.ndim == 1:
            u = u.reshape(-1, 1)

        N        = len(u)
        n_inputs = u.shape[1]
        y_lag    = self.y_lag
        u_lag    = self.u_lag
        d        = self.d

        y1_pred = np.zeros(N)
        y2_pred = np.zeros(N)

        t_min = max(y_lag + d, u_lag)

        for t in range(t_min, N - 1):
            features = []

            # Valeurs passées des sorties, ici donc ça devient nos prédictions
            for l in range(1, y_lag + 1):
                idx = t - d - l
                features.append(y1_pred[idx] if idx >= 0 else 0.0)
            for l in range(1, y_lag + 1):
                idx = t - d - l
                features.append(y2_pred[idx] if idx >= 0 else 0.0)

            for i in range(n_inputs):
                for m in range(1, u_lag + 1):
                    idx = t - m
                    features.append(u[idx, i] if idx >= 0 else 0.0)

            x = np.array(features).reshape(1, -1)

            if self.model == "poly_ridge":
                x_transformed = self.model_transform.transform(x)
                x_transformed = np.column_stack([np.ones(1), x_transformed])
            elif self.model == "random_forest":
                x_transformed = x
            elif self.model in ("rbf", "spline"):
                x_transformed = self.model_transform.transform(x)
                x_transformed = sm.add_constant(x_transformed)
            else:
                x_transformed = sm.add_constant(x)

            # Prédiction du pas suivant
            y1_pred[t + 1] = self.model_y1.predict(x_transformed)[0]
            y2_pred[t + 1] = self.model_y2.predict(x_transformed)[0]

        self.df = pd.DataFrame({
            "y1_pred": y1_pred,
            "y2_pred": y2_pred
        })

        return self.df

    def result(self):
        df = self.df
        y_true = df[["y1_true", "y2_true"]].to_numpy()
        y_pred = df[["y1_pred", "y2_pred"]].to_numpy()
        mse = np.mean((y_true - y_pred) ** 2, axis=0)
        rmse = np.sqrt(mse)
        var = np.var(y_true, axis=0)
        nmse = mse / var
        df = pd.DataFrame([{
            "mse_y1": mse[0],
            "mse_y2": mse[1],
            "rmse_y1": rmse[0],
            "rmse_y2": rmse[1],
            "nmse_y1": nmse[0],
            "nmse_y2": nmse[1],
            "mse_avg": np.mean(mse),
            "rmse_avg": np.mean(rmse),
            "nmse_avg": np.mean(nmse)}])
        return df

    def simulate(self, Yts, Uts):
        y_lag = self.y_lag
        u_lag = self.u_lag
        Uts = np.asarray(Uts)
        Yts = np.asarray(Yts)
        max_lag = max(y_lag, u_lag)
        u_n, u_s = Uts.shape
        y_n, y_s = Yts.shape
        # like in generate_pilot, pre_populate arrays
        y_pred1 = np.zeros(u_n)
        y_pred2 = np.zeros(u_n)

        for t in range(u_n):  # on loop sur les 200 obs dont on a les variables d'input
            y_hat = []
            u_hat = []

            for l in range(1,
                           y_lag + 1):  # pour les variables d'output, on doit chaque fois predire les valeurs "en avance" (sorte de mirroir predictif des lags)
                y_hat.append(y_pred1[t - l]) if t - l >= 0 else y_hat.append(y_pred1[0])
                y_hat.append(y_pred2[t - l]) if t - l >= 0 else y_hat.append(y_pred2[
                                                                                 0])  # gestion un peu brutla du range -1 (+est-ce qu'on doit aller recuperer la derniere valeur?
            for l in range(1, u_lag + 1):
                u_hat.extend(Uts[t - l]) if t - l >= 0 else u_hat.extend(Uts[0])

            M = np.array(y_hat + u_hat).reshape(1, -1)
            # reuse of test_fit
            if self.model == "reg":
                M = M
            else:
                M = self.model_transform.transform(M)
            y_pred1[t] = self.model_y1.predict(M)
            y_pred2[t] = self.model_y2.predict(M)

        Y_true = np.asarray(Yts)
        df = pd.DataFrame({"y1_true": Y_true[:, 0], "y1_pred": y_pred1, "y2_true": Y_true[:, 1], "y2_pred": y_pred2})
        self.df = df

        return self
    
    #Cross-validation
    def evaluate_cv(self, Ytr, Utr, y_lag, u_lag, d=0,
                model_name="poly_ridge", n_splits=5):
        
        # Construire la matrice de features complète
        y1, y2, u1, u2 = self.get_lagged_matrix2(Ytr, Utr, y_lag, u_lag, d=d)
        X = np.column_stack([y1, y2, u1, u2])
        Y = np.asarray(Ytr)[-len(X):]

        tscv        = TimeSeriesSplit(n_splits=n_splits)
        nmse_scores = []

        for train_idx, test_idx in tscv.split(X):
            X_tr, X_ts = X[train_idx], X[test_idx]
            Y_tr, Y_ts = Y[train_idx], Y[test_idx]

            if model_name == "poly_ridge":
                poly      = PolynomialFeatures(degree=2, include_bias=False)
                X_tr_poly = np.column_stack([np.ones(len(X_tr)), 
                                            poly.fit_transform(X_tr)])
                X_ts_poly = np.column_stack([np.ones(len(X_ts)), 
                                            poly.transform(X_ts)])
                m_y1 = Ridge(alpha=1.0, fit_intercept=False).fit(X_tr_poly, Y_tr[:, 0])
                m_y2 = Ridge(alpha=1.0, fit_intercept=False).fit(X_tr_poly, Y_tr[:, 1])
                y_pred1 = m_y1.predict(X_ts_poly)
                y_pred2 = m_y2.predict(X_ts_poly)

            elif model_name == "random_forest":
                m_y1 = RandomForestRegressor(n_estimators=100, 
                                            random_state=42).fit(X_tr, Y_tr[:, 0])
                m_y2 = RandomForestRegressor(n_estimators=100, 
                                            random_state=42).fit(X_tr, Y_tr[:, 1])
                y_pred1 = m_y1.predict(X_ts)
                y_pred2 = m_y2.predict(X_ts)
            
            else:
                raise ValueError("model_name must be 'poly_ridge' or 'random_forest'")
            
            nmse_y1 = np.mean((Y_ts[:, 0] - y_pred1)**2) / np.var(Y_ts[:, 0])
            nmse_y2 = np.mean((Y_ts[:, 1] - y_pred2)**2) / np.var(Y_ts[:, 1])
            nmse_scores.append((nmse_y1 + nmse_y2) / 2)

        return np.mean(nmse_scores), np.std(nmse_scores)
