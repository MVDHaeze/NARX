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
from Project.mimo.measures import get_mse, standardize, softsign


def get_lagged_matrix(Y_matrix, U_matrix, y_lag, u_lag, dt=0):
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
    max_lag = max(y_lag + dt, u_lag)  # 2 ou 3 par ex + premier instant tient compte mtn du délai

    rows = []
    for k in range(max_lag, n):
        row = {}
        for l in range(1, y_lag + 1):
            for i in range(y_s):
                row[f"Y{i}_minus{dt + l}"] = y[k - l - dt, i] if k - l - dt >= 0 else 0.0
        for m in range(1, u_lag + 1):
            for i in range(u_s):
                row[f"U{i}_minus{m}"] = u[k - m, i] if k - m >= 0 else 0.0
        rows.append(row)

    df = pd.DataFrame(rows)

    y_col = [f"Y{i}_minus{dt + l}" for i in range(y_s) for l in range(1, y_lag + 1)]
    u_col = [f"U{i}_minus{l}" for i in range(u_s) for l in range(1, u_lag + 1)] #pb vient d'ici

    df = df[y_col + u_col]
    y1 = df[y_col].iloc[:, :y_lag]
    y2 = df[y_col].iloc[:, y_lag:]
    u1 = df[u_col].iloc[:, :u_lag]
    u2 = df[u_col].iloc[:, u_lag:]

    return y1, y2, u1, u2

class model_pilot:
    def __init__(self):
        self.Y = None
        self.U = None
        self.y_lag = None
        self.u_lag = None
        self.dt = None
        self.model_y1 = None
        self.model_y2 = None
        self.model = None
        self.model_transform = None
        self.df = None
        self.alpha = None
        self.poly_d = None

    def fit_ols(self, Ytr, Utr, y_lag, u_lag, dt=0):
        """
        Fit an OLS regression model using training data.

        :param Ytr: training outputs
        :param Utr: training inputs
        :param y_lag: lag estimation for the output
        :param u_lag: lag estimation for the input
        :return: self with fitted OLS models
        """
        self.Y = Ytr
        self.U = Utr
        y1, y2, u1, u2 = get_lagged_matrix(Ytr, Utr, y_lag, u_lag, dt)
        X = np.column_stack([y1, y2, u1, u2])
        reg = LinearRegression() # obsolete?

        Y_true = np.asarray(Ytr)
        Y_true = Y_true[-len(X):]

        self.model_y1 = sm.OLS(Y_true[:, 0], X).fit()
        self.model_y2 = sm.OLS(Y_true[:, 1], X).fit()
        self.y_lag = y_lag
        self.u_lag = u_lag
        self.dt = dt
        self.model = "reg"
        self.model_transform = reg

        return self

    def fit_poly(self, Ytr, Utr, y_lag, u_lag, dt=0, poly_d=2):
        """

        :param y_lag:
        :param u_lag:
        :param poly_d:
        :return:
        """
        self.Y = Ytr
        self.U = Utr
        self.poly_d = poly_d
        y1, y2, u1, u2 = get_lagged_matrix(Ytr, Utr, y_lag, u_lag, dt)
        X = np.column_stack([y1, y2, u1, u2])

        poly = PolynomialFeatures(degree=poly_d)
        X_poly = poly.fit_transform(X)

        Y_true = np.asarray(Ytr)
        Y_true = Y_true[-len(X_poly):]

        self.model_y1 = sm.OLS(Y_true[:, 0], X_poly).fit()
        self.model_y2 = sm.OLS(Y_true[:, 1], X_poly).fit()
        self.Y = Ytr
        self.U = Utr
        self.y_lag = y_lag
        self.u_lag = u_lag
        self.dt = dt
        self.model = "poly"
        self.model_transform = poly
        return self

    def fit_poly_ridge(self, Ytr, Utr, y_lag, u_lag, dt=0, poly_d=2,
                       lambda_ridge=0):  # on pourait tout à fait merge les deux mais par soucis de visibilité je les distingue (par pour la rbf - enfaitsi pcq c'est pas le meme format de return))
        """

        :param y_lag:
        :param u_lag:
        :param poly_d:
        :param lambda_ridge:
        :return:
        """
        self.Y = Ytr
        self.U = Utr
        self.y_lag = y_lag
        self.u_lag = u_lag
        self.dt = dt
        self.alpha = lambda_ridge
        self.model = "poly_ridge"

        y1, y2, u1, u2 = get_lagged_matrix(Ytr, Utr, y_lag, u_lag, dt)
        X = np.column_stack([y1, y2, u1, u2])

        # Pas de biais car on l'ajoute manuellement après (sm.add_constant(X_poly) ou np.ones)
        poly = PolynomialFeatures(degree=poly_d, include_bias=False)
        X_poly = poly.fit_transform(X)
        # Même chose que sm.add_constant(X_poly) mais pour rester en numpy
        X_poly_mat = np.column_stack([np.ones(len(X_poly)), X_poly])

        Y_true = np.asarray(Ytr)
        Y_true = Y_true[-len(X_poly):]

        self.model_y1 = Ridge(alpha=lambda_ridge).fit(X_poly_mat, Y_true[:, 0])
        self.model_y2 = Ridge(alpha=lambda_ridge).fit(X_poly_mat, Y_true[:, 1])



        self.model_transform = poly
        return self

    def fit_random_forest(self, Ytr, Utr, y_lag, u_lag, dt=0,
                          n_estimators=100, random_state=42):
        self.Y = Ytr
        self.U = Utr
        y1, y2, u1, u2 = get_lagged_matrix(Ytr, Utr, y_lag, u_lag, dt)
        X = np.column_stack([y1, y2, u1, u2])

        Y_true = np.asarray(Ytr)
        Y_true = Y_true[-len(X):]

        rf = RandomForestRegressor(n_estimators=n_estimators,random_state=random_state)
        self.model_y1 = rf.fit(X, Y_true[:, 0])
        self.model_y2 = rf.fit(X, Y_true[:, 1])

        self.y_lag = y_lag
        self.u_lag = u_lag
        self.dt = dt
        self.model = "random_forest"
        self.model_transform = rf
        # self.model_transform = None  # pas de transformation des features

        return self

    def fit_rbf(self, Ytr, Utr, y_lag, u_lag, dt=0):
        """

        :param y_lag:
        :param u_lag:
        :return:
        """
        self.Y = Ytr
        self.U = Utr
        y1, y2, u1, u2 = get_lagged_matrix(Ytr, Utr, y_lag, u_lag, dt)
        X = np.column_stack([y1, y2, u1, u2])
        rbf = RBFSampler(gamma='scale')
        X_rbf = rbf.fit_transform(X)

        Y_true = np.asarray(Ytr)
        Y_true = Y_true[-len(X_rbf):]

        self.model_y1 = sm.OLS(Y_true[:, 0], X_rbf).fit()
        self.model_y2 = sm.OLS(Y_true[:, 1], X_rbf).fit()
        self.y_lag = y_lag
        self.u_lag = u_lag
        self.dt = dt
        self.model = "rbf"
        self.model_transform = rbf
        return self

    def plot_residuals(self):
        """

        :return:
        """
        if self.model == "random_forest":
            df = self.df
            residuals_y1=df["y1_true"]-df["y1_pred"]
            residuals_y2=df["y2_true"]-df["y2_pred"]
            fitted_vals_y1=df["y1_pred"]
            fitted_vals_y2=df["y2_pred"]
        else:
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

    def fit_spline(self, Ytr, Utr, y_lag, u_lag, dt=0, poly_d=2, n_knots=4):
        """

        :param Ytr:
        :param Utr:
        :param y_lag:
        :param u_lag:
        :return:
        """
        self.Y = Ytr
        self.U = Utr
        y1, y2, u1, u2 = get_lagged_matrix(Ytr, Utr, y_lag, u_lag, dt)
        X = np.column_stack([y1, y2, u1, u2])

        spline = SplineTransformer(degree=poly_d, n_knots=n_knots)
        X_spline = spline.fit_transform(X)
        Y_true = np.asarray(Ytr)
        Y_true = Y_true[-len(X_spline):]

        self.model_y1 = sm.OLS(Y_true[:, 0], X_spline).fit()
        self.model_y2 = sm.OLS(Y_true[:, 1], X_spline).fit()
        self.y_lag = y_lag
        self.u_lag = u_lag
        self.dt = dt
        self.model = "spline"
        self.model_transform = spline
        return self

    def predict_direct(self, Yts, Uts):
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
        dt = self.dt

        y1, y2, u1, u2 = get_lagged_matrix(Yts, Uts, y_lag, u_lag, dt)
        X = np.column_stack([y1, y2, u1, u2])

        # on fait des transformations dans tous les sens, pas top
        if self.model == "poly_ridge":
            X_transformed = self.model_transform.transform(X)
            X_transformed = np.column_stack([np.ones(len(X_transformed)), X_transformed])
        elif self.model in ("rbf", "spline", "poly"):
            X_transformed = self.model_transform.transform(X)
        else:
            X_transformed = X

        y_pred1 = self.model_y1.predict(X_transformed)
        y_pred2 = self.model_y2.predict(X_transformed)

        Y_true = np.asarray(Yts)
        Y_true = Y_true[-len(X_transformed):]
        df = pd.DataFrame({"y1_true": Y_true[:, 0], "y1_pred": y_pred1, "y2_true": Y_true[:, 1], "y2_pred": y_pred2})
        self.df = df

        return self

    def predict_multistep(self, Uts):
        u = np.asarray(Uts)
        if u.ndim == 1:  # for pilot 1 with single input
            u = u.reshape(-1, 1)

        n_obs, n_inputs = u.shape
        y_lag = self.y_lag
        u_lag = self.u_lag
        dt = self.dt

        y1_pred = np.zeros(n_obs)
        y2_pred = np.zeros(n_obs)

        max_lag = max(y_lag + dt, u_lag)

        for t in range(max_lag, n_obs - 1):
            simulated_values = []

            # Valeurs passées des sorties, ici donc ça devient nos prédictions
            for l in range(1, y_lag + 1):
                step = t - dt - l
                if step >= 0:
                    simulated_values.append(y1_pred[step])
                    simulated_values.append(y2_pred[step])

            for i in range(n_inputs):
                for m in range(1, u_lag + 1):
                    step = t - m
                    if step >= 0:
                        simulated_values.append(u[step, i])

            X = np.array(simulated_values).reshape(1, -1)

            if self.model == "poly_ridge":
                X_transformed = self.model_transform.transform(X)
                X_transformed = np.column_stack([np.ones(1), X_transformed])
            elif self.model in ("rbf", "spline","poly"):
                X_transformed = self.model_transform.transform(X)
            else:
                X_transformed = X

            # Prédiction du pas suivant
            y1_pred[t + 1] = self.model_y1.predict(X_transformed)[0]
            y2_pred[t + 1] = self.model_y2.predict(X_transformed)[0]

        df = pd.DataFrame({
            "y1_pred": y1_pred,
            "y2_pred": y2_pred
        })
        self.df = df
        return self

    def test_multistep(self, Yts):
        df = self.df
        Yts = np.asarray(Yts)
        df["y1_true"] = Yts[:, 0]
        df["y2_true"] = Yts[:, 1]
        self.df = df
        return self

    def results(self):
        pred_df = self.df
        y_true = pred_df[["y1_true", "y2_true"]].to_numpy()
        y_pred = pred_df[["y1_pred", "y2_pred"]].to_numpy()
        rmse,nmse = get_mse(y_true, y_pred)
        rmse_mean = np.mean(rmse)
        nmse_mean = np.mean(nmse)
        df = pd.DataFrame([{"rmse_y1": rmse[0],"rmse_y2": rmse[1],"rmse_mean": rmse_mean,"nmse_y1": nmse[0],"nmse_y2": nmse[1],"nmse_mean": nmse_mean}])
        return df, pred_df

# deprecated
    def evaluate_cv(self,Ytr, Utr, y_lag, u_lag, d=0,
                    model_name="poly_ridge"):

        # Construire la matrice de features complète
        y1, y2, u1, u2 = get_lagged_matrix(Ytr, Utr, y_lag, u_lag, dt=d)
        X = np.column_stack([y1, y2, u1, u2])
        Y = np.asarray(Ytr)[-len(X):]

        tscv = TimeSeriesSplit()
        results = []

        for train_idx, test_idx in tscv.split(X):
            X_tr, X_ts = X[train_idx], X[test_idx]
            Y_tr, Y_ts = Y[train_idx], Y[test_idx]

            if model_name == "poly":
                poly = PolynomialFeatures(degree=self.poly_d, include_bias=False)
                X_tr_poly = np.column_stack([np.ones(len(X_tr)),
                                             poly.fit_transform(X_tr)])
                X_ts_poly = np.column_stack([np.ones(len(X_ts)),
                                             poly.transform(X_ts)])
                m_y1 = sm.OLS(Y_tr[:, 0], X_tr_poly).fit()
                m_y2 = sm.OLS(Y_tr[:, 1], X_tr_poly).fit()
                #
                # m_y1 = Ridge(alpha=1.0, fit_intercept=False).fit(X_tr_poly, Y_tr[:, 0])
                # m_y2 = Ridge(alpha=1.0, fit_intercept=False).fit(X_tr_poly, Y_tr[:, 1])
                #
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

            nmse_y1 = np.mean((Y_ts[:, 0] - y_pred1) ** 2) / np.var(Y_ts[:, 0])
            nmse_y2 = np.mean((Y_ts[:, 1] - y_pred2) ** 2) / np.var(Y_ts[:, 1])
            results.append((nmse_y1 + nmse_y2) / 2)

        return np.mean(results), np.std(results)

    # Cross-validation
    def test_cv(self):
        Ytr = self.Y
        Utr = self.U
        y_lag = self.y_lag
        u_lag = self.u_lag
        dt = self.dt
        model = self.model

        # Construire la matrice de features complète
        y1, y2, u1, u2 = get_lagged_matrix(Ytr, Utr, y_lag, u_lag, dt=dt)
        X = np.column_stack([y1, y2, u1, u2])
        Y = np.asarray(Ytr)[-len(X):]

        tscv = TimeSeriesSplit()
        results = []

        for train_idx, test_idx in tscv.split(X):
            X_tr, X_ts = X[train_idx], X[test_idx]
            Y_tr, Y_ts = Y[train_idx], Y[test_idx]

            if model == "poly_ridge":
                alpha = self.alpha
                # Train
                X_tr = np.column_stack([np.ones(len(X_tr)), X_tr])
                X_tr = self.model_transform.fit_transform(X_tr)
                # Test
                X_ts = np.column_stack([np.ones(len(X_ts)), X_ts])
                X_ts = self.model_transform.transform(X_ts)


                cv_y1 = Ridge(alpha, fit_intercept=False).fit(X_tr, Y_tr[:, 0])
                cv_y2 = Ridge(alpha, fit_intercept=False).fit(X_tr, Y_tr[:, 1])

            elif model == "random_forest":
                cv_y1 = self.model_transform.fit(X_tr, Y_tr[:, 0]) #certes c'est pas une transformation
                cv_y2 = self.model_transform.fit(X_tr, Y_tr[:, 1])

            elif model in ("rbf", "spline", "poly"):
                # Train
                X_tr = self.model_transform.transform(X_tr)
                # Test
                X_ts = self.model_transform.transform(X_ts)
                cv_y1 = sm.OLS(Y_tr[:, 0], X_tr).fit()
                cv_y2 = sm.OLS(Y_tr[:, 0], X_tr).fit()
            else:
                X_tr = X_tr
                X_ts = X_ts
                cv_y1 = self.model_transform.fit(X_tr, Y_tr[:, 0])
                cv_y2 = self.model_transform.fit(X_ts, Y_ts[:, 1])

            y1_pred = cv_y1.predict(X_ts)
            y2_pred = cv_y2.predict(X_ts)
            nmse_y1 = np.mean((Y_ts[:, 0] - y1_pred) ** 2) / np.var(Y_ts[:, 0])
            nmse_y2 = np.mean((Y_ts[:, 1] - y2_pred) ** 2) / np.var(Y_ts[:, 1])
            results.append((nmse_y1 + nmse_y2) / 2)

        return np.mean(results), np.var(results)

# Adaptation de la methode pour le pipeline sklearn
def multistep_ahead_improved(Uts,y_lag,u_lag,dt,Ytr, model):
    Uts = np.asarray(Uts)
    Ytr = np.asarray(Ytr)
    n_obs = Uts.shape[0]
    n_outputs = Ytr.shape[1] if Ytr.ndim > 1 else 1
    predictions  = np.zeros((n_obs, n_outputs))
    # j'en ai trop marre, j'ai fait ca n'importe commun, je sais plus quoi est quoi list? int?
    y_lag = int(max(y_lag)) if hasattr(y_lag, '__iter__') else int(y_lag)
    u_lag = int(max(u_lag)) if hasattr(u_lag, '__iter__') else int(u_lag)
    max_lag = max(y_lag, u_lag) # trop de pb avec les float et des list partout :(

    recursive_y = np.array(Ytr[:max_lag])  # load historical data (dernieres observations importantes = celle en lags)
    recursive_u = np.array(Uts[:u_lag]) # decalage au départ

    for t in range(n_obs):
        y_lagged = recursive_y[-y_lag:,]  # va récupere les dernieres valeurs de Ytr
        u_lagged = recursive_u[-u_lag:,]  # decallage entre intut et output
        regressors = np.concatenate([y_lagged.reshape(-1),u_lagged.reshape(-1)])
        recursive_pred = model.predict(regressors.reshape(1,-1))[0]
        recursive_pred = softsign(recursive_pred) # solution de dernier recours
        np.append(recursive_y,recursive_pred)
        np.append(recursive_u,Uts[t])
        predictions[t] = recursive_pred

    return predictions


# Adaptation de la methode pour le pipeline sklearn
def multistep_ahead_nn(Uts,y_lag,u_lag,dt,Ytr, model):
    Uts = np.asarray(Uts)
    Ytr = np.asarray(Ytr)
    n_obs = Uts.shape[0]
    n_outputs = Ytr.shape[1] if Ytr.ndim > 1 else 1
    predictions  = np.zeros((n_obs, n_outputs))
    # j'en ai trop marre, j'ai fait ca n'importe commun, je sais plus quoi est quoi list? int?
    y_lag = int(max(y_lag)) if hasattr(y_lag, '__iter__') else int(y_lag)
    u_lag = int(max(u_lag)) if hasattr(u_lag, '__iter__') else int(u_lag)
    max_lag = max(y_lag, u_lag) # trop de pb avec les float et des list partout :(

    seq = Ytr.shape[1]
    recursive_y = Ytr[-1:, :, :]
    recursive_u = Uts[:1, :, :]


    for t in range(n_obs): # j'aurais jamais du faire ce gru, j'aurais du garder le mlp (tout ça pour une performance a peine meilleure)

        regressors = recursive_u[:, -seq:, :]  # (1, 20, 4)
        recursive_pred = model.predict(regressors)[0]  # (2,) — only y outputs
        recursive_pred = np.clip(recursive_pred, -5, 5)
        print(f"recursive_pred.shape: {recursive_pred.shape}")
        print(f"X_train_3D feature breakdown: y=columns ?, u=columns ?")
        # Build next timestep: predicted y + known u from test data
        next_u = Uts[t, -1, 2:].reshape(1, 1, -1)  # (1, 1, 2) — adjust column indices
        next_y = recursive_pred.reshape(1, 1, -1)  # (1, 1, 2)
        new_step = np.concatenate([next_y, next_u], axis=-1)  # (1, 1, 4)

        recursive_u = np.concatenate([recursive_u, new_step], axis=1)

        # y_lagged = recursive_y[:,-seq:,:]  # GRU (3d (x,y,z) y nous interresse
        # u_lagged = recursive_u[:,-seq:,:]
        # new_y = recursive_pred.reshape(1, 1, -1)  # (1, 1, 4)
        # recursive_y = np.concatenate([recursive_y, new_y], axis=1)
        # # y_lagged_2d = y_lagged.reshape(-1, y_lagged.shape[-1])
        # # u_lagged_2d = u_lagged.reshape(-1, u_lagged.shape[-1])
        # regressors = np.concatenate([y_lagged, u_lagged], axis=-1)
        # recursive_pred = model.predict(regressors)[0] #regressors.reshape(1, *regressors.shape)

        recursive_pred = softsign(recursive_pred) # solution de dernier recours
        np.append(recursive_y,recursive_pred)
        np.append(recursive_u,Uts[t])
        predictions[t] = recursive_pred

    return predictions