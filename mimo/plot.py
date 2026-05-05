from itertools import product
import pandas as pd
from Project.mimo.model import *


def poly_aic_bar(Par, Ytr, Utr):
    na = Par.head()["na"]
    nb = Par.head()["nb"]
    d = Par.head()["d"]
    poly_d = list(range(4))
    rows = []
    for na, nb, d, poly_d in product(na, nb, d, poly_d):
        model = model_pilot().fit_poly(Ytr, Utr, y_lag=na, u_lag=nb, poly_d=poly_d, dt=d)
        rows.append({"y_lag": na, "u_lag": nb, "delay": d, "poly": poly_d, "y1_aic": model.model_y1.aic,
                     "y2_aic": model.model_y2.aic})
    df = pd.DataFrame(rows).drop_duplicates(["y_lag", "u_lag", "poly", "delay"])
    df["mean_aic"] = df[["y1_aic", "y2_aic"]].mean(axis=1)
    df = df.sort_values("mean_aic").reset_index(drop=True)

    labels = df[["y_lag", "u_lag", "poly", "delay"]].astype(str).agg(",".join, axis=1)
    plt.barh(labels, df["mean_aic"])
    plt.xlim([min(df["mean_aic"]), max(df["mean_aic"])])
    plt.gca().invert_yaxis()
    plt.xticks(rotation=90)
    plt.ylabel("Mean AIC")
    plt.tight_layout()
    plt.show()


def plot_simulation(Ytr, Yts, Yhat_test, Yhat_train):
    # Plot Simulation
    ts_y = np.concatenate([Ytr, Yts], axis=0)
    lin_y = np.arange(len(ts_y))
    boundary = len(Ytr)
    PolyReg = np.concatenate([Yhat_train, Yhat_test], axis=0)

    fig, axes = plt.subplots(2, 1, figsize=(20, 7), sharex=True)

    axes[0].plot(lin_y[boundary:], ts_y[boundary:, 0], color="lightblue", label="y1 (test)")
    axes[0].plot(lin_y[:boundary], ts_y[:boundary, 0], color="steelblue", label="y1 (test)")
    axes[0].plot(lin_y[boundary:], PolyReg[boundary:, 0], color="purple", linestyle="-", label="Yhat 1")
    axes[0].plot(lin_y[:boundary], PolyReg[:boundary, 0], color="violet", linestyle="-", label="Pilot 1 y1 fit")
    axes[0].set_ylabel("y1")
    axes[0].legend()
    axes[0].grid("on")

    axes[1].plot(lin_y[boundary:], ts_y[boundary:, 1], color="lightblue", label="y2 (test)")
    axes[1].plot(lin_y[:boundary], ts_y[:boundary, 1], color="steelblue", label="y1 (test)")
    axes[1].plot(lin_y[boundary:], PolyReg[boundary:, 1], color="purple", linestyle="-", label="Yhat 2")
    axes[1].plot(lin_y[:boundary], PolyReg[:boundary, 1], color="violet", linestyle="-", label="Pilot 1 y2 fit")
    axes[1].set_ylabel("y2")
    axes[1].set_xlabel("Time step t")
    axes[1].legend()
    axes[1].grid("on")

    fig.suptitle("NARX1 — Training set", fontsize=13)
    plt.tight_layout()
    plt.show()
