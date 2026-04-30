from itertools import product
import pandas as pd
from Project.mimo.model import *

def poly_aic_bar(Par,Ytr,Utr):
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