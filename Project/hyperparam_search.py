from statsmodels.tsa.stattools import acf, ccf, pacf, q_stat
import pandas as pd
import numpy as np
from scipy.signal import correlate, medfilt
import matplotlib.pyplot as plt


# Partial auto-correlation function for output
def lag_estimation(x):
    values = pacf(x)
    cut = 0.1
    lag_hat = sum(1 for v in values if v > cut)-1 #count first value above cut minus 1 to remove PACF with itself at lag 0
    # could have a proper value for cutoff based on value outside IC of Z?
    lag_range = [int(lag_hat-0.25*lag_hat),int(lag_hat+0.25*lag_hat)] #arbitraire et peu robuste si order >>
    return lag_hat, lag_range

# Cross-correlation function for the input y1/u and y2/u
# def delay_estimation(x,y):
#     delay_hat = ccf(y,x, fft=True)
#     df = pd.DataFrame(delay_hat)
#     delay_range = []
#     delay_hat = df[df>0.1].count() # ca veut pas dire grand chose, il faut probablement trouver le premier spike ou quoi + sur base du plot je sais pas quoi conclure?
#     delay_hat = 2 #placeholder
#     delay_range = [int(delay_hat-0.25*delay_hat),int(delay_hat+0.25*delay_hat)] #arbitraire et peu robuste si order >>
#     return delay_hat, delay_range


def delay_estimation(u,y, k = 5): # pas certains de ce que je fais
    n = len(u)
    u_f = medfilt(u,k)
    y_f = medfilt(y,k)
    x_var = correlate(u_f,u_f,'same')[int(n/2)]
    y_var = correlate(y_f,y_f,'same')[int(n/2)]
    cov = correlate(u_f, y_f, mode='same',method='fft')
    corr = cov / (np.sqrt(x_var) * np.sqrt(y_var))
    lin_span = np.linspace(-0.5*n,0.5*n,n)
    delay = lin_span[np.argmax(corr)]
    plt.plot(lin_span,corr)
    plt.axvline(delay,color='r')
    plt.show()
    return delay