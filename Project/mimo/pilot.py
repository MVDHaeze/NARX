import numpy as np
import pandas as pd

def get_narx1_data(var=1, split=0.8):
    """
    Generate data for the first NARX Pilot, specifying the variance for the white noise and the split between train/test data

    :param var: variance of the white noise
    :param split: percentage of data to be used for training

    :return: 4 dataframes (Output train, output test, input train, input test)
    """
    if split < 0 or split > 1:
        raise ValueError("split should be between 0 and 1")
    if var < 0:
        raise ValueError("var should be larger than 0")
    max_lag = 2
    n = 1000
    # White Noise
    wn1 = np.random.normal(0, np.sqrt(var), n)
    wn2 = np.random.normal(0, np.sqrt(var), n)
    # Single Input (à revoir)
    mu = 0
    sigma_u = 0.4
    u = np.random.normal(mu, sigma_u, n)  # need refinement, cf: exploration

    u = np.random.uniform(-1, 1, n) #peut être mieux pour être cohérent avec narx2

    # Dual Output
    y1, y2 = np.zeros(n), np.zeros(n)  # pre-populate the arrays
    for t in range(max_lag, n - 1):
        y1[t + 1] = (0.5 * y2[t - 1]) + np.sin(y2[t]) + 0.3 * u[t - 1] + wn1[t + 1]
        y2[t + 1] = (0.5 * y1[t - 1]) + np.sin(y1[t]) + 0.2 * u[t] + wn2[t + 1]

    Y = list(zip(y1, y2))
    cutoff_p = int(len(Y) * split)
    df_Y = pd.DataFrame(Y)
    df_U = pd.DataFrame(u)
    Ytr, Yts = df_Y.loc[:cutoff_p], df_Y.loc[
        cutoff_p:]  # Needed, cannot using train_test_split from sk due to the temporal nature of the data
    Utr, Uts = df_U.loc[:cutoff_p], df_U.loc[cutoff_p:]

    return Ytr, Yts, Utr, Uts


def softsign_transform(x):
    """
    Rescale data point between [-1, 1] using a softsign transformation.

    :param x: array to transform
    :return: transformed array
    """
    return x / (1 + abs(x))


def get_narx2_data(var=1, split=0.8):
    """
    Generate data for the second NARX Pilot, specifying the variance for the white noise and the split between train/test data

    :param var: variance of the white noise
    :param split: percentage of data to be used for training

    :return: 4 dataframes (Output train, output test, input train, input test)
    """

    if split < 0 or split > 1:
        raise ValueError("split should be between 0 and 1")
    if var < 0:
        raise ValueError("var should be larger than 0")
    lag = 2
    n = 1000
    # White Noise
    wn1 = np.random.normal(0, np.sqrt(var), n)
    wn2 = np.random.normal(0, np.sqrt(var), n)
    # Dual Input
    mu1 = 0  # np.mean(Utr_1)
    sigma1 = 0.4  # np.var(Utr_1)
    mu2 = 0  # np.mean(Utr_2)
    sigma2 = 0.4  # np.var(Utr_2)
    u1, u2 = np.random.normal(mu1, sigma1, n + lag), np.random.normal(mu2, sigma2,
                                                                      n + lag)  # need refinement, cf: exploration
    
    #Explose à cause de loi normale ?? :
    u1, u2 = np.random.uniform(-1, 1, n + lag), np.random.uniform(-1, 1, n + lag)
    #J'ai testé, on a même chose si je mets uniform + enlève soft sign !
    #Mais à toi de voir si tu veux changer ou pas

    # Dual Output
    y1, y2 = np.zeros(n + lag), np.zeros(n + lag)  # pre-populate the arrays
    for t in range(lag, n - lag):  # to refactor
        num_y1_lX = [y1[t], y1[t - 1], y1[t - 2], y1[t - 2] - 1, u2[t - 1]]
        num_y1_l = list(map(lambda x: softsign_transform(x), num_y1_l))
        num_y1 = (np.prod(num_y1_l) + u2[t])
        den_y1 = 1 + y2[t - 1] ** 2 + y2[
            t - 2] ** 2  # run overflow, exploding value -> normalize denominator? -> softsign num
        y1[t + 1] = num_y1_lX / den_y1 + wn1[t + 1]

        num_y2_lX = [y2[t], y2[t - 1], y2[t - 2], y2[t - 2] - 1, u1[t - 1]]
        num_y2_l = list(map(lambda x: softsign_transform(x), num_y2_l))
        num_y2 = (np.prod(num_y2_l) + u1[t])
        den_y2 = 1 + y1[t - 1] ** 2 + y1[t - 2] ** 2
        y2[t + 1] = num_y2_lX / den_y2 + wn2[t + 1]

    Y = list(zip(y1, y2))
    U = list(zip(u1, u2))
    cutoff_p = len(Y) * split
    df_Y = pd.DataFrame(Y)
    df_U = pd.DataFrame(U)
    Ytr, Yts = df_Y.loc[:cutoff_p], df_Y.loc[
        cutoff_p:]  # Needed, cannot using train_test_spli from sk due to the temporal nature of the data
    Utr, Uts = df_U.loc[:cutoff_p], df_U.loc[cutoff_p:]
    return Ytr, Yts, Utr, Uts