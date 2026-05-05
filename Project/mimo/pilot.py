import numpy as np
import pandas as pd

from Project.mimo.measures import softsign


def get_narx1_data(var=1, split=0.8, n=1000):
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
    # White Noise
    wn1 = np.random.normal(0, np.sqrt(var), n)
    wn2 = np.random.normal(0, np.sqrt(var), n)
    # Single Input (à revoir)
    mu = 0
    sigma_u = 0.4
    u = np.random.normal(mu, sigma_u, n)  # need refinement, cf: exploration
    # Dual Output
    y1, y2 = np.zeros(n), np.zeros(n)  # pre-populate the arrays
    for t in range(max_lag, n - 1):
        y1[t + 1] = (0.5 * y2[t - 1]) + np.sin(y2[t]) + 0.3 * u[t - 1] + wn1[t + 1]
        y2[t + 1] = (0.5 * y1[t - 1]) + np.sin(y1[t]) + 0.2 * u[t] + wn2[t + 1]

    Y = np.column_stack([y1, y2])
    U = np.column_stack([u, u])  # ou bien [u,u]?
    cutoff_p = int(len(Y) * split)
    Ytr, Yts = Y[:cutoff_p], Y[
        cutoff_p:]  # Needed, cannot using train_test_split from sk due to the temporal nature of the data
    Utr, Uts = U[:cutoff_p], U[cutoff_p:]

    return Ytr, Yts, Utr, Uts


def get_narx2_data(var=1, split=0.8, n=1000, hurtlocker="softsign", atvalue=5):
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
    # White Noise
    wn1 = np.random.normal(0, np.sqrt(var), n)
    wn2 = np.random.normal(0, np.sqrt(var), n)
    # Dual Input
    mu1 = 0  # np.mean(Utr_1)
    sigma1 = 0.4  # np.var(Utr_1)
    mu2 = 0  # np.mean(Utr_2)
    sigma2 = 0.4  # np.var(Utr_2)
    u1, u2 = np.random.normal(mu1, sigma1, n), np.random.normal(mu2, sigma2,
                                                                n)  # need refinement, cf: exploration
    # Dual Output
    y1, y2 = np.zeros(n), np.zeros(n)  # pre-populate the arrays
    for t in range(lag, n - lag):  # to refactor
        # num_y1 = y1[t] * y1[t-1] * y1[t-2] * (y1[t-2] - 1) * u2[t-1] + u2[t]
        # den_y1 = 1 + y2[t - 1] ** 2 + y2[t - 2] ** 2  # run overflow, exploding value -> normalize denominator? -> softsign num
        # y1[t + 1] = num_y1 / den_y1 + wn1[t + 1]
        #
        # num_y2 = y2[t] * y2[t-1] * y2[t-2] * (y2[t-2] - 1) * u1[t-1] + u1[t]
        # den_y2 = 1 + y1[t - 1] ** 2 + y1[t - 2] ** 2
        # y2[t + 1] = num_y2 / den_y2 + wn2[t + 1]

        num_y1_l = [y1[t], y1[t - 1], y1[t - 2], y1[t - 2] - 1, u2[t - 1]]
        num_y1 = (np.prod(num_y1_l) + u2[t])
        den_y1 = 1 + y2[t - 1] ** 2 + y2[
            t - 2] ** 2  # run overflow, exploding value -> normalize denominator? -> softsign num -> no pacf -> mix with hard clip

        num_y2_l = [y2[t], y2[t - 1], y2[t - 2], y2[t - 2] - 1, u1[t - 1]]
        num_y2 = (np.prod(num_y2_l) + u1[t])
        den_y2 = 1 + y1[t - 1] ** 2 + y1[t - 2] ** 2

        if hurtlocker == "hardclip":  # non dérivable lorsque c'est clip, cf: méthode de regression et le pb avec les histogrammes
            y1[t + 1] = np.clip((num_y1 / den_y1 + wn1[t + 1]), -atvalue, atvalue)
            y2[t + 1] = np.clip((num_y2 / den_y2 + wn2[t + 1]), -atvalue, atvalue)

        if hurtlocker == "softclip":  # bien mais ca atténue juste les angles
            y1[t + 1] = atvalue * np.tanh((num_y1 / den_y1 + wn1[t + 1]) / atvalue)
            y2[t + 1] = atvalue * np.tanh((num_y2 / den_y2 + wn2[t + 1]) / atvalue)

        if hurtlocker == "softsign":  # mieux plus de range dans les valeurs extremes
            y1[t + 1] = softsign(num_y1 / den_y1 + wn1[t + 1])
            y2[t + 1] = softsign(num_y2 / den_y2 + wn2[t + 1])

    Y = np.column_stack([y1, y2])
    U = np.column_stack([u1, u2])
    cutoff_p = int(len(Y) * split)
    Ytr, Yts = Y[:cutoff_p], Y[
        cutoff_p:]  # Needed, cannot using train_test_split from sk due to the temporal nature of the data
    Utr, Uts = U[:cutoff_p], U[cutoff_p:]

    return Ytr, Yts, Utr, Uts
