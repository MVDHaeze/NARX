import numpy as np
import matplotlib.pyplot as plt

def simulate_narx1(N, noise_variance=0.01, u=None) :
    sigma = np.sqrt(noise_variance)
    
    if u is None:
        u = np.random.uniform(-1, 1, N) #signal d'entrée du système NARX, par défaut un WN unif entre -1 et 1 
    u[0] = 0
    y1 = np.zeros(N)
    y2 = np.zeros(N) #y1(0)=y2(0)=u(0)=0 and that all previous values are zero,too
    w1 = np.random.normal(0, sigma, N)
    w2 = np.random.normal(0, sigma, N)

    for t in range(0, N - 1):
        y2_tm1 = y2[t-1] if t >= 1 else 0.0  #all previous values are zero,too
        y1_tm1 = y1[t-1] if t >= 1 else 0.0 
        u_tm1  = u[t-1]  if t >= 1 else 0.0  #all previous values are zero,too
        y1[t+1] = 0.5 * y2_tm1 + np.sin(y2[t]) + 0.3 * u_tm1 + w1[t+1]
        y2[t+1] = 0.5 * y1_tm1 + np.sin(y1[t]) + 0.2 * u[t]  + w2[t+1]

    Y = np.column_stack([y1, y2])
    return u, Y


def simulate_narx2(N, noise_variance=0.01, U=None):
    sigma = np.sqrt(noise_variance)

    if U is None:
        U = np.random.uniform(-1, 1, (N, 2))
    U[0, 0] = 0.0  
    U[0, 1] = 0.0 
    u1 = U[:, 0]
    u2 = U[:, 1]
    y1 = np.zeros(N)
    y2 = np.zeros(N)
    w1 = np.random.normal(0, sigma, N)
    w2 = np.random.normal(0, sigma, N)

    for t in range(2, N - 1):
        y1_tm1 = y1[t-1] if t >= 1 else 0.0  
        y1_tm2 = y1[t-2] if t >= 2 else 0.0  
        y2_tm1 = y2[t-1] if t >= 1 else 0.0  
        y2_tm2 = y2[t-2] if t >= 2 else 0.0 
        u1_tm1 = u1[t-1] if t >= 1 else 0.0 
        u2_tm1 = u2[t-1] if t >= 1 else 0.0

        denom1 = 1 + y2[t-1]**2 + y2[t-2]**2
        denom2 = 1 + y1[t-1]**2 + y1[t-2]**2
 
        y1[t+1] = (y1[t] * y1_tm1 * y1_tm2 * (y1_tm2 - 1) * u2_tm1 + u2[t]) / denom1 + w1[t+1]
        y2[t+1] = (y2[t] * y2_tm1 * y2_tm2 * (y2_tm2 - 1) * u1_tm1 + u1[t]) / denom2 + w2[t+1]
 
    Y = np.column_stack([y1, y2])
    return U, Y

def generate_dataset(narx_id, N_train, N_test, noise_variance=0.01):
    assert narx_id in (1, 2) #car on doit choisir NARX1 ou 2 obligatoirement
    simulate  = simulate_narx1 if narx_id == 1 else simulate_narx2

    Utr, Ytr = simulate(N_train, noise_variance=noise_variance)
    Uts, Yts = simulate(N_test,  noise_variance=noise_variance)
 
    return Utr, Ytr, Uts, Yts