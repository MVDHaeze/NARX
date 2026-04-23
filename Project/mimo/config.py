import matplotlib.pyplot as plt
import numpy as np
from statsmodels.graphics.tsaplots import plot_pacf

np.random.seed(42)

plt.rcParams['figure.figsize'] = [5,5]
plt.style.use('Solarize_Light2')
plt.rcParams['axes.facecolor'] = 'white'