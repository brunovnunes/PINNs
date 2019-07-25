import numpy as np
import matplotlib.pyplot as plt

from plotting import plot_aux


Y = np.zeros((1,300))
X = np.linspace(-1, 1, 300)
for i in range(101):
    noise = np.random.rand(1,300)
    y = np.sin(X) + noise
    Y = np.vstack((Y, y))

plot_aux(Y, X, method = ('slices', 'total'))
