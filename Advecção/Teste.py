import numpy as np
import matplotlib.pyplot as plt

from aux import plot_aux

x = np.loadtxt('./Data/eixo[-1x1].txt')
t = np.loadtxt('./Data/tempo_tf1.txt')
pred = np.loadtxt('./Data/Sol_Advec_frames-100_time-1.txt')

plot_aux(X = x, T = t, Pred = pred, method = ('previsto', 'instantes'), model = 'Advec', train =10)