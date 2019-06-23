from numpy import loadtxt
from numpy import abs
from numpy import linalg

import matplotlib.pyplot as plt

Explore = input('Qual o tempo de treinamento da NN a ser analisada? ')
Explore = float(Explore) 

U_pred = loadtxt('./Data/DadosPreditosPelaNN_Treino-{:.1f}s'.format(Explore))
Exact  = loadtxt('./Data/DadosQueAlimentaramANN_Treino-{:.1f}s'.format(Explore))

Abs_Diff = abs(Exact[:99,:] - U_pred)

Error_x = linalg.norm(Abs_Diff, axis=1) # não estou certo se este é o erro em x ou t
Error_t = linalg.norm(Abs_Diff, axis=0)

plt.figure(1)
plt.plot(Error_x)
plt.title('Erro ao longo de x')
plt.savefig('./Figures/Erro_x_{}s.png'.format(Explore), dpi=300)


plt.figure(2)
plt.plot(Error_t)
plt.title('Erro ao longo de t')
plt.savefig('./Figures/Erro_t_{}s.png'.format(Explore), dpi=300)
