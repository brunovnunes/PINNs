from numpy import loadtxt
from numpy import abs
from numpy import linalg

import matplotlib.pyplot as plt

Explore = input('Qual o tempo de treinamento da NN a ser analisada? ')
Explore = float(Explore) 

U_pred = loadtxt('./Data/NN_Export/NN_treino({:.1f})_Advec_DadosPreditos.txt'.format(Explore))
Exact  = loadtxt('./Data/NN_Export/NN_treino({:.1f})_Advec_DadosExatos.txt'.format(Explore))

eixoX = loadtxt('./Data/Sol_Advec_X.txt')
eixoT = loadtxt('./Data/Sol_Advec_T.txt')


Abs_Diff = abs(Exact - U_pred)

Error_t = linalg.norm(Abs_Diff, axis=1)
Error_x = linalg.norm(Abs_Diff, axis=0)

plt.figure(1)
plt.plot(eixoT[:100], Error_t)
plt.title('Erro ao longo de t')
plt.xlabel('t')
plt.savefig('./Figures/Exploring/Erro_t_{}s.png'.format(Explore), dpi=300)


plt.figure(2)
plt.plot(eixoX, Error_x[:100])
plt.title('Erro ao longo de x')
plt.xlabel('x')
plt.savefig('./Figures/Exploring/Erro_x_{}s.png'.format(Explore), dpi=300)

#######################################################################
######################Plotando os erros################################
#######################################################################

for i in range(0,100,20):
    plt.figure(i)    
    plt.plot(eixoX, Exact[i,:100], 'b-', linewidth=4)
    plt.plot(eixoX, U_pred[i,:100], 'r--', linewidth=3)
    plt.legend(('Exato, Previsto'))
    plt.title('Diferença entre previsto e exato para o tempo {}s na NN {}s'.format(i/100, Explore))
    plt.xlabel('X')
    plt.savefig('./Figures/Exploring/NN_{}-corte{}s.png'.format(Explore, i/100), dpi=300)
print(20*'#')
print(5*'#' + 'Terminado' + 6*'#')
print(20*'#')

