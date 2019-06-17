from numpy import loadtxt
from numpy import abs
from numpy import linalg

Explore = input('Qual o tempo de treinamento da NN a ser analisada? ')
Explore = float(Explore) 

U_pred = loadtxt('./Data/DadosPreditosPelaNN_Treino-{:.1f}s'.format(Explore))
Exact  = loadtxt('./Data/DadosQueAlimentaramANN_Treino-{:.1f}s'.format(Explore))

Abs_Diff = abs(Exact - U_pred)

Error_x = linalg.norm(Abs_Diff, axis=1) # não estou certo se este é o erro em x ou t
Error_y = linalg.norm(Abs_Diff, axis=0)