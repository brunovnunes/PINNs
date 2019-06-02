###################################################################
############# Resolvendo Burgers Com Viscosidade  #################
###################################################################

import sys
sys.path.insert(0, './Solver_Bur_Vis/')

import numpy as np
import burgers_viscous_time_exact1 as BurVis
import matplotlib.pyplot as plt

nu = 0.01                   # Viscosidade
vxn = 100                   # Número de elementos de X
vx = np.linspace(-1,1, vxn) # Pontos X
vtn = 50                    # Número de pontos 
vt = np.linspace(0,1, vtn)  # Pontos t
qn = 20                     # Grau do polinômio de Hermite

A = BurVis.burgers_viscous_time_exact1(nu, vxn, vx, vtn, vt, qn)

name = 'Sol_BurgersVis_nu{}_nel{}x{}_hermite{}.txt'.format(nu,vxn,vtn,qn)
np.savetxt(name, A)


## -- Plotando -- ##
plt.imshow(A, cmap='rainbow', extent=(vt.min(), vt.max(),vx.min(), vx.max()), aspect='auto')

plt.show()
#plt.savefig('Sol_Hermite_grau20.png', dpi= 300)
