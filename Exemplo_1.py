# Desconsiderar este programa, ele é apenas um teste


############################################################
############### Solver Disponível no Exemplo ###############
############################################################

from clawpack import pyclaw 
from clawpack import riemann # A classe que possui os solvers


solver = pyclaw.ClawSolver1D(riemann.acoustics_1D)

## -- Condições de Contorno -- ##
solver.bc_lower[0] = pyclaw.BC.wall 
solver.bc_upper[0] = pyclaw.BC.wall 

# pyclaw.BC.wall é uma parede reflexiva, temos também pyclaw.BC.extrap que não tem barreiras e pyclaw.BR.periodic para fronteiras periódicas

## -- Domínio -- ##
domain = pyclaw.Domain([-1.0], [1.0], [100]) # [100] é o número de elementos no domínio

## -- Aplicando a Solução -- ##
solution = pyclaw.Solution(solver.num_eqn, domain)
state = solution.state

xc = state.grid.p_centers[0]

## -- Condições iniciais -- ##
from numpy import exp

state.q[0,:] = exp(-100 * (xc)**2) # Posição
state.q[1,:] = 0. # Velocidade

## -- Coeficientes -- ##
from math import sqrt
rho = 1.0
bulk = 1.0
state.problem_data['rho'] = rho
state.problem_data['bulk'] = bulk
state.problem_data['zz'] = sqrt(rho*bulk)
state.problem_data['cc'] = sqrt(bulk/rho)


## -- Iniciando o controlador da simulação -- ##
controller = pyclaw.Controller()
controller.solution = solution
controller.solver = solver
controller.num_output_times = 10 # Número de quadros simulados
controller.tfinal = 1.0 # Tempo transcorrido na simulação

status = controller.run()

from clawpack.pyclaw import plot
plot.interactive_plot() # Para plotar em modo interativo (somente pelo terimal)
plot.html_plot() # Para gerar uma página HTML com uma animação da simulação

# ****************************************** Observações ************************************** #

#1- O modo como os dados são exportados para a pasta ~/_output é muito estranha
#   sería necessário encontrar um outro modo de exportar os dados para um np.array, por exemplo.