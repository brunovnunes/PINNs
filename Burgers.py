###################################################################
############# Resolvendo Burguers Sem Viscosidade #################
###################################################################

from clawpack import pyclaw
from clawpack import riemann
solver = pyclaw.ClawSolver1D(riemann.burgers_1D)

#solver.kernel_language = 'Python' # Aqui é utilizado o solver em Fortran, o Python parece não funcionar

## -- Condições de Contorno -- ##
#solver.bc_lower[0] = pyclaw.BC.wall
#solver.bc_upper[0] = pyclaw.BC.wall

## -- Domínio -- ##
domain = pyclaw.Domain([-8.0], [8.0], [100])


## -- Aplicando a Solução -- ##
solution = pyclaw.Solution(solver.num_eqn, domain)
state = solution.state

xc = state.grid.p_centers[0]

## -- Condições iniciais -- ##
from numpy import sin
from numpy import pi
state.q[0,:] = -sin((pi * xc)/8)
state.problem_data['efix'] = False # Para definir se utiliza-se entropy fix (?)


## -- Iniciando o controlador da simulação -- ##
controller = pyclaw.Controller()
controller.solution = solution
controller.solver = solver
controller.num_output_times = 15 # número de quadros da simulação
controller.tfinal = 10.0 # tempo total da simulação

## -- Para Entender -- ##
controller.solver.all_bcs = pyclaw.BC.extrap
# OBS.: É necessário definir todas as BC como periodic ou extrap, caso contrário o programa retorna um erro
## ------------------- ##

status = controller.run()

#saving = pyclaw.fileio.ascii.write(solution, 0, 'PATH') # este comando exporta os dados em ascii para o PATH selecionado. No entanto ainda é num formato pouco útil. 

## -- Plotanto -- ##
from clawpack.pyclaw import plot
plot.interactive_plot()