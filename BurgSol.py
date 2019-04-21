###################################################################
############# Resolvendo Burguers Sem Viscosidade #################
###################################################################

from clawpack import pyclaw
from clawpack import riemann

class Sol:
    
    def __init__(self, x0, tf = 10.0 , quadros = 10, pontos = 100):
        self.x0 = x0
        self.tf = tf
        self.quadros = quadros
        self.pontos = pontos

            
    def Solucao(self):
        solver = pyclaw.ClawSolver1D(riemann.burgers_1D)
        domain = pyclaw.Domain([-self.x0], [self.x0], [self.pontos])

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
        controller.num_output_times = int(quadros) # número de quadros da simulação
        controller.tfinal = float(tf) # tempo total da simulação

        controller.write_aux_init = False
        controller.write_aux_always = False

        controller.solver.all_bcs = pyclaw.BC.extrap

        status = controller.run()

        for i in range (int(quadros) + 1):
            pyclaw.fileio.ascii.write(solution, i, './Burgers') # Exportando para a pasta selecionada 
