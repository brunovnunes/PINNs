###################################################################
#################### Lendo a Solução Gerada #######################
###################################################################
from numpy import array
from numpy import loadtxt
from numpy import linspace

class reader:
    
    """
    Classe que inicializa o leitor da solução gerada
    
    Argumentos
    =========
        frames : integer
            Número de frames usados na solução.
        time : float
            Tempo final da simulação.
        PATH : string, optional
            Destino onde estão salvas as soluções.
            Padrão é './_output/fort.q'

    """
    def __init__ (self, frames, time = 10.0, PATH = './_output/fort.q'):
        self.frames = frames
        self.PATH = PATH
        self.time = time
        
        
    def read(self):
        
        """
        Retorna as soluções em um np.array e o tempo transcorrido pela simulação
        
        """
 
        local = [self.PATH + format(i, '04') for i in range(self.frames + 1)]
        x_i = array([loadtxt(local[a], usecols=0) for a in range(self.frames + 1)])
        timetot =  linspace(0, self.time, self.frames + 1)
        return x_i, timetot
