###################################################################
#################### Lendo a Solução Gerada #######################
###################################################################
import numpy as np

class reader:
    
    """
    Classe que inicializa o leitor da solução gerada
    
    Argumentos
    =========
        frames : integer
            Número de frames suados na solução
        PATH : string, optional
            Destino onde estão salvos as soluções.
            Padrão é './_output/fort.q'

    """
    def __init__ (self, frames, PATH = './_output/fort.q'):
        self.frames = frames
        self.PATH = PATH
        
    def read(self):
        
        """
        Retorna as soluções em um np.array
        
        """
 
        local = [self.PATH + format(i, '04') for i in range(self.frames + 1)]
        x_i = np.array([np.loadtxt(local[a], usecols=0) for a in range(self.frames + 1)])
        return x_i
