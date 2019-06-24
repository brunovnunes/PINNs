###################################################################
#################### Lendo a Solução Gerada #######################
###################################################################
from numpy import array
from numpy import loadtxt
from numpy import linspace
from numpy import savetxt

class Reader:
    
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
            Padrão é './_output/fort.'
    
    !!IMPORTANTE!! 
                   O reader lê os 5 primeiros valores,
                   que são apenas informações do solver
                   excluir na hora de usar. 'x[:, 5:]'
                   

    """
    def __init__ (self, frames, time = 10.0, PATH = './_output/fort.'):
        self.frames = frames
        self.PATH = PATH
        self.time = time
        
        
    def read(self, export = False):
        
        """
        Retorna as soluções em um np.array e o tempo transcorrido pela simulação
        
        """
 
        localx = [self.PATH + 'q' + format(i, '04') for i in range(self.frames + 1)]
        x_i = array([loadtxt(localx[a], usecols=0) for a in range(self.frames + 1)])

        localt = [self.PATH + 't' + format(i, '04') for i in range(self.frames + 1)]
        t_i = array([loadtxt(localt[a], usecols=0) for a in range(self.frames + 1)])
        t_i = t_i[:,0]

        if export:
            nameX = './Data/Sol_Advec_frames-{}_time-{}.txt'.format(self.frames, self.time)
            savetxt(nameX, x_i)
            nameT = './Data/tempo_tf{}.txt'.format(self.time)
            savetxt(nameT,t_i)    
        else:
            pass
        
        return x_i, t_i

        
