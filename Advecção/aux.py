import matplotlib.pyplot as plt

def namer(method, model, train, optimizer, it):
    name = '{0}_{1}.png'.format(model, method)
    if optimizer != 'default':
        name = '{}({}it)_{}'.format(optimizer, it, name)
    name = 'NN_treino({:.1f})_{}'.format(train, name)
    return name

def plot_aux(Pred, X, T, method, model, train, optimizer = 'default', it = 0, Exact = 0):
    for i in method:
        if i == 'instantes':
            plt.figure(1)
            plt.plot(X, Pred[int(len(T)*0.25)])
            plt.plot(X, Pred[int(len(T)*0.5)])
            plt.plot(X, Pred[int(len(T)*0.75)])
            plt.plot(X, Pred[len(T)])
            plt.title('Comportamento do sistema em diferentes instantes')
            plt.legend(('Y({})'.format(int(len(T)*0.25)), 'Y({})'.format(int(len(T)*0.5)), 'Y({})'.format(int(len(T)*0.75)), 'Y({})'.format(len(T)))) 
            nome = namer(method, model, train, optimizer, it)
            plt.savefig('./Figures/{}'.format(nome), dpi=300)
            pritn('{} - Exportado com sucesso'.format(method))
        
        elif i == 'previsto':
            plt.figure(2)
            plt.imshow(Pred.T, aspect='auto', cmap='rainbow', extent=[T.min(), T.max(), X.min(), X.max()], origin='lower')
            nome = namer(method, model, train, optimizer, it)
            plt.savefig('./Figures/{}'.format(nome), dpi=300)
            pritn('{} - Exportado com sucesso'.format(method))
        
        elif i == 'diff':
            plt.figure(3)
            plt.imshow(np.abs(Exact - Pred.T), aspect='auto', cmap='seismic', extent=[T.min(), T.max(), X.min(), X.max()], origin='lower')
            plt.colorbar()
            nome = namer(method, model, train, optimizer, it)
            plt.savefig('./Figures/{}'.format(nome), dpi=300)
            pritn('{} - Exportado com sucesso'.format(method))

        else:
            print('Erro:: {} não é um plot válido'.format(method))
    print('-- Exportação de gráficos finalizada --')
