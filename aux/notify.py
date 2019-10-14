import requests

my_id = '908950265'
bot_id = '746546143:AAH5GsyYsYI1wgPoa9U_TBtniVcOuOdHR-I'

def send_start_message (time, file):

    '''
    Envia uma notificação via Telegram para alertar que o programa começou a rodar.
    
    Argugmentos:
    =============
    time: O tempo em que o processamento da rede neural começou.

    file: O nome do arquivo que está sendo rodado.

    !!IMPORTANTE!!
    Para o programa rodar é necessário informar as id's do usuário que receberá a mensagem
    e do Bot que enviará a mensagem.
    '''
    message = 'O programa {} começou o processamento às {}'.format(file, time)

    URL = 'https://api.telegram.org/bot' + bot_id + '/sendMessage?chat_id=' + my_id +'&parse_mode=Markdown&text=' + message

    response = requests.get(URL)

    return response.json()

def send_end_message (file):
    '''
    Envia uma notificação via Telegram para alertar que o programa terminou de rodar.
    
    Argugmentos:
    =============
    file: O nome do arquivo que está sendo rodado.

    !!IMPORTANTE!!
    Para o programa rodar é necessário informar as id's do usuário que receberá a mensagem
    e do Bot que enviará a mensagem.
    '''
    message = 'O programa {} finalizou o processamento sem erros'.format(file)
    URL = 'https://api.telegram.org/bot' + bot_id + '/sendMessage?chat_id=' + my_id +'&parse_mode=Markdown&text=' + message

    response = requests.get(URL)


#    import os
#    print (os.path.basename(__file__))
