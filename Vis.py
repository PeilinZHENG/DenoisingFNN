import os, re
import numpy as np
import torch
import matplotlib.pyplot as plt
from fnn import FNN, RFNN
from utils import readinfo

L = 80
data = f'quasi_{L}_normal'
num_layers = 6
NetID = '0+'
rev = True
save, show = False, True


def readdata(filename):
    with open(filename, "r") as f:
        cont = f.readlines()
    for i, line in enumerate(cont):
        if re.match(r"loss=.*", line):
            break
    cont = cont[i:]
    loss = np.fromstring(re.match(r"loss=\[(.*)\]", cont[0]).group(1), dtype=float, sep=",")
    test_loss = np.fromstring(re.match(r"test loss=\[(.*)\]", cont[1]).group(1), dtype=float, sep=",")
    return loss, test_loss


def recover(path):
    if rev:
        model = RFNN(torch.tensor([]), num_layers, input_size, hidden_size, True, diago, restr, real,
                     double=double, fixed=fixed)
    else:
        model = FNN(torch.tensor([]), num_layers, input_size, hidden_size, True, diago, restr, real,
                    double=double, retH=retH)

    checkpoint = torch.load(f'{path}/model_best.pth.tar', map_location="cpu")
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    print(model)
    print(model.z)


def plotfig(x, label, title, path):
    plt.figure()
    plt.plot(x, c='g')
    plt.xlim([-1, len(x)])
    plt.ylabel(label)
    plt.xlabel('Epoch')
    plt.title(title)
    if save: plt.savefig('{}/{}.jpg'.format(path, title))
    if show: plt.show()
    plt.close()


def plot2fig(x, xlabel, y, ylabel, title, path):
    plt.figure()
    plt.plot(x, c='b', label=xlabel)
    plt.plot(y, c='r', label=ylabel)
    plt.legend(loc='upper right')
    plt.xlim([-0.5, len(x) - 0.5])
    ax = plt.gca()
    ax.ticklabel_format(style='sci', scilimits=(-1, 2), axis='y')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.title(title)
    if save: plt.savefig('{}/{}.jpg'.format(path, title))
    if show: plt.show()
    plt.close()


if __name__ == '__main__':
    path = 'models{}/{}/{}-layer/{}'.format('R' if rev else '', data, num_layers, NetID)
    info_path = f'{path}/info.txt'
    fig_path = f'{path}/figs'
    if save and not os.path.exists(fig_path):
        os.mkdir(fig_path)

    input_size, hidden_size, diago, restr, real, double, retH, fixed = readinfo(info_path, f'{fig_path}/info.txt')
    print(input_size, hidden_size, diago, restr, real, double, retH, fixed)
    # loss, test_loss = readdata(info_path)
    # print('best:\tloss={}\ttest_loss={}'.format(min(loss), min(test_loss)))
    # plot2fig(loss, 'loss', test_loss, 'test_loss', f'{data}-{num_layers}-{NetID}', fig_path)




