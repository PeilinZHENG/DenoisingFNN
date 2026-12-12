import re, math
import numpy as np
import torch
import matplotlib.pyplot as plt
import os, warnings
from .fnn import FNN, RFNN, ComplexMSELoss
from .utils import readinfo, H2G

warnings.filterwarnings('ignore')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
torch.manual_seed(1)

L = 100
data = f'quasi_{L}_x1.01_normal'
num_layers = 2
NetID = '00+'
rev = False
amount = 5
ntype = True  # True: times (x), False: add (+)
strength = (.01, .01, 0.)
save, show = False, True

dim = 2 if data.startswith('Chern') else 1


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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dim == 1:
        from .datagen1D import Ham, Hams, Noise
        Ht = Hams(torch.tensor([2]), (math.sqrt(5) - 1) / 2, L).to(device)   # (M, 1, size, size)
        noises = Noise(L, amount, ntype, data.endswith('normal'), strength)  # (amount, 1, 1, size, size)
    else:
        from .datagen2D import Ham, Hams, Noise
        Ht = Hams(torch.tensor([0.75]), L).to(device)                        # (M, 1, size, size)
        noises = Noise(L, amount, ntype, data.endswith('normal'), strength)  # (amount, 1, 1, size, size)
    noises = noises.to(device)                                               # (amount, 1, 1, size, size)

    if rev:
        model = RFNN(torch.zeros(count, dtype=torch.complex128 if double else torch.complex64), num_layers, input_size,
                     hidden_size, bias, True, diago, restr, real, noise, double=double, fixed=fixed)
    else:
        model = FNN(torch.zeros(count, dtype=torch.complex128 if double else torch.complex64), num_layers, input_size,
                    hidden_size, bias, True, diago, restr, real, noise, double=double, retH=True)

    checkpoint = torch.load(f'{path}/model_best.pth.tar', map_location="cpu")
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model = model.to(device)
    print(model)
    # criterion = ComplexMSELoss(reduction='sum').to(device)

    # data and target
    if double: Ht = Ht.type(torch.complex128)
    if ntype: noises = noises * Ht - Ht                 # (amount, M, 1, size, size)
    Gt = H2G(Ht, model.z)                               # (M, count, size, size)
    G0 = H2G(Ht + noises, model.z)                      # (amount, M, count, size, size)
    print('NoiseH:', noises.norm(dim=(-2, -1)).mean(dim=(1, 2)).cpu().numpy())
    print('NoiseG:', (G0 - Gt).norm(dim=(-2, -1)).mean(dim=(1, 2)).cpu().numpy())
    with torch.no_grad():
        if rev:
            if fixed:
                Hr = model(Ht + noises)                 # (amount, M, 1, size, size)
                Gr = H2G(Hr, model.z)                   # (amount, M, count, size, size)
            else:
                Hr = model(noises)                      # (amount, 1, 1, size, size)
                Gr = H2G(Hr, model.z)                   # (amount, 1, count, size, size)
        else:
            Hr = model(G0)                              # (amount, M, count, size, size)
            Gr = H2G(Hr, model.z)                       # (amount, M, count, size, size)
        errorH = (Hr - Ht).norm(dim=(-2, -1)).mean(dim=(1, 2)).cpu().numpy()
        errorG = (Gr - Gt).norm(dim=(-2, -1)).mean(dim=(1, 2)).cpu().numpy()
        print('ErrorH:', errorH)
        print('ErrorG:', errorG)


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

    count, input_size, hidden_size, bias, diago, restr, real, double, fixed, noise = readinfo(info_path)
    # print(count, input_size, hidden_size, diago, restr, real, double, fixed, noise)
    bias = tuple([True] * (num_layers - 1) + [bias])

    # noise = None

    recover(path)

    loss, test_loss = readdata(info_path)
    print('Best:\tloss={}\ttest_loss={}'.format(min(loss), min(test_loss)))
    plot2fig(loss, 'loss', test_loss, 'test_loss', f'{data}-{num_layers}-{NetID}', fig_path)




