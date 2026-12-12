import math
import numpy as np
import torch
import os, warnings
from .fnn import FNN, RFNN, ComplexCSLoss
from .utils import readinfo, H2G

warnings.filterwarnings('ignore')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
torch.manual_seed(1)

L = 100
data = f'quasi_{L}_x1.05_normal'
num_layers = 6
NetID = 'ir0+'
rev = False
amount = 5
ntype = True  # True: times (x), False: add (+)
noise_s = 0.0
strength = (0.05, 0.05, 0.01)
p = 5

dim = 2 if data.startswith('Chern') else 1


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dim == 1:
        from .datagen1D import Ham, Hams, Noise
        Ht = Ham(2, (math.sqrt(5) - 1) / 2, L).to(device)   # (M, 1, size, size)
        noises = Noise(L, amount, ntype, data.endswith('normal'), strength)  # (amount, 1, 1, size, size)
    else:
        from .datagen2D import Ham, Hams, Noise
        Ht = Hams(torch.tensor([0.8]), L).to(device)                        # (M, 1, size, size)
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
    # if model.z[0].imag < 1e-3:
    #     model.z = model.z + 1j * (1e-3 - model.z[0].imag)
    model = model.to(device)
    print(model.z)
    print(model)

    # data and target
    if double: Ht = Ht.type(torch.complex128)
    if ntype: noises = noises * Ht - Ht                 # (amount, M, 1, size, size)
    Gt = H2G(Ht, model.z)                               # (M, count, size, size)
    Hr = Ht + noises                                    # (amount, M, 1, size, size)
    Gr = H2G(Hr, model.z)                               # (amount, M, count, size, size)
    with torch.no_grad():
        if 'c' in NetID:
            criterion = cs
        elif 't' in NetID or 's' in NetID:
            criterion = rlt
        else:
            criterion = mse
        # criterion = rlt
        print('NoiseH:', noises.norm(dim=(-2, -1)).mean(dim=(1, 2)).cpu().numpy())
        print('ErrorH:', criterion(Hr, Ht))
        print('ErrorG:', criterion(Gr, Gt))
        for i in range(p):
            Hr = model(Gr)                              # (amount, M, count, size, size)
            Gr = H2G(Hr, model.z)                       # (amount, M, count, size, size)
            errorH = criterion(Hr, Ht)
            errorG = criterion(Gr, Gt)
            print(f'{i + 1}\tErrorH:\t{errorH}')
            print(f'{i + 1}\tErrorG:\t{errorG}')
        H = torch.zeros_like(Ht) if model.layers[-1].h is None else model.layers[-1].h_bias()
        T = model.layers[-1].t_weight()
        print(f'Last Layer:\nT={T.norm().item()}\ndH={criterion(H, Ht)}')
        # print((H / 2.7885e-01 * 2 - Ht).norm())
        # print(H / 2.7885e-01 * 2)
        # print(Ht)

def cs(input, target):
    input, target = input.flatten(start_dim=-2), target.flatten(start_dim=-2)
    inner_product = (input * target.conj()).real.sum(dim=-1)
    norms = torch.clamp(input.norm(dim=-1) * target.norm(dim=-1), min=1e-8)
    res = 1. - inner_product / norms
    return res.mean(dim=tuple(range(1, res.dim()))).cpu().numpy()

def mse(input, target):
    res = (input - target).norm(dim=(-2, -1))
    return res.mean(dim=tuple(range(1, res.dim()))).cpu().numpy()

def rlt(input, target):
    input, target = input.flatten(start_dim=-2), target.flatten(start_dim=-2)  # (bz, M, count, xx), (M, count, xx)
    t_sqr = torch.clamp(target.norm(dim=-1), min=1e-8).pow(2)  # (M, count)
    inner_product = (input * target.conj()).real.sum(dim=-1).mean(dim=-1, keepdim=True)  # (bz, M, 1)
    eta = torch.clamp(inner_product / t_sqr.mean(dim=-1, keepdim=True), min=1e-8)  # (bz, M, 1)
    res = (input - eta.unsqueeze(-1) * target).norm(dim=-1).pow(2) / eta.pow(2) / t_sqr
    return res.mean(dim=tuple(range(1, res.dim()))).cpu().numpy()


if __name__ == '__main__':
    path = 'models{}/{}/{}-layer/{}'.format('R' if rev else '', data, num_layers, NetID)
    info_path = f'{path}/info.txt'

    count, input_size, hidden_size, bias, diago, restr, real, double, fixed, noise = readinfo(info_path)
    # print(count, input_size, hidden_size, bias, diago, restr, real, double, fixed, noise)
    bias = tuple([True] * (num_layers - 1) + [bias])

    noise = (ntype, data.endswith('normal'), noise_s)

    main()




