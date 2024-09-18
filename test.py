import math
import numpy as np
import torch
import os, warnings
from fnn import FNN, RFNN, ComplexCSLoss
from utils import readinfo, H2G

warnings.filterwarnings('ignore')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
torch.manual_seed(1)

L = 100
data = f'quasi_{L}_x1.05_normal'
num_layers = 6
NetID = 'bc0+'
rev = False
amount = 5
ntype = True  # True: times (x), False: add (+)
noise_s = 0.00
strength = (1., 1., 1.)
p = 5

dim = 2 if data.startswith('Chern') else 1


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dim == 1:
        from datagen1D import Ham, Hams, Noise
        Ht = Ham(2, (math.sqrt(5) - 1) / 2, L).to(device)   # (M, 1, size, size)
        noises = Noise(L, amount, ntype, data.endswith('normal'), strength)  # (amount, 1, 1, size, size)
    else:
        from datagen2D import Ham, Hams, Noise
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
    if model.z[0].imag < 1e-3:
        model.z = model.z + 1j * (1e-3 - model.z[0].imag)
    model = model.to(device)
    print(model)

    # data and target
    if double: Ht = Ht.type(torch.complex128)
    if ntype: noises = noises * Ht - Ht                 # (amount, M, 1, size, size)
    Gt = H2G(Ht, model.z)                               # (M, count, size, size)
    Hr = Ht + noises                                    # (amount, M, 1, size, size)
    Gr = H2G(Hr, model.z)                               # (amount, M, count, size, size)
    print('NoiseH:', noises.norm(dim=(-2, -1)).mean(dim=(1, 2)).cpu().numpy())
    print('NoiseG:', (Gr - Gt).norm(dim=(-2, -1)).mean(dim=(1, 2)).cpu().numpy())
    with torch.no_grad():
        for i in range(p):
            Hr = model(Gr)                              # (amount, M, count, size, size)
            Gr = H2G(Hr, model.z)                       # (amount, M, count, size, size)
            errorH = (Hr - Ht).norm(dim=(-2, -1)).mean(dim=(1, 2)).cpu().numpy()
            errorG = (Gr - Gt).norm(dim=(-2, -1)).mean(dim=(1, 2)).cpu().numpy()
            print(f'{i + 1}\tErrorH:\t{errorH}')
            print(f'{i + 1}\tErrorG:\t{errorG}')
        H = torch.zeros_like(Ht) if model.layers[-1].h is None else model.layers[-1].h_bias()
        T = model.layers[-1].t_weight()
        # cs = ComplexCSLoss().to(device)
        # print(cs(H, Ht) / count)
        # print(H)
        # print(Ht)
        print(f'Last Layer:\tdH={(H - Ht).squeeze(1).norm(dim=(-2, -1)).cpu().numpy()}\tT={T.flatten().norm().item()}')





if __name__ == '__main__':
    path = 'models{}/{}/{}-layer/{}'.format('R' if rev else '', data, num_layers, NetID)
    info_path = f'{path}/info.txt'

    count, input_size, hidden_size, bias, diago, restr, real, double, fixed, noise = readinfo(info_path)
    # print(count, input_size, hidden_size, bias, diago, restr, real, double, fixed, noise)
    bias = tuple([True] * (num_layers - 1) + [bias])

    noise = (ntype, data.endswith('normal'), noise_s)

    main()




