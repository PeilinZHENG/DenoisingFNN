import math
import numpy as np
import torch
import os, warnings
from fnn import FNN, RFNN
from utils import readinfo, H2G

warnings.filterwarnings('ignore')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
torch.manual_seed(1)

L = 10
data = f'Chern_{L}_+0.05_normal'
num_layers = 2
NetID = '00+'
rev = False
amount = 5
ntype = True  # True: times (x), False: add (+)
noise_s = 0.00
strength = (0.05, 0.05, 0.0)
p = 5

dim = 2 if data.startswith('Chern') else 1


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dim == 1:
        from datagen1D import Ham, Noise
        Ht_para = (2, (math.sqrt(5) - 1) / 2)
        noises = Noise(L, amount, ntype, data.endswith('normal'), strength)
    else:
        from datagen2D import Ham, Noise
        Ht_para = (0.75,)
        noises = Noise(L, amount, ntype, data.endswith('normal'), strength)
    noises = noises.to(device)    # (amount, 1, size, size)

    if rev:
        model = RFNN(torch.zeros(count, dtype=torch.complex128 if double else torch.complex64), num_layers, input_size,
                     hidden_size, True, diago, restr, real, noise, double=double, fixed=fixed)
    else:
        model = FNN(torch.zeros(count, dtype=torch.complex128 if double else torch.complex64), num_layers, input_size,
                    hidden_size, True, diago, restr, real, noise, double=double, retH=True)

    checkpoint = torch.load(f'{path}/model_best.pth.tar', map_location="cpu")
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    if model.z[0].imag < 1e-3:
        model.z = model.z + 1j * (1e-3 - model.z[0].imag)
    model = model.to(device)
    print(model)

    # data and target
    Ht = Ham(*Ht_para, L).to(device)  # (size, size)
    if double: Ht = Ht.type(torch.complex128)
    if ntype: noises = noises * Ht - Ht
    Gt = H2G(Ht, model.z)             # (count, size, size)
    Hr = Ht + noises                  # (amount, 1, size, size)
    Gr = H2G(Hr, model.z)             # (amount, count, size, size)
    print('NoiseH:', noises.flatten(start_dim=2).norm(dim=2).mean(dim=1).cpu().numpy())
    print('NoiseG:', (Gr - Gt).flatten(start_dim=2).norm(dim=2).mean(dim=1).cpu().numpy())
    with torch.no_grad():
        for i in range(p):
            Hr = model(Gr)
            Gr = H2G(Hr, model.z)
            errorH = (Hr - Ht).flatten(start_dim=2).norm(dim=2).mean(dim=1).cpu().numpy()
            errorG = (Gr - Gt).flatten(start_dim=2).norm(dim=2).mean(dim=1).cpu().numpy()
            print(f'{i + 1}\tErrorH:\t{errorH}')
            print(f'{i + 1}\tErrorG:\t{errorG}')
        H = model.layers[-1].h_bias()
        T = model.layers[-1].t_weight()
        print(f'Last Layer:\tdH={(H - Ht).flatten().norm().cpu().numpy()}\tT={T.flatten().norm().cpu().numpy()}')





if __name__ == '__main__':
    path = 'models{}/{}/{}-layer/{}'.format('R' if rev else '', data, num_layers, NetID)
    info_path = f'{path}/info.txt'

    count, input_size, hidden_size, diago, restr, real, double, fixed, noise = readinfo(info_path)
    # print(count, input_size, hidden_size, diago, restr, real, double, fixed, noise)

    noise = (ntype, data.endswith('normal'), noise_s)

    main()




