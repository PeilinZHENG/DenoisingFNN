import time
import torch
import torch.multiprocessing as mp
from functools import partial
from .utils import mymkdir, sample


def pbc(x, L):
    return x % L


def l2c(x, y, L):
    x, y = pbc(x, L), pbc(y, L)
    return x + y * L


def c2l(n, L):
    assert n < L ** 2
    return n % L, n // L


def Ham(kappa, L):
    H = torch.zeros((L ** 2, L ** 2), dtype=torch.complex64)
    for x in range(L):
        for y in range(L):
            n = l2c(x, y, L)
            nx = l2c(x + 1, y, L)
            ny = l2c(x, y + 1, L)
            n1 = l2c(x + 1, y + 1, L)
            n2 = l2c(x + 1, y - 1, L)
            H[nx, n] = (-1) ** y
            H[n, nx] = (-1) ** y
            H[ny, n] = 1. + (-1) ** y * (1 - kappa)
            H[n, ny] = 1. + (-1) ** y * (1 - kappa)
            H[n1, n] = 1j * (-1) ** y * kappa / 2
            H[n, n1] = -1j * (-1) ** y * kappa / 2
            H[n2, n] = -1j * (-1) ** y * kappa / 2
            H[n, n2] = 1j * (-1) ** y * kappa / 2
    return H[None, None, ...]   # (1, 1, L ** 2, L ** 2)


def Hams(kappa: torch.Tensor, L):   # kappa: (M,)
    H = torch.zeros((len(kappa), L ** 2, L ** 2), dtype=torch.complex64)
    for x in range(L):
        for y in range(L):
            n = l2c(x, y, L)
            nx = l2c(x + 1, y, L)
            ny = l2c(x, y + 1, L)
            n1 = l2c(x + 1, y + 1, L)
            n2 = l2c(x + 1, y - 1, L)
            H[:, nx, n] = (-1) ** y
            H[:, n, nx] = (-1) ** y
            H[:, ny, n] = 1. + (-1) ** y * (1 - kappa)
            H[:, n, ny] = 1. + (-1) ** y * (1 - kappa)
            H[:, n1, n] = 1j * (-1) ** y * kappa / 2
            H[:, n, n1] = -1j * (-1) ** y * kappa / 2
            H[:, n2, n] = -1j * (-1) ** y * kappa / 2
            H[:, n, n2] = 1j * (-1) ** y * kappa / 2
    return H.unsqueeze(1)  # (M, 1, L ** 2, L ** 2)


def Noise(L, amount, ntype: bool, ndist: bool, strength=(1., 0., 0.)):
    H = torch.diag_embed(sample((amount, L ** 2), ntype, ndist, strength[0])).type(torch.complex64)
    for x in range(L):
        for y in range(L):
            n = l2c(x, y, L)
            nx = l2c(x + 1, y, L)
            ny = l2c(x, y + 1, L)
            n1 = l2c(x + 1, y + 1, L)
            n2 = l2c(x + 1, y - 1, L)
            disorder = sample((4, amount), ntype, ndist, torch.tensor(strength[1:]).repeat_interleave(2)[:, None],
                              dtype=torch.complex64)
            H[:, nx, n] = disorder[0]
            H[:, n, nx] = disorder[0].conj()
            H[:, ny, n] = disorder[1]
            H[:, n, ny] = disorder[1].conj()
            H[:, n1, n] = disorder[2]
            H[:, n, n1] = disorder[2].conj()
            H[:, n2, n] = disorder[3]
            H[:, n, n2] = disorder[3].conj()
    # norm = torch.sqrt(torch.mean(torch.abs(H) ** 2, dim=(1, 2)))  # (amount,)
    return H[:, None, None, :, :]   # (amount, 1, 1, L ** 2, L ** 2)


def nnn_mask(L):
    m = torch.eye(L ** 2, dtype=torch.complex64)
    for x in range(L):
        for y in range(L):
            n = l2c(x, y, L)
            nx = l2c(x + 1, y, L)
            ny = l2c(x, y + 1, L)
            n1 = l2c(x + 1, y + 1, L)
            n2 = l2c(x + 1, y - 1, L)
            m[nx, n] = m[nx, n] + 1.
            m[n, nx] = m[n, nx] + 1.
            m[ny, n] = m[ny, n] + 1.
            m[n, ny] = m[n, ny] + 1.
            m[n1, n] = m[n1, n] + 1.
            m[n, n1] = m[n, n1] + 1.
            m[n2, n] = m[n2, n] + 1.
            m[n, n2] = m[n, n2] + 1.
    return m


if __name__ == '__main__':
    import os, warnings

    warnings.filterwarnings('ignore')

    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
    os.environ['NUMEXPR_NUM_THREADS'] = '1'
    torch.set_num_threads(1)

    L = 10

    TYPE = 'train'
    amount = 20000
    strength = (.05, .05, .01)
    noise_dist = True  # True: normal, False: uniform
    noise_type = True  # True: times (x), False: add (+)

    # torch.manual_seed(0)

    path = 'datasets/Chern_{}_{}{}_{}'.format(L, 'x' if noise_type else '+',
                                              1 + strength[0] if noise_type else strength[0],
                                              'normal' if noise_dist else 'uniform')
    mymkdir(path)
    path = '{}/{}'.format(path, TYPE)
    mymkdir(path)

    t = time.time()

    Hs = Noise(L, amount, noise_type, noise_dist, strength)   # (amount, 1, 1, L ** 2, L ** 2)

    # Hs, norms = [], []
    # mp.set_start_method('fork', force=True)
    # pool = mp.Pool(processes=processors)
    # res = pool.imap(partial(Noise, L=L), amount * torch.ones(processors, dtype=torch.int32))
    # for (h, l) in res:
    #     Hs.append(h)
    #     norms.append(l)
    # pool.close()
    # pool.join()
    # Hs = torch.cat(Hs, dim=0).unsqueeze(1)  # (amount * processors, 1, L ** 2, L ** 2)
    # norms = torch.cat(norms, dim=0)         # (amount * processors,)

    delta_t = time.time() - t
    print(delta_t, '\n', L, Hs.shape, strength)
    f = open('{}/info.txt'.format(path), 'w')
    f.write(f'time={delta_t}\nL={L}\ndataset.shape={Hs.shape}\nstrength={strength}')
    f.close()

    # save
    torch.save(Hs, '{}/dataset.pt'.format(path))  # (amount, 1, 1, L ** 2, L ** 2)
    # torch.save(norms, '{}/norms.pt'.format(path))  # (amount,)

