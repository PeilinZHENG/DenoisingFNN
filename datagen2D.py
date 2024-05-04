import time
import torch
import torch.multiprocessing as mp
from functools import partial
from utils import mymkdir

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
            H[nx, n] = H[nx, n] + (-1) ** y
            H[n, nx] = H[n, nx] + (-1) ** y
            H[ny, n] = H[ny, n] + 1. + (-1) ** y * (1 - kappa)
            H[n, ny] = H[n, ny] + 1. + (-1) ** y * (1 - kappa)
            H[n1, n] = H[n1, n] + 1j * (-1) ** y * kappa / 2
            H[n, n1] = H[n, n1] - 1j * (-1) ** y * kappa / 2
            H[n2, n] = H[n2, n] - 1j * (-1) ** y * kappa / 2
            H[n, n2] = H[n, n2] + 1j * (-1) ** y * kappa / 2
    return H


def Noise(L, amount, strength=(1., 0., 0.)):
    H = torch.diag_embed((2 * torch.rand(amount, L ** 2) - 1) * strength[0]).type(torch.complex64)
    for x in range(L):
        for y in range(L):
            n = l2c(x, y, L)
            nx = l2c(x + 1, y, L)
            ny = l2c(x, y + 1, L)
            n1 = l2c(x + 1, y + 1, L)
            n2 = l2c(x + 1, y - 1, L)
            disorder = ((2 * torch.rand(4, amount, dtype=torch.complex64) - 1) *
                        torch.tensor([[strength[1]], [strength[1]], [strength[2]], [strength[2]]]))
            H[:, nx, n] = disorder[0]
            H[:, n, nx] = disorder[0].conj()
            H[:, ny, n] = disorder[1]
            H[:, n, ny] = disorder[1].conj()
            H[:, n1, n] = disorder[2]
            H[:, n, n1] = disorder[2].conj()
            H[:, n2, n] = disorder[3]
            H[:, n, n2] = disorder[3].conj()
    return H.unsqueeze(1)   # (amount, 1, L ** 2, L ** 2)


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
    strength = (.1, .1, .1)
    noise_type = 'uniform'

    # torch.manual_seed(0)

    path = 'datasets/Chern_{}_{}'.format(L, noise_type)
    mymkdir(path)
    path = '{}/{}'.format(path, TYPE)
    mymkdir(path)

    t = time.time()

    Hs = Noise(L, amount, strength=strength)

    # Hs = []
    # mp.set_start_method('fork', force=True)
    # pool = mp.Pool(processes=processors)
    # res = pool.imap(partial(Noise, L=L), amount * torch.ones(processors, dtype=torch.int32))
    # for h in res:
    #     Hs.append(h)
    # pool.close()
    # pool.join()
    # Hs = torch.cat(Hs, dim=0).unsqueeze(1)  # (amount * processors, 1, L ** 2, L ** 2)

    delta_t = time.time() - t
    print(delta_t, '\n', L, Hs.shape, strength)
    f = open('{}/info.txt'.format(path), 'w')
    f.write('time={}\nL={}\ndataset.shape={}\nstrength={}'.format(delta_t, L, Hs.shape, strength))
    f.close()

    # save
    torch.save(Hs, '{}/dataset.pt'.format(path))  # (amount * processors, 1, L ** 2, L ** 2)