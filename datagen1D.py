import time
import torch
import torch.multiprocessing as mp
from functools import partial
from utils import mymkdir

def pbc(x, L):
    return x % L


def Ham(kappa, alpha, L):
    N = L // 2
    V = 2 * torch.cos(2 * torch.pi * kappa * alpha * torch.arange(N)).type(torch.complex64)
    H = torch.diag_embed(V.repeat_interleave(2))
    for n in range(N):
        x = 2 * n
        x1 = pbc(x + 1, L)
        x2 = pbc(x + 2, L)
        H[x, x1] = V[n]
        H[x1, x] = V[n].conj()
        H[x1, x2] = H[x1, x2] + 1.
        H[x2, x1] = H[x2, x1] + 1.
    return H   # (L, L)


def Noise(L, amount, strength=(1., 0., 0.)):
    H = torch.diag_embed((2 * torch.rand(amount, L) - 1) * strength[0]).type(torch.complex64)
    for x in range(L):
        x1 = pbc(x + 1, L)
        x2 = pbc(x + 2, L)
        disorder = (2 * torch.rand(2, amount, dtype=torch.complex64) - 1) * torch.tensor([[strength[1]], [strength[2]]])
        H[:, x, x1] = disorder[0]
        H[:, x1, x] = disorder[0].conj()
        H[:, x, x2] = disorder[1]
        H[:, x2, x] = disorder[1].conj()
    return H.unsqueeze(1)   # (amount, 1, L, L)


def nnn_mask(L):
    m = torch.eye(L, dtype=torch.complex64)
    for x in range(L):
        x1 = pbc(x + 1, L)
        x2 = pbc(x + 2, L)
        m[x, x1] = m[x, x1] + 1.
        m[x1, x] = m[x1, x] + 1.
        m[x, x2] = m[x, x2] + 1.
        m[x2, x] = m[x2, x] + 1.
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

    L = 80

    TYPE = 'train'
    amount = 20000
    strength = (1., 1., 1.)
    noise_type = 'uniform'

    # torch.manual_seed(0)

    path = 'datasets/quasi_{}_{}'.format(L, noise_type)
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