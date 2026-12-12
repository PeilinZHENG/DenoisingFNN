import time
import torch
import torch.multiprocessing as mp
from functools import partial
from .utils import mymkdir, sample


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
        H[x1, x2] = 1.
        H[x2, x1] = 1.
    return H[None, None, ...]   # (1, 1, L, L)


def Hams(kappa: torch.Tensor, alpha, L):  # kappa: (M,)
    N = L // 2
    V = 2 * torch.cos(2 * torch.pi * kappa.unsqueeze(1) * alpha * torch.arange(N)).type(torch.complex64)  # (M, N)
    H = torch.diag_embed(V.repeat_interleave(2, dim=1))  # (M, L, L)
    for n in range(N):
        x = 2 * n
        x1 = pbc(x + 1, L)
        x2 = pbc(x + 2, L)
        H[:, x, x1] = V[:, n]
        H[:, x1, x] = V[:, n].conj()
        H[:, x1, x2] = 1.
        H[:, x2, x1] = 1.
    return H.unsqueeze(1)  # (M, 1, L, L)


def Noise(L, amount, ntype: bool, ndist: bool, strength=(1., 0., 0.)):
    H = torch.diag_embed(sample((amount, L), ntype, ndist, strength[0])).type(torch.complex64)
    for x in range(L):
        x1 = pbc(x + 1, L)
        x2 = pbc(x + 2, L)
        disorder = sample((2, amount), ntype, ndist, torch.tensor(strength[1:])[:, None], dtype=torch.complex64)
        H[:, x, x1] = disorder[0]
        H[:, x1, x] = disorder[0].conj()
        H[:, x, x2] = disorder[1]
        H[:, x2, x] = disorder[1].conj()
    # norm = torch.sqrt(torch.mean(torch.abs(H) ** 2, dim=(1, 2)))  # (amount,)
    return H[:, None, None, :, :]   # (amount, 1, 1, L, L)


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

    L = 100

    TYPE = 'test'
    amount = 2000
    strength = (.05, .05, 0.)
    noise_dist = True  # True: normal, False: uniform
    noise_type = True  # True: times (x), False: add (+)

    # torch.manual_seed(0)

    path = 'datasets/quasi_{}_{}{}_{}'.format(L, 'x' if noise_type else '+',
                                              1 + strength[0] if noise_type else strength[0],
                                              'normal' if noise_dist else 'uniform')
    mymkdir(path)
    path = '{}/{}'.format(path, TYPE)
    mymkdir(path)

    t = time.time()

    Hs = Noise(L, amount, noise_type, noise_dist, strength)  # (amount, 1, 1, L, L)

    # Hs, norms = [], []
    # mp.set_start_method('fork', force=True)
    # pool = mp.Pool(processes=processors)
    # res = pool.imap(partial(Noise, L=L), amount * torch.ones(processors, dtype=torch.int32))
    # for (h, l) in res:
    #     Hs.append(h)
    #     norms.append(l)
    # pool.close()
    # pool.join()
    # Hs = torch.cat(Hs, dim=0).unsqueeze(1)  # (amount * processors, 1, L, L)
    # norms = torch.cat(norms, dim=0)         # (amount * processors,)

    delta_t = time.time() - t
    print(delta_t, '\n', L, Hs.shape, strength)
    f = open('{}/info.txt'.format(path), 'w')
    f.write(f'time={delta_t}\nL={L}\ndataset.shape={Hs.shape}\nstrength={strength}')
    f.close()

    # save
    torch.save(Hs, '{}/dataset.pt'.format(path))  # (amount, 1, 1, L, L)
    # torch.save(norms, '{}/norms.pt'.format(path))  # (amount,)