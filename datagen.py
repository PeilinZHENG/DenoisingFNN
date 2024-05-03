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


def Ham(k, L):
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
            H[ny, n] = H[ny, n] + 1. + (-1) ** y * (1 - k)
            H[n, ny] = H[n, ny] + 1. + (-1) ** y * (1 - k)
            H[n1, n] = H[n1, n] + 1j * (-1) ** y * k / 2
            H[n, n1] = H[n, n1] - 1j * (-1) ** y * k / 2
            H[n2, n] = H[n2, n] - 1j * (-1) ** y * k / 2
            H[n, n2] = H[n, n2] + 1j * (-1) ** y * k / 2
    return H


def Noise(k, L, strength=(1., 0., 0.)):
    H = torch.diag_embed((2 * torch.rand(L ** 2) - 1) * strength[0]).type(torch.complex64)
    for x in range(L):
        for y in range(L):
            n = l2c(x, y, L)
            nx = l2c(x + 1, y, L)
            ny = l2c(x, y + 1, L)
            n1 = l2c(x + 1, y + 1, L)
            n2 = l2c(x + 1, y - 1, L)
            disorder = (2 * torch.rand(2) - 1) * strength[1]
            H[nx, n] = H[nx, n] + (-1) ** y + disorder[0]
            H[n, nx] = H[n, nx] + (-1) ** y + disorder[0]
            H[ny, n] = H[ny, n] + 1. + (-1) ** y * (1 - k) + disorder[1]
            H[n, ny] = H[n, ny] + 1. + (-1) ** y * (1 - k) + disorder[1]
            disorder = (2 * torch.rand(2) - 1) * strength[2]
            H[n1, n] = H[n1, n] + 1j * (-1) ** y * k / 2 + disorder[0]
            H[n, n1] = H[n, n1] - 1j * (-1) ** y * k / 2 + disorder[0]
            H[n2, n] = H[n2, n] - 1j * (-1) ** y * k / 2 + disorder[1]
            H[n, n2] = H[n, n2] + 1j * (-1) ** y * k / 2 + disorder[1]
    return H