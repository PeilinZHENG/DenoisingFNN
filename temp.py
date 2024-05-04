import torch
import os

os.environ['CUDA_VISIBLE_DEVICES'] = '1'


# @torch.compile
def foo(X, Y):
    Z = X + Y
    return Z

X = torch.zeros(10, dtype=torch.float64)
Y = torch.zeros(10, dtype=torch.float64)
print(foo(X, Y))