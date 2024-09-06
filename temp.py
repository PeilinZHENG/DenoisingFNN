import torch
# import os
#
# os.environ['CUDA_VISIBLE_DEVICES'] = '1'


# @torch.compile
# def foo(X, Y):
#     Z = X + Y
#     return Z
#
# X = torch.zeros(10, dtype=torch.float64)
# Y = torch.zeros(10, dtype=torch.float64)
# print(foo(X, Y))

data = f'quasi_100_x1.05_normal'
traindata = torch.load('datasets/{}/train/dataset.pt'.format(data)).unsqueeze(1)
valdata = torch.load('datasets/{}/test/dataset.pt'.format(data)).unsqueeze(1)
print(traindata.shape, valdata.shape)
torch.save(traindata, 'datasets/{}/train/dataset.pt'.format(data))
torch.save(valdata, 'datasets/{}/test/dataset.pt'.format(data))