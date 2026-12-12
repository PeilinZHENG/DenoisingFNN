"""Add a singleton axis to the historical quasi-100 dataset files in place."""

import torch


def main():
    data = f'quasi_100_x1.05_normal'
    traindata = torch.load('datasets/{}/train/dataset.pt'.format(data)).unsqueeze(1)
    valdata = torch.load('datasets/{}/test/dataset.pt'.format(data)).unsqueeze(1)
    print(traindata.shape, valdata.shape)
    torch.save(traindata, 'datasets/{}/train/dataset.pt'.format(data))
    torch.save(valdata, 'datasets/{}/test/dataset.pt'.format(data))


if __name__ == "__main__":
    main()
