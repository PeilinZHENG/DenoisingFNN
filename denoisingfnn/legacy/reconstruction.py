from torch import nn
from .utils import *
from .fnn import FNN, RFNN, ComplexMSELoss

threads = 8
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ['OMP_NUM_THREADS'] = str(threads)
os.environ['OPENBLAS_NUM_THREADS'] = str(threads)
os.environ['MKL_NUM_THREADS'] = str(threads)
os.environ['VECLIB_MAXIMUM_THREADS'] = str(threads)
os.environ['NUMEXPR_NUM_THREADS'] = str(threads)
torch.set_num_threads(threads)

torch.manual_seed(4396)
torch.autograd.set_detect_anomaly(True)

# parameters
L = 80
dim = 1
z_imag = 1e-3
count = 20
num_layers = 6
input_size = L if dim == 1 else L * L
hidden_size = (64, 36, 16, 36, 64)
restr = False  # False: fc, 1: 1D NN, 2: 2D NN, 3: 1D NNN, 4: 2D NNN
diago = False  # True, False, 1: 1D NN, 2: 2D NN, 3: 1D NNN, 4: 2D NNN
noise = (True, True, 0.05)
init_bound = 1  # initial bound
drop = 0
disor = 0
real = False
double = True
rev = False
retH = True
fixed = True

opt = 'Adam'
lr = 1e-2
wd = 0
betas = 0.9, 0.999
sch = 'StepLR'
gamma = 0.5
ss = 200
seed = 0

epochs = 1001

if dim == 1:
    from .datagen1D import Ham
    Ht_para = (2, (math.sqrt(5) - 1) / 2)
else:
    from .datagen2D import Ham
    Ht_para = (0.75,)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if count <= 1:
        z = torch.tensor([0.], device=device) + 1j * z_imag
    else:
        z = torch.linspace(-2, 2, count, device=device) + 1j * z_imag
    if rev:
        model = RFNN(z, num_layers, input_size, hidden_size, True, diago, restr, real, noise, drop, disor,
                     init_bound, double, fixed)
    else:
        model = FNN(z, num_layers, input_size, hidden_size, True, diago, restr, real, noise, drop, disor,
                    init_bound, double, retH)
    print(z.cpu().numpy())
    print(model)

    # define loss function (criterion) and optimizer
    criterion = ComplexMSELoss(reduction='sum').to(device)

    model = model.to(device)
    optimizer = Optimizer(opt, model.parameters(), lr=lr, weight_decay=wd, betas=betas)
    scheduler = Scheduler(sch, optimizer, gamma=gamma, step_size=ss)

    # data and target
    Ht = Ham(*Ht_para, L).to(device)   # (size, size)
    if double: Ht = Ht.type(torch.complex128)
    Gt = H2G(Ht, z)        # (count, size, size)
    target = Ht if (rev or retH) else Gt

    for epoch in range(epochs):
        model.train()

        # compute gradient and do SGD step
        optimizer.zero_grad()
        if rev:
            loss = criterion(model(Ht), target)
            # loss.backward()
        else:
            loss = criterion(model(Gt), target)
        loss = loss / count
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()

        # scheduler the learning rate
        # scheduler.step()

        if epoch % 10 == 0:
            print('Epoch %d, Loss %.4e' % (epoch, loss.item()))


if __name__ == '__main__':
    main()
