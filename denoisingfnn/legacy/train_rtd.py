import argparse
import time
import warnings

import torch
from torch import nn

from .utils import *
from .fnn import FNN, RFNN, ComplexMSELoss, ComplexCSLoss, ComplexRLTLoss

warnings.filterwarnings('ignore')


parser = argparse.ArgumentParser(description="FNN")
parser.add_argument('-t', '--threads', default=8, type=int, metavar='N',
                    help='number of threads (default: 8)')
parser.add_argument('--data', type=str, metavar='DIR',
                    help='target model name')
parser.add_argument('--strength',
                    help='noise strength')
parser.add_argument('--noise_d', action='store_true',
                    help='noise distribution')
parser.add_argument('--dim', type=int, metavar='N',
                    help='Hamiltonian dimension ')
parser.add_argument('--M', type=int, default=1, metavar='N',
                    help='number of target')
parser.add_argument('-j', '--workers', default=32, type=int, metavar='N',
                    help='number of data loading workers (default: 32)')
parser.add_argument('--epochs', default=101, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('-b', '--batch_size', default=256, type=int, metavar='N',
                    help='mini-batch size (default: 256), this is the total '
                         'batch size of all GPUs on the current node when '
                         'using Data Parallel or Distributed Data Parallel')
parser.add_argument('--train_bc', default=79, type=int, metavar='N',
                    help='train batch cycle')
parser.add_argument('--val_bc', default=8, type=int, metavar='N',
                    help='validation batch cycle')
parser.add_argument('--norm', action='store_true',
                    help='loss with normalization factor')
parser.add_argument('--lfunc', default='MSE', type=str,
                    help='loss function: CS, MSE, RLT, RLTS')
parser.add_argument('--opt', default='SGD', type=str, metavar='OPT',
                    help='optimizer name')
parser.add_argument('--lr', default=1e-3, type=float,
                    metavar='LR', help='initial (base) learning rate')
parser.add_argument('--betas', default=(0.9, 0.999), metavar='M',
                    help='momentum')
parser.add_argument('--wd', default=0., type=float,
                    metavar='W', help='weight decay (default: 0.)')
parser.add_argument('--sch', default='StepLR', type=str, metavar='SCH',
                    help='lr_scheduler name')
parser.add_argument('--gamma', default=0.5, type=float,
                    help='gamma rate')
parser.add_argument('--ss', default=20, type=int,
                    help='step size')
parser.add_argument('--drop', default=0., type=float,
                    help='dropout')
parser.add_argument('--disor', default=0., type=float,
                    help='disorder')
parser.add_argument('-p', '--print-freq', default=10, type=int, metavar='N',
                    help='print frequency (default: 10)')
parser.add_argument('-s', '--save-freq', default=10, type=int, metavar='N',
                    help='save frequency (default: 10)')
parser.add_argument('--pretrained', default='', type=str,
                    help='path to pretrained checkpoint (default: none)')
parser.add_argument('--resume', default='', type=str, metavar='PATH',
                    help='path to latest checkpoint (default: none)')
parser.add_argument('--seed', default=None, type=int,
                    help='seed for initializing training. ')
parser.add_argument('--gpu', default=0, type=int,
                    help='GPU id to use.')

# additional configs:
parser.add_argument('--NetID')
parser.add_argument('--z_imag', default=1e-3, type=float,
                    help='Im(z)')
parser.add_argument('--count', type=int,
                    help='z count')
parser.add_argument('--num_layers', type=int, metavar='N')
parser.add_argument('--input_size', type=int, metavar='N')
parser.add_argument('--hidden_size')
parser.add_argument('--bias', action='store_true',
                    help='with(out) bias of the output layer')
parser.add_argument('--diago', default=False,
                    help='Diagonal h')
parser.add_argument('--restr', default=False,
                    help='Restricted t (0: False, 1: 1D, 2: 2D')
parser.add_argument('--real', action='store_true',
                    help='All parameters are real')
parser.add_argument('--noise_t', action='store_true',
                    help='noise type, True: times (x), False: add (+)')
parser.add_argument('--noise_s', default=0., type=float,
                    help='noise strength')
parser.add_argument('--init_bound', default=1., type=float,
                    help='Initial bound')
parser.add_argument('--double', action='store_true',
                    help='dtype = float / double')
parser.add_argument('--rev', action='store_true',
                    help='reverse FNN')
parser.add_argument('--retH', action='store_true',
                    help='return Hamiltonian')
parser.add_argument('--fixed', action='store_true',
                    help='fixed H0')
parser.add_argument('--reg',
                    help='regularization parameter of the last layer')


args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ['OMP_NUM_THREADS'] = str(args.threads)
os.environ['OPENBLAS_NUM_THREADS'] = str(args.threads)
os.environ['MKL_NUM_THREADS'] = str(args.threads)
os.environ['VECLIB_MAXIMUM_THREADS'] = str(args.threads)
os.environ['NUMEXPR_NUM_THREADS'] = str(args.threads)
torch.set_num_threads(args.threads)

if args.dim == 1:
    from .datagen1D import Ham, Hams, Noise
    L = args.input_size
    Ht_para = (torch.tensor([2]), (math.sqrt(5) - 1) / 2)
else:
    from .datagen2D import Ham, Hams, Noise
    L = round(math.sqrt(args.input_size))
    Ht_para = (torch.linspace(0.55, 1, args.M),)

best_loss = 1e10


def main(args):
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)

    if args.z_imag < 1e-8:
        T, n = 0.01, args.count // 2
        args.count = 2 * n
        z = 1j * (2 * torch.arange(-n, n) + 1) * torch.pi * T
        s = f'T={T}'
    else:
        E = 2
        z = torch.linspace(-E, E, args.count) + 1j * args.z_imag
        s = f'E={E}\tz_imag={args.z_imag}'
    # torch.save(z, '{}/z.pt'.format(args.path))

    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    args.f = open('{}/info.txt'.format(args.path), 'w')
    args.f.write('{}\tcount={}\tnum_layers={}\tinput_size={}\thidden_size={}\tbias={}\trev={}\tretH={}\n'.format(
        s, args.count, args.num_layers, args.input_size, args.hidden_size, args.bias[-1], args.rev, args.retH))
    args.f.write('diago={}\trestr={}\treal={}\tinit_bound={}\tdrop={}\tdisor={}\tdouble={}\tfixed={}\treg={}\n'.format(
        args.diago, args.restr, args.real, args.init_bound, args.drop, args.disor, args.double, args.fixed, args.reg))
    args.f.write('noise={}\tnorm={}\tlfunc={}\topt={}\tlr={}\tbetas={}\twd={}\tsch={}\tgamma={}\tstep_size={}\n'.format(
        args.noise, args.norm, args.lfunc, args.opt, args.lr, args.betas, args.wd, args.sch, args.gamma, args.ss))
    args.f.write('seed={}\tdim={}\tdataset={}\tdevice={}\tworkers={}\tepochs={}\tstart_epoch={}\n'.format(
        args.seed, args.dim, args.data, args.device, args.workers, args.epochs, args.start_epoch))
    args.f.write('strength={}\tbatch_size={}\ttrain_bc={}\tval_bc={}\n'.format(
        args.strength, args.batch_size, args.train_bc, args.val_bc))
    args.f.write('pretrained={}\n'.format(args.pretrained))
    args.f.write('resume={}\n\n'.format(args.resume))
    args.f.flush()

    args.loss_record = []
    args.testloss_record = []

    main_worker(args, z)

    args.f.write('\nloss={}\n'.format(args.loss_record))
    args.f.write('test loss={}\n'.format(args.testloss_record))

    args.f.close()


def main_worker(args, z):
    global best_loss
    print("Use GPU: {} for training".format(args.gpu))

    # create model
    if args.rev:
        model = RFNN(z, args.num_layers, args.input_size, args.hidden_size, args.bias, True, args.diago,
                     args.restr, args.real, args.noise, args.drop, args.disor, args.init_bound, args.double, args.fixed)
    else:
        model = FNN(z, args.num_layers, args.input_size, args.hidden_size, args.bias, True, args.diago,
                    args.restr, args.real, args.noise, args.drop, args.disor, args.init_bound, args.double, args.retH)
    print(model)
    args.f.write('{}\n\n'.format(model))
    args.f.flush()

    # load from pre-trained, before DistributedDataParallel constructor
    if args.pretrained:
        if os.path.isfile(args.pretrained):
            print("=> loading checkpoint '{}'".format(args.pretrained))
            checkpoint = torch.load(args.pretrained, map_location="cpu")
            args.start_epoch = 0
            model.load_state_dict(checkpoint['state_dict'])

            print("=> loaded pre-trained model '{}'".format(args.pretrained))
        else:
            print("=> no checkpoint found at '{}'".format(args.pretrained))

    # infer learning rate before changing batch size
    init_lr = args.lr * args.batch_size / 256

    # define loss function (criterion) and optimizer
    if args.lfunc == 'CS':
        criterion = ComplexCSLoss().to(args.device)
    elif args.lfunc == 'MSE':
        criterion = ComplexMSELoss(reduction='sum').to(args.device)
    elif args.lfunc == 'RLT':
        criterion = ComplexRLTLoss().to(args.device)
    else:
        criterion = ComplexRLTLoss(stop_eta_grad=True).to(args.device)
    regular = Regularization(*(args.reg))

    model = model.to(args.device)
    optimizer = Optimizer(args.opt, model.parameters(), lr=init_lr, weight_decay=args.wd, betas=args.betas)
    scheduler = Scheduler(args.sch, optimizer, gamma=args.gamma, step_size=args.ss)

    # optionally resume from a checkpoint
    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading checkpoint '{}'".format(args.resume))
            if args.gpu is None:
                checkpoint = torch.load(args.resume, map_location="cpu")
            else:
                # Map model to be loaded to specified single gpu.
                checkpoint = torch.load(args.resume, map_location=args.device)
            args.start_epoch = checkpoint['epoch']
            best_loss = checkpoint['best_loss']
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            print("=> loaded checkpoint '{}' (epoch {})".format(args.resume, checkpoint['epoch']))
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))

    # # jit compile model
    # compiled_model = torch.compile(model)

    Ht = Hams(*Ht_para, L)                                     # (M, 1, size, size)
    if args.double: Ht = Ht.type(torch.complex128)
    torch.save(Ht, '{}/Ht.pt'.format(args.path))
    if args.rev:
        if args.fixed:
            target = torch.zeros_like(Ht, device=args.device)  # (M, 1, size, size)
        else:
            target = Ht.to(args.device)                        # (M, 1, size, size)
    elif args.retH:
        target = Ht.to(args.device)                            # (M, 1, size, size)
    else:
        target = H2G(Ht, z).to(args.device)                    # (M, count, size, size)
    z = torch.diag_embed(z[:, None].tile(1, Ht.shape[-1]))     # (count, size, size)

    for epoch in range(args.start_epoch, args.epochs):
        # train for one epoch
        train(target, model, criterion, regular, optimizer, epoch, Ht, z, args)

        # evaluate on validation set
        val_loss = validate(target, model, criterion, regular, Ht, z, args)

        # scheduler the learning rate
        scheduler.step()

        # remember best acc@1 and save checkpoint
        is_best = val_loss <= best_loss
        best_loss = min(val_loss, best_loss)

        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'best_loss': best_loss,
            'optimizer' : optimizer.state_dict(),
        }, is_best, '{}/checkpoint.pth.tar'.format(args.path), args)
        if epoch % args.save_freq == 0:
            save_checkpoint({
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
                'best_loss': best_loss,
                'optimizer': optimizer.state_dict(),
            }, False, '{}/checkpoint_{:04d}.pth.tar'.format(args.path, epoch), args)


def genData(Ht, z, args):
    '''
        noises: (bz, 1, 1, size, size)
        Ht: (M, 1, size, size)
        z: (count, size, size)
    '''
    norms = 1.
    noises = Noise(L, args.batch_size, args.noise_t, args.noise_d, args.strength)  # (bz, 1, 1, size, size)
    if args.rev:
        if args.noise_t:
            noises = noises * Ht - Ht  # (bz, M, 1, size, size)
        data = noises.to(args.device, non_blocking=True)  # (bz, n (1), 1, size, size)
        if args.norm:
            norms = data.norm(dim=(-2, -1), keepdim=True)  # (bz, n (1), 1, 1, 1)
    elif args.noise_t:
        H = noises * Ht  # (bz, M, 1, size, size)
        data = (z - H).inverse().to(args.device, non_blocking=True)  # (bz, M, count, size, size)
        if args.norm:
            norms = (H - Ht).norm(dim=(-2, -1), keepdim=True).to(args.device, non_blocking=True)  # (bz, M, 1, 1, 1)
    else:
        data = (z - noises - Ht).inverse().to(args.device, non_blocking=True)  # (bz, M, count, size, size)
        if args.norm:
            norms = noises.norm(dim=(-2, -1), keepdim=True).to(args.device, non_blocking=True)  # (bz, 1, 1, 1, 1)
    return data, norms


def train(target, net, criterion, regular, optimizer, epoch, Ht, z, args):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    progress = ProgressMeter(args.train_bc, [batch_time, losses], prefix="Epoch: [{}]".format(epoch))
    n = len(target)

    # switch to train mode
    net.train()
    end = time.time()
    for i in range(args.train_bc):
        data, norms = genData(Ht, z, args)

        # compute output
        output = net(data)     # (bz, M, count, size, size)
        # print(output[0])
        loss = criterion(output / norms, target / norms) / args.batch_size / n / args.count
        loss = regular(loss, net, i == 0)

        # measure accuracy and record loss
        losses.update(loss.item(), data.shape[0])

        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 10.)
        optimizer.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            progress.display(i, args)

    args.loss_record.append(float(f'{losses.avg:.4e}'))


def validate(target, net, criterion, regular, Ht, z, args):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    progress = ProgressMeter(args.val_bc, [batch_time, losses], prefix='Test: ')
    n = len(target)

    # switch to evaluate mode
    net.eval()

    with torch.no_grad():
        end = time.time()
        for i in range(args.val_bc):
            data, norms = genData(Ht, z, args)

            # compute loss
            loss = criterion(net(data) / norms, target / norms) / args.batch_size / n / args.count
            loss = regular(loss, net)

            # measure accuracy and record loss
            losses.update(loss.item(), data.shape[0])

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if i % args.print_freq == 0:
                progress.display(i, args)

        print(' * Test Loss {losses.avg:.4e}'.format(losses=losses))
        args.f.write(' * Test Loss {losses.avg:.4e}\n'.format(losses=losses))
        args.f.flush()

        args.testloss_record.append(float(f'{losses.avg:.4e}'))

    return losses.avg


if __name__ == '__main__':
    args.strength = tuple(map(float, args.strength.split(',')))
    args.hidden_size = tuple(map(None_or_int, args.hidden_size.split(',')))
    if len(args.hidden_size) == 1:
        args.hidden_size = args.hidden_size[0]
    args.betas = tuple(map(float, args.betas.split(',')))
    args.diago = tuple(map(int_or_bool, args.diago.split(',')))
    if len(args.diago) == 1:
        args.diago = args.diago[0]
    args.restr = args.restr.split(',')
    for i in range(len(args.restr)):
        args.restr[i] = tuple(map(int_or_bool, args.restr[i].split('_')))
        if len(args.restr[i]) == 1: args.restr[i] = args.restr[i][0]
    if len(args.restr) == 1:
        args.restr = args.restr[0]
    else:
        args.restr = tuple(args.restr)
    args.bias = tuple([True] * (args.num_layers - 1) + [args.bias])

    if args.noise_s < 1e-8:
        args.noise = None
    else:
        args.noise = (args.noise_t, args.noise_d, args.noise_s)
    args.reg = args.reg.split(',')
    args.reg = (float(args.reg[0]), None_or_int(args.reg[1]), None_or_float(args.reg[2]))

    args.fixed = args.fixed or not args.rev
    args.data = (f"{args.data}_{L}_{'x' if args.noise_t else '+'}"
                 f"{1 + args.strength[0] if args.noise_t else args.strength[0]}_RTD_"
                 f"{'normal' if args.noise_d else 'uniform'}")

    path = 'models{}/{}'.format('R' if args.rev else '', args.data)
    mymkdir(path)
    path = '{}/{}-layer'.format(path, args.num_layers)
    mymkdir(path)
    path = '{}/{}'.format(path, args.NetID)
    mymkdir(path)
    args.path = path

    main(args)


