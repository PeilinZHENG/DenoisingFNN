import argparse
import time
import warnings

import torch.nn as nn
import torch.optim

from utils import *
from fnn import FNN

warnings.filterwarnings('ignore')


parser = argparse.ArgumentParser(description="FNN")
parser.add_argument('-t', '--threads', default=8, type=int, metavar='N',
                    help='number of threads (default: 8)')
parser.add_argument('--data', metavar='DIR',
                    help='dataset name')
parser.add_argument('-j', '--workers', default=32, type=int, metavar='N',
                    help='number of data loading workers (default: 32)')
parser.add_argument('--epochs', default=101, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('-b', '--batch-size', default=4096, type=int, metavar='N',
                    help='mini-batch size (default: 4096), this is the total '
                         'batch size of all GPUs on the current node when '
                         'using Data Parallel or Distributed Data Parallel')
parser.add_argument('--opt', default='SGD', type=str, metavar='OPT',
                    help='optimizer name')
parser.add_argument('--lr', default=0.1, type=float,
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
parser.add_argument('--count', default=100, type=int,
                    help='z count')
parser.add_argument('--num_layers', type=int, metavar='N')
parser.add_argument('--input_size', type=int, metavar='N')
parser.add_argument('--hidden_size')
parser.add_argument('--diago', default=False,
                    help='Diagonal h')
parser.add_argument('--restr', default=False,
                    help='Restricted t (0: False, 1: 1D, 2: 2D')
parser.add_argument('--real', action='store_true',
                    help='All parameters are real')
parser.add_argument('--init_bound', default=1., type=float,
                    help='Initial bound')
parser.add_argument('--double', action='store_true',
                    help='dtype = float / double')


args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ['OMP_NUM_THREADS'] = str(args.threads)
os.environ['OPENBLAS_NUM_THREADS'] = str(args.threads)
os.environ['MKL_NUM_THREADS'] = str(args.threads)
os.environ['VECLIB_MAXIMUM_THREADS'] = str(args.threads)
os.environ['NUMEXPR_NUM_THREADS'] = str(args.threads)
torch.set_num_threads(args.threads)

best_acc1 = 0.


def main(args):
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)

    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    args.f = open('{}/info.txt'.format(args.path), 'w')
    args.f.write('input_size={}\tembedding_size={}\thidden_size={}\n'.format(
        args.input_size, args.embedding_size, args.hidden_size))
    args.f.write('diago={}\trestr={}\treal={}\tdouble={}\n'.format(
        args.diago, args.restr, args.real, args.double))
    args.f.write('count={}\n'.format(
        args.count))
    args.f.write('dataset={}\tseed={}\n'.format(
        args.data, args.seed))
    args.f.write('lossfunc={}\topt={}\tlr={}\tbetas={}\twd={}\tdevice={}\n'.format(
        args.loss, args.opt, args.lr, args.betas, args.wd, args.device))
    args.f.write('sch={}\tgamma={}\tstep_size={}\tinit_bound={}\tdrop={}\tdisor={}\n'.format(
        args.sch, args.gamma, args.ss, args.init_bound, args.drop, args.disor))
    args.f.write('workers={}\tepochs={}\tstart_epoch={}\tbatch_size={}\n'.format(
        args.workers, args.epochs, args.start_epoch, args.batch_size))
    args.f.write('pretrained={}\n'.format(args.pretrained))
    args.f.write('resume={}\n\n'.format(args.resume))
    args.f.flush()

    args.loss_record = []

    main_worker(args)

    args.f.write('\nloss={}\n'.format(args.loss_record))

    args.f.close()


def main_worker(args):
    global best_acc1
    print("Use GPU: {} for training".format(args.gpu))

    # create model
    z = torch.arange(args.count)
    model = FNN(z, args.num_layers, args.input_size, args.hidden_size, True, args.diago, args.restr, args.real,
                args.init_bound, args.drop, args.disor, args.double)
    print(model)
    args.f.write('{}\n\n'.format(model))
    args.f.flush()

    # load from pre-trained, before DistributedDataParallel constructor
    if args.pretrained:
        if os.path.isfile(args.pretrained):
            print("=> loading checkpoint '{}'".format(args.pretrained))
            checkpoint = torch.load(args.pretrained, map_location="cpu")
            args.start_epoch = 0
            model.load_state_dict(checkpoint['state_dict'], strict=False)

            print("=> loaded pre-trained model '{}'".format(args.pretrained))
        else:
            print("=> no checkpoint found at '{}'".format(args.pretrained))

    # infer learning rate before changing batch size
    init_lr = args.lr * args.batch_size / 256

    model = model.to(args.device)

    # define loss function (criterion) and optimizer
    criterion = nn.MSELoss().to(args.device)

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
            best_acc1 = checkpoint['best_acc1']
            model.load_state_dict(checkpoint['state_dict'], strict=False)
            optimizer.load_state_dict(checkpoint['optimizer'])
            print("=> loaded checkpoint '{}' (epoch {})"
                  .format(args.resume, checkpoint['epoch']))
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))

    # Data loading code
    traindata = torch.load('datasets/{}/train/dataset.pt'.format(args.data))
    trainlabels = torch.load('datasets/{}/train/labels.pt'.format(args.data))
    valdata = torch.load('datasets/{}/test/dataset.pt'.format(args.data))
    vallabels = torch.load('datasets/{}/test/labels.pt'.format(args.data))
    if args.double:
        traindata, valdata = traindata.type(torch.complex128), valdata.type(torch.complex128)
    tra_ds = LoadFKHamData(traindata, trainlabels, SEinit(len(traindata), scf, args.input_size))
    val_ds = LoadFKHamData(valdata, vallabels, SEinit(len(valdata), scf, args.input_size))
    tra_ldr = DataLoader(tra_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True)
    val_ldr = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    temp = 'tra_ds:{}\ttra_ldr:{}\tval_ds:{}\tval_ldr:{}'.format(len(tra_ds), len(tra_ldr), len(val_ds), len(val_ldr))
    print(temp)
    args.f.write('{}\n\n'.format(temp))
    args.f.flush()

    for epoch in range(args.start_epoch, args.epochs):
        # scheduler the learning rate
        if args.lars:
            adjust_learning_rate(optimizer, init_lr, epoch, args)
        else:
            scheduler.step()

        # train for one epoch
        train(tra_ldr, model, criterion, optimizer, epoch, args)

        # evaluate on validation set
        acc1 = validate(val_ldr, model, criterion, args)

        # remember best acc@1 and save checkpoint
        is_best = acc1 >= best_acc1
        best_acc1 = max(acc1, best_acc1)

        save_checkpoint({
            'epoch': epoch + 1,
            'Net': args.Net[:args.Net.index('_')],
            'state_dict': model.state_dict(),
            'best_acc1': best_acc1,
            'optimizer' : optimizer.state_dict(),
        }, is_best, '{}/checkpoint.pth.tar'.format(args.path), args)
        if epoch % args.save_freq == 0:
            save_checkpoint({
                'epoch': epoch + 1,
                'Net': args.Net[:args.Net.index('_')],
                'state_dict': model.state_dict(),
                'best_acc1': best_acc1,
                'optimizer': optimizer.state_dict(),
            }, False, '{}/checkpoint_{:04d}.pth.tar'.format(args.path, epoch), args)


def train(tra_ldr, model, criterion, optimizer, epoch, args):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    items = [batch_time, losses, top1]
    progress = ProgressMeter(len(tra_ldr), items, prefix="Epoch: [{}]".format(epoch))

    # switch to train mode
    model.train()

    end = time.time()
    for i, (images, target) in enumerate(tra_ldr):
        if not args.fixz:
            model.z = target[1].to(args.device, non_blocking=True)
            target = target[0]
        target = classes(target, args.output_size, args.origin_classes, args.double)

        images = images.to(args.device, non_blocking=True)
        target = target.to(args.device, non_blocking=True)

        # compute output
        output = model(images)
        # print(output[0])
        output = LossPrepro(output, args.loss, args.scale)
        loss = criterion(output, target)

        # measure accuracy and record loss
        acc1 = accuracy(output, target, topk=(1,))
        losses.update(loss.item(), images.size(0))
        top1.update(acc1[0], images.size(0))

        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 10.)
        optimizer.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            progress.display(i, args)

    args.loss_record.append(float('{:.4e}'.format(losses.avg)))


def validate(val_ldr, model, criterion, args):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    progress = ProgressMeter(
        len(val_ldr),
        [batch_time, losses, top1],
        prefix='Test: ')

    # switch to evaluate mode
    model.eval()

    with torch.no_grad():
        end = time.time()
        for i, (images, target) in enumerate(val_ldr):
            if not args.fixz:
                model.z = target[1].to(args.device, non_blocking=True)
                target = target[0]
            if args.data.endswith('MNIST'):
                images = image2G(images, args.input_size, args.adj, z=model.z.cpu() if args.Net.endswith('-') else None,
                                 double=args.double)
            target = classes(target, args.output_size, args.origin_classes, args.double)

            images = images.to(args.device, non_blocking=True)
            target = target.to(args.device, non_blocking=True)

            # compute output
            output = model(images)
            output = LossPrepro(output, args.loss, args.scale)
            loss = criterion(output, target)

            # measure accuracy and record loss
            acc1 = accuracy(output, target, topk=(1,))
            losses.update(loss.item(), images.size(0))
            top1.update(acc1[0], images.size(0))

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if i % args.print_freq == 0:
                progress.display(i, args)

        print(' * Acc@1 {top1.avg:.3f}'.format(top1=top1))
        args.f.write(' * Acc@1 {top1.avg:.3f}\n'.format(top1=top1))
        args.f.flush()

        args.accuracy_record.append(top1.avg)

    return top1.avg


if __name__ == '__main__':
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
    try:
        args.entanglement = int(args.entanglement)
        args.full = True
    except:
        try:
            args.entanglement = int(float(args.entanglement))
            args.full = False
        except:
            args.entanglement = False

    path = 'models/{}'.format(args.data)
    mymkdir(path)
    path = '{}/{}'.format(path, args.Net)
    mymkdir(path)
    args.path = path

    main(args)


