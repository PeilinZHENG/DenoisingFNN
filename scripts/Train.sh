#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

## Parameters of GPU
gpu=3
threads=8

# Parameters of Hamiltonian
noise_s=0.0
L=100
dim=1
M=1
data=quasi_${L}_x1.05_normal

# Parameters of FNN
NetID=ir0+
z_imag=0
count=51
num_layers=6
hidden_size=64,36,16,36,64
if [ $dim == 1 ]
then
  input_size=$L
else
  input_size=$(($L*$L))
fi
restr=False       # False: fc, 1: 1D NN, 2: 2D NN, 3: 1D NNN, 4: 2D NNN
diago=False       # True, False, 1: 1D NN, 2: 2D NN, 3: 1D NNN, 4: 2D NNN
bound=1         # initial bound
drop=0
disor=0

lfunc=MSE        # CS, MSE, RLT, RLTS
opt=Adam
lr=1e-3
wd=0
betas=0.9,0.999
sch=StepLR
gamma=0.5
ss=50
reg=1,20,2
seed=0

epochs=101
workers=8
batchsize=256
print_freq=10
save_freq=10


## paths
#pretrained="models/${data}/2-layer/00/model_best.pth.tar"
#resume="models/${data}/2-layer/00/checkpoint_0100.pth.tar"


exec "${DENOISINGFNN_PYTHON:-python}" -B "$script_dir/run.py" train \
  -t "$threads" -j "$workers" -b "$batchsize" -p "$print_freq" -s "$save_freq" --epochs "$epochs" --gpu "$gpu" --seed "$seed" --M "$M" \
  --z_imag "$z_imag" --count "$count" --num_layers "$num_layers" --input_size "$input_size" --hidden_size "$hidden_size" --retH \
  --NetID "$NetID" --restr "$restr" --diago "$diago" --init_bound "$bound" --drop "$drop" --disor "$disor" --noise_s "$noise_s" \
  --dim "$dim" --data "$data" --opt "$opt" --lr "$lr" --wd "$wd" --betas "$betas" --sch "$sch" --gamma "$gamma" --ss "$ss" --noise_t \
  --lfunc "$lfunc" --reg "$reg" --bias "$@"



