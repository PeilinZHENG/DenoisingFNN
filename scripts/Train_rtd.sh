#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

## Parameters of GPU
gpu=2
threads=8

# Parameters of Hamiltonian
noise_s=0
L=10
dim=2
data=Chern
M=10
strength=0.01,0.01,0.002

# Parameters of FNN
NetID=m1+
z_imag=1e-3
count=51
num_layers=6
hidden_size=64,32,16,32,64
if [ $dim == 1 ]
then
  input_size=$L
else
  input_size=$(($L*$L))
fi
restr=False       # False: fc, 1: 1D NN, 2: 2D NN, 3: 1D NNN, 4: 2D NNN
diago=False       # True, False, 1: 1D NN, 2: 2D NN, 3: 1D NNN, 4: 2D NNN
bound=0.1         # initial bound
drop=0
disor=0

lfunc=RLTS        # CS, MSE, RLT, RLTS
opt=Adam
lr=1e-3
wd=0
betas=0.9,0.999
sch=StepLR
gamma=0.5
ss=50
reg=1,50,2
seed=0

epochs=501
workers=8
batchsize=32
train_bc=101
val_bc=11
print_freq=10
save_freq=50


## paths
#pretrained="models/${data}/2-layer/00/model_best.pth.tar"
#resume="models/${data}/2-layer/00/checkpoint_0100.pth.tar"


exec "${DENOISINGFNN_PYTHON:-python}" -B "$script_dir/run.py" train-rtd \
  -t "$threads" -j "$workers" -b "$batchsize" -p "$print_freq" -s "$save_freq" --epochs "$epochs" --gpu "$gpu" --seed "$seed" --M "$M" \
  --z_imag "$z_imag" --count "$count" --num_layers "$num_layers" --input_size "$input_size" --hidden_size "$hidden_size" --retH \
  --NetID "$NetID" --restr "$restr" --diago "$diago" --init_bound "$bound" --drop "$drop" --disor "$disor" --noise_s "$noise_s" \
  --dim "$dim" --data "$data" --opt "$opt" --lr "$lr" --wd "$wd" --betas "$betas" --sch "$sch" --gamma "$gamma" --ss "$ss" --noise_t \
  --lfunc "$lfunc" --reg "$reg" --strength "$strength" --train_bc "$train_bc" --val_bc "$val_bc" --noise_d "$@"



