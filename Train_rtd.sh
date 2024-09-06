## Parameters of GPU
gpu=5
threads=8

# Parameters of Hamiltonian
noise_s=0
L=100
dim=1
data=quasi
strength=0.05,0.05,0.

# Parameters of FNN
NetID=0+
z_imag=1e-3
count=51
num_layers=2
hidden_size=64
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

opt=Adam
lr=1e-4
wd=0
betas=0.9,0.999
sch=StepLR
gamma=0.5
ss=50
seed=0

epochs=501
workers=8
batchsize=256
train_bc=79
val_bc=8
print_freq=10
save_freq=50


## paths
#pretrained="models/${data}/2-layer/00/model_best.pth.tar"
#resume="models/${data}/2-layer/00/checkpoint_0100.pth.tar"


source activate
#source /opt/anaconda3/etc/profile.d/conda.sh
conda activate pytorch2


python train_rtd.py \
  -t $threads -j $workers -b $batchsize -p $print_freq -s $save_freq --epochs $epochs --gpu $gpu --seed $seed --M $M \
  --z_imag $z_imag --count $count --num_layers $num_layers --input_size $input_size --hidden_size $hidden_size \
  --NetID $NetID --restr $restr --diago $diago --init_bound $bound --drop $drop --disor $disor --noise_s $noise_s \
  --dim $dim --data $data --opt $opt --lr $lr --wd $wd --betas $betas --sch $sch --gamma $gamma --ss $ss --noise_t \
  --strength $strength --train_bc $train_bc --val_bc $val_bc --noise_d --retH --double



