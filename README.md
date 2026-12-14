# DenoisingFNN

从仓库根目录运行 `python scripts/run.py probe`，可在有限能窗内比较固定双探针、集体读出及带可训练辅助格点的双探针。三者都以干净 Chern 晶格耦合到理想双探针时的 2×2 格林函数为参考。四个测试参数 κ = 0.625、0.725、0.825、0.925 均位于十个训练参数之间。

[研究计划](research/plan.md)列出了后续数值实验、阶段验收标准和本机与 V100 的算力分工。

## 换行符说明

仓库通过根目录的 `.gitattributes` 统一文本文件为 LF，减少 Windows 与 Linux 间因换行符差异导致的“伪变更”。

## 代码结构

| 位置 | 内容 |
|---|---|
| [scripts/](scripts/) | 统一任务入口、历史训练配置和探针对照扫描。 |
| [denoisingfnn/probe/](denoisingfnn/probe/) | NumPy 探针实验。`physics.py` 生成晶格和输入无序并计算投影格林函数，`readout.py` 和 `collective.py` 构造器件与读出，`metrics.py` 计算误差与配对统计，`experiment.py` 组织对照。 |
| [denoisingfnn/legacy/](denoisingfnn/legacy/) | PyTorch 哈密顿量重建实验，包括模型、数据生成、训练、评估和绘图。 |

## 任务入口

| 命令 | 用途 |
|---|---|
| `python scripts/run.py probe --help` | 查看探针实验参数。 |
| `bash scripts/probe_sweep.sh [输出目录]` | 运行四组探针对照，默认将 JSON 写入仓库的 `probe_runs/`。 |
| `python scripts/run.py probe-auxiliary --help` | 查看带噪辅助层的单卡训练和校准对照参数。 |
| `python scripts/run.py probe-drift --help` | 扫描校准后的器件漂移和读数噪声。 |
| `python scripts/run.py probe-drift-auxiliary --help` | 用同一漂移工况比较固定探针和带噪辅助层训练。 |
| `bash scripts/Train.sh` 或 `bash scripts/Train_rtd.sh` | 使用原有的离线或在线训练配置。 |
| `python scripts/run.py train --help` 或 `python scripts/run.py train-rtd --help` | 查看历史训练参数，用于自定义配置。 |
| `python scripts/run.py generate-1d` 或 `python scripts/run.py generate-2d` | 按历史配置生成一维或二维数据。 |
| `python scripts/run.py evaluate`、`visualize` 或 `reconstruct` | 按对应模块内的配置评估、绘图或重建。 |
| `python scripts/run.py migrate-dataset` | 执行历史迁移，对指定的旧数据文件原地加一个维度。 |

历史实验使用仓库根目录下的 `datasets/`、`models/` 和 `modelsR/`。启动前请使用已安装 PyTorch 的环境。Bash 脚本默认使用当前环境的 `python`，也可通过 `DENOISINGFNN_PYTHON` 指定解释器。历史训练脚本末尾可附加参数来覆盖配置，例如 `bash scripts/Train.sh --gpu 0`。Notebook 或自定义代码可从 `denoisingfnn.legacy.fnn` 导入 `FNN`，从 `denoisingfnn.legacy.datagen2D` 导入 `Ham`。

从其他目录运行时，给出 `scripts/run.py` 或 Bash 脚本的路径即可。探针的相对 `--output` 路径和扫描脚本显式指定的相对输出目录均以调用处的工作目录为准。

## Chern 探针实验

### 笔记本复现

探针实验需要 Python 3.10 或更新版本和 NumPy。以下命令复现包含输入在位能误差的本地实验。20 个优化步只用于比较少量辅助耦合参数，使用 CPU 即可。

```bash
python -m pip install numpy
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B scripts/run.py probe --seed 20261213 --steps 20 --test-devices 32 \
  --test-inputs 24 --frequencies 7 --input-onsite-noise 0.01 \
  --output results/probe_laptop.json
```

PowerShell 用户先运行 `$env:OPENBLAS_NUM_THREADS='1'`，然后把 `python -B scripts/run.py probe` 及其参数放在一行执行。`--steps 0` 跳过辅助层优化。`--readout-copies 1` 跳过集体读出。`--readout-gap 2` 给非对称读出模式增加能量偏移。默认值为零，此时各探针对通过同一个输入晶格连接。

### 服务器上扩大验证

从仓库根目录运行扫描脚本。四种工况使用同一组伪随机种子，以便比较噪声条件。默认格点边长为 10，使用 CPU 即可。

```bash
bash scripts/probe_sweep.sh
```

`probe_runs/` 中的四份 JSON 可用于后续分析。通过 `python scripts/run.py probe` 自定义单轮实验时，可增加 `--test-devices`，并用额外的 `--seed` 重复执行。增加 `--steps 60 --train-devices 8 --train-inputs 12` 可以同时比较可训练辅助层。运行器先缓存投影到各个探针模式后的输入格林函数，优化时只求小矩阵的逆。测试样本数控制对输入无序的采样，测试器件数控制对固定制造偏差的采样。增大晶格会提高稠密对角化的时间和内存开销。

### 用已知输入校准读出

以下 CPU 命令在共模在位能偏差的标准差为 0.03 时，比较固定双探针与四对探针的校准效果。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B scripts/run.py probe --seed 20261213 --test-devices 128 \
  --test-inputs 64 --frequencies 9 --input-onsite-noise 0.01 \
  --device-common-readout-noise 0.03 --calibration-inputs 1 \
  --output probe_runs/calibration/common_one_20261213.json
```

每台器件在已知 κ = 0.775 上测量两端口响应，使用与四个测试 κ 独立的参考输入无序。器件的制造偏差在校准和测试之间固定。校准用标称与实测的逆格林函数之差拟合一个实标量或一个实对称 2×2 矩阵，将拟合值加到测试响应的逆矩阵上后再求逆。`calibration` 记录两种方案的误差、器件配对结果与拟合偏移。将 `--calibration-inputs` 改为 16，可用同一个已知 κ 下的 16 份独立无序输入做校准。相同种子下，第一份参考输入相同。

### 带噪辅助层的 CUDA 先导实验

下面的命令使用 PyTorch 自动微分，在单张 CUDA GPU 上分别训练 2 和 16 个辅助格点。两个宽度与固定双探针共用测试器件、输入无序和已知 κ 的校准输入。训练损失同时衡量干净响应、矩阵校准后的全噪声响应，以及响应随 κ 的变化。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B scripts/run.py probe-auxiliary --device cuda --seed 20261213 --steps 40 \
  --output probe_runs/auxiliary_pilot/cuda_20261213.json
```

使用 `--device cpu` 和另一个输出文件可复现 CPU 对照。JSON 记录逐器件误差、校准后配对改变量、优化循环耗时和 CUDA 张量峰值显存。晶格对角化、投影缓存与留出测试使用 NumPy，计时覆盖 PyTorch 优化循环。

### 校准后漂移

以下命令分别复现一组 CPU 漂移扫描和一组本机 CUDA 辅助层对照。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B scripts/run.py probe-drift --seed 20261213 \
  --output probe_runs/drift/seed_20261213.json
python -B scripts/run.py probe-drift-auxiliary --device cuda --seed 20261220 \
  --output probe_runs/drift_auxiliary/cuda_20261220.json
```

CPU 扫描比较冻结与当期矩阵校准、逆响应的去迹和频率差，以及利用干净 Chern 响应族联合拟合 κ 和末层偏移。GPU 对照对固定探针和 2、8、16 格点使用同一批器件、输入与测量噪声，并分别比较冻结矩阵和联合拟合。已存在的 JSON 可保留，复现时可用新的输出文件。[本机实验结果](research/drift-results.md)

### 扫频内时变漂移

在 CPU 上运行下面的对照。三个拟合使用相同的复数两端口读数，分别允许常量偏移、随扫频时间线性变化的共模、以及任意逐频点变化的共模。每次测试和当期校准使用独立扫频轨迹，各测试 κ 的晶格无序也独立。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B scripts/run.py probe-drift --seed 20261310 --test-devices 64 --test-inputs 24 \
  --test-kappas 0.5925 0.6975 0.8125 0.9475 --eta 0.25 \
  --scenarios static mixed_typical mixed_hard --sweep-common-drift 0.03 --sweep-process random_walk \
  --fit-common-drift linear per_frequency --independent-sweeps --independent-kappa-noise \
  --output probe_runs/drift_robust/walk25_seed_20261310.json
```

`--staggered-onsite 0.03` 可在真实晶格中加入拟合模板缺失的交错在位能，同时保存使用正确模型的诊断拟合。[时变漂移与模型失配结果](research/sweep-robustness.md)

### 噪声和误差的含义

每台模拟器件的参数扰动抽取一次，在所有输入、频点和 κ 上保持固定。同一个输入扰动向量用于扫不同的 κ，因此变化量的误差可以直接衡量信号保真度。各种结构共用含噪输入，集体读出的第一份探针对与固定探针共享物理扰动。训练样本与测试样本使用独立种子流。

- 输入最近邻、次近邻的相对高斯标准差默认为 0.05、0.01。`--input-onsite-noise` 另加绝对在位能误差。探针耦合和已安装的辅助跃迁默认有 1% 乘性噪声。读出块的在位能、探针对内部的跃迁及辅助格点的在位能有绝对标准差 0.01。能量以干净晶格的单位跃迁为单位。
- 集体读出把四份物理探针对的对称组合当作两个逻辑探针。每份探针对仍有独立的器件误差，已安装的探针对间跃迁也加噪。`--device-common-readout-noise` 在独立误差之外，对所有读出格点加同一个随机在位能偏差。由于这是同一台器件内部的共模误差，增加副本无法将它平均掉。
- 集体读出使用更多物理格点与输入耦合，输入到逻辑模式的标称耦合强度保持相同。读出投影本身按已知的等幅模式计算。实验针对有限能窗的响应，测量权重误差、拓扑量及真实器件性能需要单独检验。

`fixed_probe`、`collective_probe` 和 `auxiliary.trained` 都包含每种噪声组合下的结果。`relative_rms` 是相对干净参考的归一化矩阵 RMS 误差。`relative_kappa_delta_rms` 用相邻两个 κ 之间的响应差计算同样的误差，直接检测信号是否被压成常数。`paired_*` 给出全噪声条件下逐器件的 RMS 误差差，负值表示改善。Bootstrap 区间在同一组测试输入上重采样器件，其解释限于给定的输入样本集与模拟噪声模型。
