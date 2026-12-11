# DenoisingFNN 的 Chern 探针实验

`probe_experiment.py` 在有限能窗内比较固定双探针、由多个探针对组成的集体读出，以及带可训练辅助格点的双探针。三者都以干净 Chern 晶格耦合到理想双探针时的 2×2 格林函数为参考。四个测试参数 κ = 0.625、0.725、0.825、0.925 均位于十个训练参数之间。原有 `train.py` 和 `train_rtd.py` 仍可用于复现哈密顿量重建实验。

## 笔记本复现

新入口需要 Python 3.10 或更新版本和 NumPy。以下命令复现包含输入在位能误差的本地实验。20 个优化步只用于比较少量辅助耦合参数，使用 CPU 即可。

```bash
python -m pip install numpy
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B probe_experiment.py --seed 20261213 --steps 20 --test-devices 32 \
  --test-inputs 24 --frequencies 7 --input-onsite-noise 0.01 \
  --output results/probe_laptop.json
```

PowerShell 用户先运行 `$env:OPENBLAS_NUM_THREADS='1'`，然后把 `python -B probe_experiment.py` 及其参数放在一行执行。`--steps 0` 跳过辅助层优化。`--readout-copies 1` 跳过集体读出。`--readout-gap 2` 给非对称读出模式增加能量偏移。默认值为零，此时各探针对通过同一个输入晶格连接。

## 服务器上扩大验证

从仓库根目录执行。下列命令对每种工况使用同一组伪随机种子，以便对比噪声条件。默认格点边长为 10。这个扫描无需 GPU。需要更高统计精度时，可增加 `--test-devices`，并用额外的 `--seed` 重复执行。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

for case in independent gapped common narrower; do
  extra=()
  case "$case" in
    gapped) extra=(--readout-gap 2) ;;
    common) extra=(--device-common-readout-noise 0.03) ;;
    narrower) extra=(--eta 0.10) ;;
  esac
  python -B probe_experiment.py --seed 20261213 --test-devices 128 \
    --test-inputs 64 --frequencies 9 --input-onsite-noise 0.01 \
    "${extra[@]}" --output "probe_runs/${case}.json" || exit 1
done
```

`probe_runs/` 中的四份 JSON 足够进行后续分析。增加 `--steps 60 --train-devices 8 --train-inputs 12` 可以同时比较可训练辅助层。运行器先缓存投影到各个探针模式后的输入格林函数，优化时只求小矩阵的逆。测试样本数控制对输入无序的采样，测试器件数控制对固定制造偏差的采样。增大晶格会提高稠密对角化的时间和内存开销。

## 噪声和误差的含义

每台模拟器件的参数扰动抽取一次，在所有输入、频点和 κ 上保持固定。同一个输入扰动向量用于扫不同的 κ，因此变化量的误差可以直接衡量信号保真度。各种结构共用含噪输入，集体读出的第一份探针对与固定探针共享物理扰动。训练样本与测试样本使用独立种子流。

- 输入最近邻、次近邻的相对高斯标准差默认为 0.05、0.01。`--input-onsite-noise` 另加绝对在位能误差。探针耦合和已安装的辅助跃迁默认有 1% 乘性噪声。读出块的在位能、探针对内部的跃迁及辅助格点的在位能有绝对标准差 0.01。能量以干净晶格的单位跃迁为单位。
- 集体读出把四份物理探针对的对称组合当作两个逻辑探针。每份探针对仍有独立的器件误差，已安装的探针对间跃迁也加噪。`--device-common-readout-noise` 在独立误差之外，对所有读出格点加同一个随机在位能偏差。由于这是同一台器件内部的共模误差，增加副本无法将它平均掉。
- 集体读出使用更多物理格点与输入耦合，输入到逻辑模式的标称耦合强度保持相同。读出投影本身按已知的等幅模式计算。实验针对有限能窗的响应，测量权重误差、拓扑量及真实器件性能需要单独检验。

`fixed_probe`、`collective_probe` 和 `auxiliary.trained` 都包含每种噪声组合下的结果。`relative_rms` 是相对干净参考的归一化矩阵 RMS 误差。`relative_kappa_delta_rms` 用相邻两个 κ 之间的响应差计算同样的误差，直接检测信号是否被压成常数。`paired_*` 给出全噪声条件下逐器件的 RMS 误差差，负值表示改善。Bootstrap 区间在同一组测试输入上重采样器件，其解释限于给定的输入样本集与模拟噪声模型。
