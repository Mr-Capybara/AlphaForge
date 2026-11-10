# AlphaForge Linux 运行说明

## 重建环境

从本仓库根目录在 Bash 中运行。Ubuntu 22.04 x86_64 使用 Python 3.8.20，由 uv 0.13.7 安装。Gym 0.21.0 需要用固定的旧版工具构建，下载后先校验源码包。

```bash
mkdir -p .uv-cache
python3 -m pip install --target .uv-cache/bootstrap uv==0.13.7
uv_bin="$PWD/.uv-cache/bootstrap/bin/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.python" UV_CACHE_DIR="$PWD/.uv-cache/packages"
"$uv_bin" python install 3.8.20 --no-bin
"$uv_bin" venv --python 3.8.20 .venv
"$uv_bin" pip install --python .venv/bin/python pip==23.0.1 setuptools==65.5.0 wheel==0.38.4

gym="$PWD/.uv-cache/gym-0.21.0.tar.gz"
curl -fsSL 'https://files.pythonhosted.org/packages/4b/48/920cea66177b865663fde5a9390a59de0ef3b642ad98106ac1d8717d7005/gym-0.21.0.tar.gz' -o "$gym"
printf '%s  %s\n' 0fd1ce165c754b4017e37a617b097c032b8c3feb8a0394ccc8777c7c50dddff3 "$gym" | sha256sum -c -
.venv/bin/python -m pip install --no-deps --no-build-isolation "$gym"
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu118 -r requirements-linux.lock.txt
.venv/bin/python -m pip check
```

Linux 锁保留原核心版本，移除 Windows 专用的 `win32_setctime`，并将 Linux 安装源无法取得的 `simplejson==4.2.0` 改为 `4.1.2`。PyQLib 的 Linux 依赖也一并锁定。

## CPU 验收

```bash
export ALPHAFORGE_QLIB_DIR="$PWD/data/tushare-csi300-raw"
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/out/mpl" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for run in plan3smoke plan3smoke_repeat; do
  .venv/bin/python -u train_AFF.py --instruments=csi300 --train_end_year=2018 '--seeds=[0]' --save_name="$run" --zoo_size=6 --smoke=True
  .venv/bin/python -u combine_AFF.py --instruments=csi300 --train_end_year=2018 '--seeds=[0]' --save_name="$run" --n_factors=3 --window=inf --smoke=True
done
.venv/bin/python -u combine_AFF.py --instruments=csi300 --train_end_year=2018 '--seeds=[0]' --save_name=plan3smoke --n_factors=3 --window=inf --smoke=True --ric_thresh=-1.0 --ricir_thresh=-100.0
```

每个运行目录包含公式 CSV、组合所读的 pickle、验证预测张量和验证 JSON。放宽阈值的诊断写入带阈值后缀的独立产物。

## 正式入口和 GPU

从能访问 NVIDIA 设备的服务器终端执行。先用 `nvidia-smi` 选择可用卡，然后用 `CUDA_VISIBLE_DEVICES` 限定本进程可见的卡。PyTorch 在限定后从逻辑编号 0 开始。旧参数 `--cuda` 继续可用，表示进程可见范围内的逻辑编号；显式 `--device` 优先。

```bash
export CUDA_VISIBLE_DEVICES=0
.venv/bin/python -c 'import torch; x = torch.eye(2, device="cuda:0"); assert torch.equal(x @ x, x); print(torch.cuda.get_device_name(0))'
```

正式挖掘和组合传入相同的 `--device=cuda:0`、`--qlib_dir`（也可共用 `ALPHAFORGE_QLIB_DIR`）、`--instruments`、`--train_end_year`、`--seeds` 和 `--save_name`，组合读取对应挖掘产物。缓存按快照路径、清单及设备分开。正式入口会读取训练、验证、测试三段；现有快照截至 2023-01-13，默认 `--train_end_year=2020` 要求完整 2022 测试段以及其后 30 个交易日缓冲，现有数据无法覆盖。迁移预检使用 `--train_end_year=2018`。

Windows 的 `out/` 和 AlphaGen 原始 Tushare 缓存尚未迁入。直接使用已迁入的未复权快照可完成 CPU 验收。需要从冻结原始数据重建时，先补齐 AlphaGen 的 `data/tushare-csi300.work/raw/`，然后用 [原始快照派生说明](REPRODUCING_PLAN2.md) 的参数调用 `.venv/bin/python -m data_collection.import_tushare_snapshot`，使用独立输出目录。

短跑挖掘使用 222 个特征日，验证使用 223 个特征日，最后一个标签分别在 2018 和 2019 年内结束。正式挖掘仍沿用上游未在切分尾部截断标签的逻辑，因此训练尾部的标签可能进入验证年份。动态组合依旧仅用滞后 21 个交易日后可用的标签拟合。正式对照前须统一切分边界。
