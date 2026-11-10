# AlphaForge 部署与短跑验收

基线为官方提交 `d0cfc27df23c60f271bc885fd43027b86b787746`。验收环境是 Windows x64、Python 3.8.20、PyTorch 2.0.1 CPU、PyQLib 0.9.6、NumPy 1.24.4、pandas 1.5.3 和 scikit-learn 1.3.2。[官方仓库](https://github.com/DulyHao/AlphaForge/tree/d0cfc27df23c60f271bc885fd43027b86b787746)

## 安装

在 AlphaForge 仓库根目录运行。PLAN 2 使用独立 `.venv`，复用 PLAN 1 的 Python 3.8.20 解释器和经 SHA-256 校验的 Gym 0.21.0 源码包。Gym 需要用锁定的 pip、setuptools 和 wheel 构建，以兼容旧版元数据。

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
$python = (Resolve-Path '..\AlphaGen\.python\cpython-3.8.20-windows-x86_64-none\python.exe').Path
uv venv --python $python .venv
uv pip install --python .venv\Scripts\python.exe --no-deps -r requirements-aff-windows.lock.txt
$gym = (Resolve-Path '..\AlphaGen\.uv-cache\gym-0.21.0.tar.gz').Path
if ((Get-FileHash $gym).Hash -ne '0fd1ce165c754b4017e37a617b097c032b8c3feb8a0394ccc8777c7c50dddff3') { throw 'Gym archive hash mismatch' }
.\.venv\Scripts\python.exe -m pip install --no-cache-dir --no-index --no-deps --no-build-isolation $gym
```

## 数据口径

沿用 PLAN 1 的 Tushare 原始日线缓存、沪深 300 成分区间、交易日历和旧代码映射。导出程序校验源清单中的原始行情与成分文件哈希。AlphaForge 上游日频入口按未复权量价读取，目标为 `VWAP[t+21] / VWAP[t+1] - 1`。因此单独派生未复权 Qlib 快照，以成交量（股）和成交额（元）计算 VWAP，并将 `$factor` 设为 1。上游入口会把成交量换算为百万股。AlphaGen 快照采用前复权量价及 `Close[t+20] / Close[t] - 1` 标签。

```powershell
.\.venv\Scripts\python.exe -m data_collection.import_tushare_snapshot --snapshot ..\AlphaGen\data\tushare-csi300 --raw ..\AlphaGen\data\tushare-csi300.work\raw --output data\tushare-csi300-raw
```

## 运行两阶段验收

种子 0，2018 年挖掘因子，2019 年验证动态组合。两段各剔除末尾 21 个交易日的特征行，使标签终点留在对应年份。短跑使用 CPU，最多三轮挖掘，每轮预测器和生成器各两轮训练，保存至多六个公式。动态组合逐日按上游规则筛选、拟合，最多使用三个因子。CPU 短跑使用 PyTorch 的 SVD 最小二乘驱动 `gelsd`，以减少复跑的数值差异。此配置用于部署验收。

```powershell
$env:ALPHAFORGE_QLIB_DIR = Join-Path $PWD 'data\tushare-csi300-raw'
$env:MPLCONFIGDIR = Join-Path $PWD 'out\mpl'
$env:MPLBACKEND = 'Agg'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -u train_AFF.py --instruments=csi300 --train_end_year=2018 '--seeds=[0]' --save_name=plan2smoke --zoo_size=6 --smoke=True
.\.venv\Scripts\python.exe -u combine_AFF.py --instruments=csi300 --train_end_year=2018 '--seeds=[0]' --save_name=plan2smoke --n_factors=3 --window=inf --smoke=True
```

`out/plan2smoke_csi300_2018_0/` 包含可独立读取的公式 CSV `csv_zoo_final.csv`、供组合入口读取的 `z_bld_zoo_final.pkl`、验证预测张量和验证指标 JSON。

默认阈值为 Rank IC `0.02` 和 Rank ICIR `0.2`。如果短跑的少量候选每天只选出一个因子，可额外运行下列诊断命令，放宽阈值以验证多因子回归路径。诊断会使用单独的输出文件名。

```powershell
.\.venv\Scripts\python.exe -u combine_AFF.py --instruments=csi300 --train_end_year=2018 '--seeds=[0]' --save_name=plan2smoke --n_factors=3 --window=inf --smoke=True --ric_thresh=-1.0 --ricir_thresh=-100.0
```
