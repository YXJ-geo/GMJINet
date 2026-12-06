# GMJINet —— 重磁数据深度学习联合反演（多物性类别预训练 + 物理约束微调）

配套论文：

> *Deep Learning for Joint Inversion of Gravity and Magnetic Data via Multiclass
> Pre-Training and Physics-Constrained Fine-Tuning*（审稿中，GJI-26-0160）

[English README](README.md)

---

## 这个仓库是什么

论文所用的研究代码：从地表重力和磁力异常网格反演三维密度与磁化强度分布。

包含：

* 网络定义（方法主体 `MBIOVnet`，以及对比用的基线 `MIMO_VNet`）
* 收敛后的预训练权重（`weights/`，约 35 MB，脚本默认加载）
* 多物性类别**有监督预训练**
* **物理约束微调**（正演算子数据拟合 + 结构一致性 + 体平滑 + 深度加权）
* 预测、指标评估、成图脚本
* MATLAB 侧代码：物性模型生成、核矩阵、正演、传统联合反演基线（交叉梯度 + 共轭梯度）

不包含（原因）：

| 未包含 | 原因 |
|---|---|
| 合成数据集（约 132 GB、340 万个小文件）与核矩阵（单个 0.6–2.4 GB） | 体积过大；用本仓库的 MATLAB 代码可完全重新生成（见 `docs/data_format.md`） |
| 训练权重 `*.pth`（约 18 GB，含 1–80 轮全序列） | 只提交收敛那一份（见 `weights/`）；完整轮次序列可来信索取 |
| Gramian 约束与 FCM 基线代码 | 不随仓库发布；对比结果见论文 |
| 济宁、尕林格实测数据 | 实测资料不便公开再分发 |
| 论文稿件、回复信、审稿意见 | 未发表材料 |

---

## 方法概要

1. **多物性类别预训练**：在 56 × 64 × 24 网格（300 m 立方体，16.8 × 19.2 × 7.2 km）上，
   密度（5 类：0.4–0.8）与磁化强度（5 类：16–39）各输出一组逐类占用概率图，
   即多标签（逐类 sigmoid）分割，而不是单一物性回归场。
2. **物理约束微调**：用最小化

   ```
   L = w1·L_data + w2·L_struct + w3·L_smooth + w4·L_depth
   ```

   把预训练网络迁移到目标测区。`L_data` 是观测异常与正演算子预测异常
   （`d = G·m`，`G` 从 HDF5 核矩阵读取）之间的 RMSE；`L_struct` 约束重磁模型的结构一致性；
   `L_smooth` 为模型平滑；`L_depth` 为深度加权（重力 `1/z^{3/2}`，磁力 `1/z`）。
   `w2` 可随 epoch 线性衰减，实现「先结构、后数据」的退火。

细节见 [`docs/method.md`](docs/method.md)。

---

## 目录结构

```
python/
├── multiclass/        论文主线：MBIOVnet、预训练、微调、预测、评估、成图
└── synthetic_models/  三维物性模型生成器（随机游走 / 规则形体 / 部分同源）
matlab/
├── kernel_matrix/     重磁核矩阵 G（56×64×24 与旧 64×48×32）
├── forward/           逐样本正演 d = G·m
├── field_preprocess/  Surfer .grd → .mat、化极、垂向导数
└── baselines/         传统联合反演：ccg/（交叉梯度+共轭梯度）
docs/                  方法、数据格式、复现步骤
data/                  数据存放占位说明（不提交任何数据）
weights/               预训练权重（仓库内唯一的二进制文件）
```

脚本命名：`train_*` 训练、`finetune_*` 迁移微调、`predict_*` 反演成图、`evaluate_*` 指标、
`gen_*` 生成合成模型。

---

## 环境依赖

```bash
pip install -r requirements.txt
```

在装本仓库依赖前，先按 <https://pytorch.org/get-started/locally/> 安装与驱动匹配的 CUDA 版
PyTorch。实测环境为 Python 3.9 + 单卡 CUDA；无 GPU 也能跑通，但微调阶段不现实。

MATLAB（≥ R2020a）仅在需要重新生成数据或运行传统方法基线时使用。

---

## 数据

数据与核矩阵不在仓库内。代码通过两个环境变量定位本地数据（不设置则回退到原始相对路径，
因此无需改代码）：

| 变量 | 默认值 | 内容 |
|---|---|---|
| `DL_DATA_ROOT` | `../Forward_modeling` | 合成数据集、核矩阵 |
| `DL_FIELD_ROOT` | `../Fielddata` | 处理后的济宁实测数据 |

```powershell
$env:DL_DATA_ROOT  = "D:\data\DL_Inversion\Forward_modeling"
$env:DL_FIELD_ROOT = "D:\data\DL_Inversion\Fielddata"
```

```bash
export DL_DATA_ROOT=/data/DL_Inversion/Forward_modeling
export DL_FIELD_ROOT=/data/DL_Inversion/Fielddata
```

期望的目录结构与从零重新生成的完整流程见 [`docs/data_format.md`](docs/data_format.md)。

---

## 快速开始

**请在脚本所在目录内运行**——模块之间用 `from Methods import *` 这种平级导入，
这是原始工程的组织方式。

```bash
cd python/multiclass

python train_pretrain.py          # 1) 多物性类别预训练
python finetune_field.py          # 2a) 实测数据物理约束微调
python finetune_regular.py        # 2b) 规则模型测试集微调
python predict_field.py           # 3) 实测反演与成图
python predict_synthetic.py       #    合成算例反演与成图
python evaluate_testset.py        # 4) Dice / RMSE / R² / MAE
python evaluate_dice_misfit.py    #    Dice–失配权衡曲线
```

**可以跳过第一步**：`weights/` 里就是脚本按文件名加载的第 80 轮预训练权重，所以不必先跑预训练、也不必重建 132 GB 训练集就能进入后面的阶段。当然，后续每个阶段仍需它自己那份数据——正演项要核矩阵，实测算例要实测网格。

权重与图件按原工程习惯写到当前工作目录。论文图件与脚本的对应关系见
[`docs/reproduction.md`](docs/reproduction.md)。

---

## 说明与已知限制

* **这是研究代码，不是软件库**：网格尺寸、类别列表、损失权重等实验设置以常量形式写在
  每个脚本顶部，取值即论文所用值；换自己的数据需要改这些常量。
* **注释以中文为主**，与原始工程保持一致；变量与函数名为英文。
* **无绝对路径**：所有本地数据引用都通过上面两个环境变量。
* **未在作者环境之外测试过**：代码按论文运行状态发布，没有测试套件；欢迎提 issue。
* 正演约定：核矩阵为 HDF5 容器，用 `h5py` 读取后转置，以匹配模型向量的
  Fortran 序展平（`pre_d = G @ vec_F(m)`）。

---

## 状态

论文在审中。仓库在论文录用前保持 **私有**，录用后与正式版同时公开；
稿件中的「代码可获取性」声明指向本仓库。

---

## 引用与许可

引用格式见 [`CITATION.cff`](CITATION.cff)。代码采用 **MIT** 许可，见 [`LICENSE`](LICENSE)；
该许可仅覆盖代码，不涉及未随仓库分发的实测数据。
