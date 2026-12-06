# Released network parameters

`weights/` holds the network parameters referenced by the fine-tuning and prediction
scripts. These are the only binary artefacts in this repository (~92 MB in total);
datasets and kernel matrices are not distributed.

| File | Stage | Architecture | Size | Produced by | Loaded by |
|---|---|---|---|---|---|
| `Param_MBIOVnet_变物性数据集_注意力80.pth` | pre-trained (epoch 80) | `MBIOVnet(nla='none', 5, 5)` | 21.9 MB | `train_pretrain.py` | `finetune_regular.py`, `finetune_regular_vnet.py`, `predict_synthetic.py` (default branch), `gen_regular_models.py` |
| `Param_MIMOVnet_变物性数据集_注意力80.pth` | pre-trained (epoch 80), baseline | `MIMO_VNet(nla='none', 5, 5)` | 13.4 MB | `train_pretrain.py` | `finetune_regular_vnet.py`, `predict_synthetic.py` (baseline branch) |
| **`合成_迁移微调REGS-2000-25w2.pth`** | physics-fine-tuned on synthetic models | `MBIOVnet(nla='none', 5, 5)` | 21.9 MB | `finetune_regular.py` (2000 epochs, w2 = 25) | `predict_synthetic.py` (physics branch) — **reproduces Table 1, P-GMJINet** |
| `合成_迁移微调REGS-newcenter.pth` | physics-fine-tuned, later run | `MBIOVnet(nla='none', 5, 5)` | 21.9 MB | `finetune_regular.py` (current default output name) | `gen_regular_models.py` |
| `合成_迁移微调REGS_VNet.pth` | physics-fine-tuned, baseline network | `MIMO_VNet(nla='none', 5, 5)` | 13.4 MB | `finetune_regular_vnet.py` | `predict_synthetic.py` (VNet branch) |

All five were verified to load with `load_state_dict` against this repository's network
definitions (323 parameter tensors for `MBIOVnet`, 172 for `MIMO_VNet`).

## Reproducing the paper's synthetic-table rows

The paper's Table 1 (partially homologous model combination) is reproduced by
`python/multiclass/predict_synthetic.py`, which builds the synthetic model and the noisy
anomalies internally (noise seeds 1 and 2, 1 % of the maximum amplitude).

| Row | Weight to use | Dice: consistent | Dice: density | Dice: magnetization | Gravity misfit (mGal) | Magnetic misfit (nT) |
|---|---|---|---|---|---|---|
| **D-GMJINet**, paper | `Param_MBIOVnet_变物性数据集_注意力80.pth` | 0.708 | 0.686 | 0.749 | 0.567 | 135.929 |
| D-GMJINet, reproduced | same | 0.7076 | 0.6864 | 0.7490 | 0.5668 | 135.9287 |
| **P-GMJINet**, paper | `合成_迁移微调REGS-2000-25w2.pth` | 0.733 | 0.708 | 0.769 | 0.240 | 82.644 |
| P-GMJINet, reproduced | same | 0.7330 | 0.7084 | 0.7689 | **0.2359** | 82.6437 |

The data-driven row matches to all printed digits. The physics-constrained row matches on
four of five numbers; the gravity misfit reproduces as 0.236 rather than the 0.240 printed
in the table — a minor difference that should be confirmed against the run that produced
the manuscript.

```python
import torch
from MBIOVnet import MBIOVnet

model = MBIOVnet(nla='none', num_classes_grav=5, num_classes_mag=5)
model.load_state_dict(torch.load('weights/合成_迁移微调REGS-2000-25w2.pth',
                                 map_location='cpu'))
model.eval()
```

The scripts resolve this folder from their own location
(`_WEIGHTS = <script dir>/../../weights`), so they work from `python/multiclass/` or from
anywhere else.

## What is not distributed

* **Pre-training trajectory.** `train_pretrain.py` writes one checkpoint per epoch
  (`..._无噪{1..80}.pth` in the original run). The full 1–80 series (~1.75 GB) is not
  committed; it can be regenerated, and only the converged epoch is needed to run
  everything else. Note that `evaluate_testset.py`, `evaluate_dice_misfit.py` and
  `plot_dice_curve.py` sweep the whole series to build Dice-vs-epoch curves.
* **Parameters fine-tuned on the field survey** (`实测_迁移微调*.pth`). They depend on
  survey data that are not redistributable, and are available from the corresponding
  author on reasonable request.
