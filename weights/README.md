# Released network parameters

`weights/` holds the network parameters referenced by the fine-tuning and prediction
scripts. These are the only binary artefacts in this repository (~71 MB in total);
datasets and kernel matrices are not distributed.

| File | Stage | Architecture | Size | Produced by | Loaded by |
|---|---|---|---|---|---|
| `Param_MBIOVnet_变物性数据集_注意力80.pth` | pre-trained (epoch 80) | `MBIOVnet(nla='none', 5, 5)` | 21.9 MB | `train_pretrain.py` | `finetune_regular.py`, `finetune_regular_vnet.py`, `predict_synthetic.py`, `gen_regular_models.py` |
| `Param_MIMOVnet_变物性数据集_注意力80.pth` | pre-trained (epoch 80), baseline | `MIMO_VNet(nla='none', 5, 5)` | 13.4 MB | `train_pretrain.py` | `finetune_regular_vnet.py`, `predict_synthetic.py` (baseline branch) |
| `合成_迁移微调REGS-newcenter.pth` | physics-fine-tuned on synthetic models | `MBIOVnet(nla='none', 5, 5)` | 21.9 MB | `finetune_regular.py` | `predict_synthetic.py` (physics branch), `gen_regular_models.py` |
| `合成_迁移微调REGS_VNet.pth` | physics-fine-tuned, baseline network | `MIMO_VNet(nla='none', 5, 5)` | 13.4 MB | `finetune_regular_vnet.py` | `predict_synthetic.py` (baseline branch) |

All four were verified to load with `load_state_dict` against this repository's network
definitions (323 parameter tensors for `MBIOVnet`, 172 for `MIMO_VNet`).

```python
import torch
from MBIOVnet import MBIOVnet

model = MBIOVnet(nla='none', num_classes_grav=5, num_classes_mag=5)
model.load_state_dict(torch.load('weights/合成_迁移微调REGS-newcenter.pth',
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
