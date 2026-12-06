# Released network parameters

`weights/` holds the two checkpoints used by the fine-tuning and prediction scripts.
These are the only binary artefacts in this repository (~44 MB in total); datasets and
kernel matrices are not distributed.

| File | Stage | Produced by | Loaded by |
|---|---|---|---|
| `pretrained_gmjinet.pth` | multiclass pre-training (converged) | `train_pretrain.py` | `finetune_regular.py`, `predict_synthetic.py` (variant `D`) |
| `finetuned_gmjinet.pth` | physics-constrained fine-tuning | `finetune_regular.py` | `predict_synthetic.py` (variant `P`) |

Both were verified to load with `load_state_dict` against this repository's network
definition (323 parameter tensors).

## Reproducing the paper's synthetic-table rows

The paper's Table 1 (partially homologous model combination) is reproduced by
`python/multiclass/predict_synthetic.py`, which builds the synthetic model and the noisy
anomalies internally (noise seeds 1 and 2, 1 % of the maximum amplitude). Select the row
with the environment variable `GMJINET_VARIANT`: `D` (default) or `P`.

| Row | Weight | Dice: consistent | Dice: density | Dice: magnetization | Gravity misfit (mGal) | Magnetic misfit (nT) |
|---|---|---|---|---|---|---|
| **D-GMJINet**, paper | `pretrained_gmjinet.pth` | 0.708 | 0.686 | 0.749 | 0.567 | 135.929 |
| D-GMJINet, reproduced | same | 0.7076 | 0.6864 | 0.7490 | 0.5668 | 135.9287 |
| **P-GMJINet**, paper | `finetuned_gmjinet.pth` | 0.733 | 0.708 | 0.769 | 0.240 | 82.644 |
| P-GMJINet, reproduced | same | 0.7330 | 0.7084 | 0.7689 | 0.2359 | 82.6437 |

The data-driven row matches to all printed digits. The physics-constrained row matches on
four of five numbers; the gravity misfit reproduces as 0.236 rather than the 0.240 printed
in the table.

```python
import torch
from MBIOVnet import MBIOVnet

model = MBIOVnet(nla='none', num_classes_grav=5, num_classes_mag=5)
model.load_state_dict(torch.load('weights/finetuned_gmjinet.pth', map_location='cpu'))
model.eval()
```

The scripts resolve this folder from their own location
(`_WEIGHTS = <script dir>/../../weights`), so they work from `python/multiclass/` or from
anywhere else.

## What is not distributed

* **Pre-training trajectory.** `train_pretrain.py` writes one checkpoint per epoch. The
  full series is not committed; it can be regenerated, and only the converged epoch is
  needed to run everything else.
* **Parameters fine-tuned on the field survey.** They depend on survey data that are not
  redistributable, and are available from the corresponding author on reasonable request.
