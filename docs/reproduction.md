# Reproducing the experiments

Two ways to use this repository: re-run the published pipeline end to end (needs the
data), or inspect / adapt a single stage.

---

## 0. Environment

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Install the CUDA build of PyTorch that matches your driver *before* the requirements
line above, following <https://pytorch.org/get-started/locally/>.

Tested with Python 3.9 and a single CUDA GPU. If you only have CPU, everything runs but
the fine-tuning stage is impractical.

Two practical limits, both measured on the released data:

* **RAM.** `train_pretrain.py` loads the full training and validation sets into memory
  before the first epoch: peak ≈ 90 GB. Use a 128 GB machine, or reduce the sample counts
  in the script. Fine-tuning (`finetune_*.py`) and prediction need only a few GB.
* **Display.** All scripts default to the `Agg` backend and write PNGs without opening
  windows, so they work over SSH and on HPC nodes. Set `MPLBACKEND=Qt5Agg` if you do want
  interactive windows.

```bash
export DL_DATA_ROOT=/data/DL_Inversion/Forward_modeling
```

Check that the two kernel matrices exist (`G56x64x24_grav_Jining.mat`,
`G56x64x24_deltaT_I90_D0_Jining.mat`) — the fine-tuning and prediction stages need them.

---

## 0.5 Starting from the released checkpoint

`weights/` contains the epoch-80 pre-trained network that the fine-tuning and prediction
scripts load by file name, so **stage 1 (pre-training) can be skipped**:

```bash
cd python/multiclass
python finetune_regular.py     # loads <repo>/weights/pretrained_mbiovnet_ep80.pth
python predict_synthetic.py
```

The released pair is `pretrained_mbiovnet_ep80.pth` (method) and
`pretrained_mimovnet_ep80.pth` (baseline); see
[`../weights/README.md`](../weights/README.md) for the loader snippet. Only the
converged epoch is committed — the scripts that sweep the whole epoch series
(`evaluate_testset.py`, `evaluate_dice_misfit.py`, `plot_dice_curve.py`) need the full
1–80 trajectory, which is not distributed.

---

## 1. Synthetic case (the paper's main numerical experiment)

```bash
cd python/synthetic_models
python generate_models.py        # property models -> model{i}.dat
```

`generate_models.py` writes into a `model*/` tree, as the original project did. Then in
MATLAB:

```matlab
cd matlab/kernel_matrix
KernelMatrix_Gravity_Jining     % -> G56x64x24_grav_Jining.mat
KernelMatrix_Magnetic_Jining    % -> G56x64x24_deltaT_I90_D0_Jining.mat

cd ../forward
Generate_gravity_data_RW        % -> <DL_DATA_ROOT>/Generate_data/data56x64_Jining_singlebodyRW160/...
Generate_magnetic_data_RW
Generate_gravity_data_CB        % -> .../data56x64_Jining_multibodyCB/...
Generate_magnetic_data_CB
```

Back in Python:

```bash
cd python/multiclass
python train_pretrain.py        # stage 1: multiclass pre-training
python finetune_regular.py      # stage 2: physics fine-tuning on regular models
python predict_synthetic.py     # inversion, cross-plots, depth slices
python evaluate_testset.py      # Dice / RMSE / R² / MAE on the held-out splits
```

`evaluate_dice_misfit.py` produces the Dice-vs-data-misfit curves used to argue the
trade-off; `plot_dice_curve.py` and `plot_dice_misfit_curve.py` render them.

---

## 2. Ablations

| Variant | How |
|---|---|
| MIMO_VNet instead of MBIOVnet | `finetune_regular_vnet.py` (instantiates `MIMO_VNet`; the file name follows the original experiment) |
| single-input network | `train_pretrain_single_input.py` — despite the file name it instantiates `MIMO_VNet`, i.e. the baseline pre-training |

The traditional joint-inversion comparisons reported in the paper (cross-gradient CG,
Gramian, FCM) are **not** part of this repository: only the deep-learning method is
released. Neither is the survey-data branch (field fine-tuning, field prediction, grid/RTP
preprocessing).

---

## 3. Figure → script

Figures are produced directly by the scripts above (each writes PNG files next to
itself). If you are reproducing one specific figure, this is the mapping by content:

| Content | Script |
|---|---|
| network architecture, feature decoupling | `python/multiclass/MBIOVnet.py` (no figure) |
| training / loss curves | `plot_loss_curve.py` |
| Dice curves, Dice-vs-misfit trade-off | `evaluate_testset.py`, `evaluate_dice_misfit.py`, then `plot_dice_curve.py`, `plot_dice_misfit_curve.py` |
| synthetic inversion results (slices, cross-plots) | `predict_synthetic.py` |
| 3-D bodies, point clouds, ternary class maps | `point_cloud.py`, `triangle_map.py`, `heat_map.py` |

---

## 4. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `FileNotFoundError: ../Forward_modeling/...` | `DL_DATA_ROOT` not set, or datasets not generated yet |
| kernel matrix loads as a `dict`-like object | it is an HDF5 container: use `h5py.File(path)['G']`, not `scipy.io.loadmat` |
| CUDA out of memory during fine-tuning | reduce the batch (`bs`) or the number of properties inverted per run; the dense `G` dominates memory |
| shapes do not match | the network is fixed to `nx = 56`, `ny = 64`, `nz = 24`, matching the released kernel matrices |
| matplotlib window errors on a headless machine | the scripts default to the `Agg` backend; set `MPLBACKEND=TkAgg` to display windows instead of saving files |
