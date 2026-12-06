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

```bash
export DL_DATA_ROOT=/data/DL_Inversion/Forward_modeling
export DL_FIELD_ROOT=/data/DL_Inversion/Fielddata
```

Check that the two kernel matrices exist (`G56x64x24_grav_Jining.mat`,
`G56x64x24_deltaT_I90_D0_Jining.mat`) — every stage after pre-training needs them.

---

## 0.5 Starting from the released checkpoint

`weights/` contains the epoch-80 pre-trained network that the fine-tuning and prediction
scripts load by file name, so **stage 1 (pre-training) can be skipped**:

```bash
cd python/multiclass
python finetune_regular.py     # loads <repo>/weights/Param_MBIOVnet_变物性数据集_注意力80.pth
python predict_synthetic.py
```

The released pair is `Param_MBIOVnet_变物性数据集_注意力80.pth` (method) and
`Param_MIMOVnet_变物性数据集_注意力80.pth` (baseline); see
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

## 2. Field case (Jining survey)

Requires the survey data (not distributed — see `data/README.md`).

```bash
cd python/multiclass
python finetune_field.py        # adapt the pre-trained network to the survey
python predict_field.py         # inverted density / magnetization + anomaly fit
```

`finetune_field.py` and `predict_field.py` expect the pre-trained checkpoint named in
the script (`filepath_nn` near the top) — point it at the `.pth` produced by stage 1.

---

## 3. Baselines and ablations

| Comparison | How |
|---|---|
| MIMO_VNet instead of MBIOVnet | `finetune_regular_vnet.py` (instantiates `MIMO_VNet`; the file name follows the original experiment) |
| single-input network | `train_pretrain_single_input.py` |
| open (continuous) properties | `finetune_open_properties.py` |
| cross-gradient CG | `matlab/baselines/ccg/main_CG.m` |

The MATLAB baseline expects the same kernel matrices and model files as the deep-learning
pipeline, and writes its inverted models to the working directory. The Gramian-constraint
and FCM comparisons are not part of this repository.

---

## 4. Figure → script

Figures are produced directly by the scripts above (each writes PNG files next to
itself). If you are reproducing one specific figure, this is the mapping by content:

| Content | Script |
|---|---|
| network architecture, feature decoupling | `python/multiclass/MBIOVnet.py` (no figure) |
| training / loss curves | `plot_loss_curve.py` |
| Dice curves, Dice-vs-misfit trade-off | `evaluate_testset.py`, `evaluate_dice_misfit.py`, then `plot_dice_curve.py`, `plot_dice_misfit_curve.py` |
| synthetic inversion results (slices, cross-plots) | `predict_synthetic.py` |
| field inversion results | `predict_field.py` |
| field data maps / anomaly fit | `predict_field.py`, `plot_d_m`-style helpers in `Methods.py` |
| 3-D bodies, point clouds, ternary class maps | `point_cloud.py`, `triangle_map.py`, `heat_map.py` |

---

## 5. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `FileNotFoundError: ../Forward_modeling/...` | `DL_DATA_ROOT` not set, or datasets not generated yet |
| kernel matrix loads as a `dict`-like object | it is an HDF5 container: use `h5py.File(path)['G']`, not `scipy.io.loadmat` |
| CUDA out of memory during fine-tuning | reduce the batch (`bs`) or the number of properties inverted per run; the dense `G` dominates memory |
| shapes do not match | the network is fixed to `nx = 56`, `ny = 64`, `nz = 24`; the 64 × 48 experiment needs the matching kernel matrices and script edits |
| matplotlib window errors on a headless machine | `mpl.use('Qt5Agg')` is set in the scripts; switch to `Agg` in `Methods.py` / the entry script |
