# GMJINet — Joint Inversion of Gravity and Magnetic Data via Multiclass Pre-Training and Physics-Constrained Fine-Tuning

Research code accompanying the manuscript

> *Deep Learning for Joint Inversion of Gravity and Magnetic Data via Multiclass
> Pre-Training and Physics-Constrained Fine-Tuning* (under review, GJI-26-0160)

[中文说明](README_zh.md)

---

## 1. What this repository is

This is the code used to produce the results in the manuscript: a 3-D deep-learning
inversion that recovers density and magnetization distributions from surface gravity
and magnetic anomaly grids. It is **not** a packaged library — it is the working
research code, cleaned up so that the experiments can be inspected and re-run.

What is included:

* network definitions (MBIOVnet and the baselines used for comparison),
* the converged pre-trained checkpoint the scripts load (`weights/`, ~35 MB),
* supervised **multiclass pre-training**,
* **physics-constrained fine-tuning** with forward-operator data misfit,
* prediction / evaluation / figure scripts,
* the MATLAB code for model generation, kernel matrices, forward modelling, and the
  cross-gradient joint-inversion baseline.

What is **not** included, and why:

| Excluded | Why |
|---|---|
| Synthetic datasets (~132 GB, 3.4 M files) and kernel matrices (~0.6–2.4 GB each) | Too large for git; regenerated exactly by the MATLAB code here (see `docs/data_format.md`) |
| The full 1–80 epoch checkpoint series (~1.75 GB) and the fine-tuned field weights | Only the converged checkpoint is committed — see [`weights/`](weights/README.md); the trajectory is available on request |
| Gramian-constraint and FCM baseline codes | Not released; the comparison results are reported in the manuscript |
| Field data from the Jining (济宁) and Galinge (尕林格) surveys | Survey data are not ours to redistribute |
| Manuscript, response letters, review reports | Unpublished material |

---

## 2. Method in brief

1. **Multiclass pre-training.** The subsurface is discretised on a 56 × 64 × 24 grid
   (300 m cubes, 16.8 × 19.2 × 7.2 km). For each of five density classes
   (`0.4 … 0.8`) and five magnetization classes (`16 … 39`), the network predicts a
   per-class occupancy map, so the output is a multi-label (per-class sigmoid)
   segmentation rather than a single regression field.
2. **Physics-constrained fine-tuning.** The pre-trained network is adapted to a target
   survey by minimising

   ```
   L = w1·L_data + w2·L_struct + w3·L_smooth + w4·L_depth
   ```

   where `L_data` is the misfit between the observed anomaly and the anomaly predicted
   by the forward operator (`d = G·m`, `G` read from an HDF5 kernel matrix),
   `L_struct` enforces structural consistency between the gravity and magnetic models,
   `L_smooth` is a body-smoothing term, and `L_depth` applies depth weighting
   (`1/z^{3/2}` for gravity, `1/z^{1}` for magnetics). `w2` can be annealed over the
   run so that structural agreement is imposed before data fit takes over.

Details: [`docs/method.md`](docs/method.md).

---

## 3. Repository layout

```
.
├── python/
│   ├── multiclass/          # main pipeline (the method in the paper)
│   │   ├── MBIOVnet.py                    network: dual encoders + shared encoder
│   │   │                                  + dynamic decoupling + dual decoders
│   │   ├── MIMO_VNet.py                   multi-input/multi-output VNet baseline
│   │   ├── Methods.py                     losses, metrics, normalisation, plotting
│   │   ├── MakeDataset.py                 thin torch Dataset wrapper
│   │   ├── train_pretrain.py              supervised multiclass pre-training
│   │   ├── train_pretrain_single_input.py single-input ablation
│   │   ├── finetune_field.py              physics fine-tuning, field survey
│   │   ├── finetune_regular.py            physics fine-tuning, regular models
│   │   ├── finetune_regular_vnet.py       same, with the MIMO_VNet baseline network
│   │   ├── finetune_open_properties.py    open-property variant
│   │   ├── predict_synthetic.py           synthetic-case inversion + figures
│   │   ├── predict_field.py               field-case inversion + figures
│   │   ├── evaluate_testset.py            Dice / RMSE on held-out test sets
│   │   ├── evaluate_dice_misfit.py        Dice-vs-misfit trade-off curves
│   │   ├── gen_regular_models.py          build regular synthetic models
│   │   ├── gen_cb_rw_model.py             build cuboid / random-walk models
│   │   ├── save_regs.py                   save regular-model sets
│   │   └── plot_*.py, heat_map.py, point_cloud.py, triangle_map.py
│   └── synthetic_models/    # generator for 3-D property models (.dat)
│       ├── Random_walk.py, Random_walk_type.py, Regrand.py, Partials.py
│       ├── generate_models.py, plot_one_model.py
├── matlab/
│   ├── kernel_matrix/       # gravity / magnetic kernel matrices G (56×64×24, 64×48×32)
│   ├── forward/             # d = G·m for random-walk, cuboid, regular, single-property sets
│   ├── field_preprocess/    # Surfer .grd → .mat, reduction to the pole, vertical derivative
│   └── baselines/           # traditional joint inversion: ccg/ (cross-gradient + CG)
├── docs/                    # method, data format, reproduction notes
├── data/                    # placeholder: where to put datasets (nothing is committed)
├── weights/                 # released pre-trained checkpoint (the only binary here)
├── requirements.txt
├── LICENSE                  # MIT
└── CITATION.cff
```

Script naming convention: `train_*` trains, `finetune_*` adapts a pre-trained model
to a target survey, `predict_*` inverts and plots, `evaluate_*` computes metrics,
`gen_*` builds synthetic models.

---

## 4. Requirements

Python (tested with 3.9):

```bash
pip install -r requirements.txt
```

PyTorch with CUDA is assumed (`torch.cuda.amp` is used); the scripts also run on CPU
but are far too slow for a full experiment. A GPU with ≥ 8 GB is realistic for the
56 × 64 × 24 configuration (kernel matrices are held in GPU memory as `float64`).

MATLAB (≥ R2020a) is only needed to regenerate synthetic data or run the traditional
baselines; PyTorch alone is enough to train and invert if datasets are provided.

---

## 5. Data

Datasets and kernel matrices are **not** in the repository. Two environment variables
point the code at your local copies (defaults reproduce the original relative layout,
so nothing has to be edited):

| Variable | Default | Contents |
|---|---|---|
| `DL_DATA_ROOT` | `../Forward_modeling` | synthetic datasets, kernel matrices |
| `DL_FIELD_ROOT` | `../Fielddata` | processed Jining field data |

```bash
# Linux / macOS
export DL_DATA_ROOT=/data/DL_Inversion/Forward_modeling
export DL_FIELD_ROOT=/data/DL_Inversion/Fielddata

# Windows PowerShell
$env:DL_DATA_ROOT  = "D:\data\DL_Inversion\Forward_modeling"
$env:DL_FIELD_ROOT = "D:\data\DL_Inversion\Fielddata"
```

Expected layout, and how to regenerate everything from scratch, is documented in
[`docs/data_format.md`](docs/data_format.md).

---

## 6. Quick start

Run the scripts **from inside their own directory** — the modules import each other by
plain name (`from Methods import *`), which is how the research code was organised.

```bash
cd python/multiclass

# 1) supervised multiclass pre-training (regular + random-walk model sets)
python train_pretrain.py

# 2) physics-constrained fine-tuning on the target survey
python finetune_field.py          # field data
python finetune_regular.py        # regular-model test set

# 3) inversion and figures
python predict_field.py
python predict_synthetic.py

# 4) metrics
python evaluate_testset.py
python evaluate_dice_misfit.py
```

**Skipping stage 1.** `weights/` ships the epoch-80 pre-trained network, and the
fine-tuning / prediction scripts load it by file name, so pre-training (and building the
132 GB training set) is not required to work with the later stages. Each later stage
still needs the data it operates on: the kernel matrices for the forward operator, and
the survey grids for the field case.

Checkpoints and figures are written next to the scripts (the working directory), as in
the original experiments.

A step-by-step mapping from paper figures to scripts is in
[`docs/reproduction.md`](docs/reproduction.md).

---

## 7. Code notes and caveats

* **This is research code, not a library.** Scripts carry hard-coded experiment
  settings (grid size, class lists, loss weights) near the top of each file; the values
  are the ones used for the manuscript. Expect to edit them to try your own setting.
* **Comments are largely in Chinese**, as in the original files. The pipeline logic is
  English-named throughout.
* **No absolute paths.** The only local-data references are the two environment
  variables above.
* **Not tested outside the authors' environment.** The scripts are released exactly as
  used to produce the paper; they are not covered by a test suite. Issues and questions
  are welcome.
* Forward-operator convention: the kernel matrix is stored in an HDF5 container and
  read with `h5py`, then transposed to match Fortran-order flattening of the model
  vector (`pre_d = G @ vec_F(m)`).

---

## 8. Status

The manuscript is under review. This repository is kept **private** until the paper is
accepted; it will be made public together with the accepted version. Code availability
statements in the manuscript refer to this repository.

---

## 9. Citation

If you use this code, please cite the manuscript (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{gmjin2026,
  title   = {Deep Learning for Joint Inversion of Gravity and Magnetic Data via
             Multiclass Pre-Training and Physics-Constrained Fine-Tuning},
  author  = {TODO},
  journal = {Geophysical Journal International},
  year    = {2026},
  note    = {under review}
}
```

## 10. License

MIT — see [`LICENSE`](LICENSE). The license covers the code in this repository; it does
**not** grant rights to the field datasets, which are not distributed here.
