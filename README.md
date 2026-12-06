# GMJINet — Joint Inversion of Gravity and Magnetic Data via Multiclass Pre-Training and Physics-Constrained Fine-Tuning

Research code accompanying the manuscript

> *Deep Learning for Joint Inversion of Gravity and Magnetic Data via Multiclass
> Pre-Training and Physics-Constrained Fine-Tuning* (under review, GJI-26-0160)

---

## 1. What this repository is

This is the code used to produce the results in the manuscript: a 3-D deep-learning
inversion that recovers density and magnetization distributions from surface gravity
and magnetic anomaly grids. It is **not** a packaged library — it is the working
research code, cleaned up so that the experiments can be inspected and re-run.

What is included:

* network definitions (MBIOVnet and the baseline network used for comparison),
* the checkpoints the scripts load (`weights/`, ~71 MB),
* supervised **multiclass pre-training**,
* **physics-constrained fine-tuning** with forward-operator data misfit,
* prediction and figure scripts (2-D sections and 3-D model views),
* the reproduced figures and metrics of the synthetic case ([`results/`](results/README.md)),
* the MATLAB code for property-model generation, kernel matrices and forward modelling
  (i.e. how the synthetic datasets are built).

What is **not** included, and why:

| Excluded | Why |
|---|---|
| Synthetic datasets (~132 GB, 3.4 M files) and kernel matrices (~0.6–2.4 GB each) | Too large for git; regenerated exactly by the MATLAB code here (see `docs/data_format.md`) |
| The full 1–80 epoch checkpoint series (~1.75 GB) | Only the converged checkpoints are committed — see [`weights/`](weights/README.md); the trajectory is available on request |
| All traditional joint-inversion baselines (cross-gradient CG, Gramian, FCM) | Only the deep-learning method is open-sourced; the comparison results are reported in the manuscript |
| Field survey data (Jining, Galinge) and the survey-specific scripts (field fine-tuning, field prediction, grid/RTP preprocessing) | Survey data are not ours to redistribute |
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
│   │   ├── train_pretrain_single_input.py pre-training of the MIMO_VNet baseline
│   │   ├── finetune_regular.py            physics fine-tuning, regular models
│   │   ├── finetune_regular_vnet.py       same, with the MIMO_VNet baseline network
│   │   ├── predict_synthetic.py           inversion + 2-D/3-D model and data figures
│   │   └── gen_cb_rw_model.py             build cuboid / random-walk models
│   └── synthetic_models/    # generator for 3-D property models (.dat)
│       ├── Random_walk.py, Random_walk_type.py, Regrand.py, Partials.py
│       └── generate_models.py
├── matlab/
│   ├── kernel_matrix/       # gravity / magnetic kernel matrices G (56 × 64 × 24)
│   └── forward/             # d = G·m for random-walk, cuboid, regular, single-property sets
├── docs/                    # method, data format, reproduction notes
├── data/                    # placeholder: where to put datasets (nothing is committed)
├── weights/                 # released pre-trained checkpoint (the only binary here)
├── results/                 # reproduced figures + metrics (see results/README.md)
├── requirements.txt
├── LICENSE                  # MIT
└── CITATION.cff
```

Script naming convention: `train_*` trains, `finetune_*` adapts a pre-trained model
to a target survey, `predict_*` inverts and plots, `gen_*` builds synthetic models.

---

## 4. Requirements

Python (tested with 3.9):

```bash
pip install -r requirements.txt
```

PyTorch with CUDA is assumed (`torch.cuda.amp` is used); the scripts also run on CPU
but are far too slow for a full experiment. A GPU with ≥ 8 GB is realistic for the
56 × 64 × 24 configuration (kernel matrices are held in GPU memory as `float64`).

**Memory:** the pre-training script loads the whole training and validation set into RAM
before the first epoch — measured peak ≈ 90 GB with the released datasets. Use a machine
with 128 GB, or reduce the number of samples in `train_pretrain.py`. Fine-tuning and
prediction need only a few GB.

**Display:** scripts default to the non-interactive `Agg` backend so they run on headless
machines and HPC nodes. Set `MPLBACKEND=Qt5Agg` to get interactive figure windows.

MATLAB (≥ R2020a) is only needed to regenerate synthetic data; PyTorch alone is enough
to train and invert if datasets are provided.

---

## 5. Data

Datasets and kernel matrices are **not** in the repository — they are archived separately:

> **GMJINet — synthetic datasets and kernel matrices**
> Zenodo, DOI: <https://doi.org/10.5281/zenodo.XXXXXXX>
> <!-- replace XXXXXXX with the real record id after publishing -->
> ≈ 4.5 GB in five `.tar` archives (108 800 `.mat` samples + 2 kernel matrices); unpack
> into one directory.

One environment variable points the code at that directory (its default reproduces the
original relative layout, so nothing has to be edited):

| Variable | Default | Contents |
|---|---|---|
| `DL_DATA_ROOT` | `../Forward_modeling` | synthetic datasets, kernel matrices |

```bash
# Linux / macOS
export DL_DATA_ROOT=/data/DL_Inversion/Forward_modeling

# Windows PowerShell
$env:DL_DATA_ROOT = "D:\data\DL_Inversion\Forward_modeling"
```

Expected layout, and how to regenerate everything from scratch instead of downloading, is
documented in [`data/README.md`](data/README.md) and [`docs/data_format.md`](docs/data_format.md).

---

## 6. Quick start

Run the scripts **from inside their own directory** — the modules import each other by
plain name (`from Methods import *`), which is how the research code was organised.

```bash
cd python/multiclass

# 1) supervised multiclass pre-training (regular + random-walk model sets)
python train_pretrain.py

# 2) physics-constrained fine-tuning on a synthetic target
python finetune_regular.py        # regular-model test set

# 3) inversion, metrics and 2-D/3-D figures
python predict_synthetic.py          # variant D (default)
GMJINET_VARIANT=P python predict_synthetic.py   # variant P
```

**Skipping stage 1.** `weights/` ships the epoch-80 pre-trained network, and the
fine-tuning / prediction scripts load it by file name, so pre-training (and building the
132 GB training set) is not required to work with the later stages. Later stages still
need the kernel matrices, which are used as the forward operator.

Checkpoints and figures are written next to the scripts (the working directory), as in
the original experiments.

A step-by-step mapping from paper figures to scripts is in
[`docs/reproduction.md`](docs/reproduction.md).

### Reproduced results

[`results/`](results/README.md) holds the figures and metrics produced by this code on the
synthetic case, for the four variants:

| Variant | Consistent Dice | Density Dice | Magnetization Dice | Gravity misfit (mGal) | Magnetic misfit (nT) |
|---|---|---|---|---|---|
| `D`  (pre-trained MBIOVnet)        | 0.7076 | 0.6864 | 0.7490 | 0.5668 | 135.9287 |
| `P`  (physics-fine-tuned MBIOVnet) | 0.7330 | 0.7084 | 0.7689 | 0.2359 | 82.6437 |
| `VD` (pre-trained MIMO_VNet)       | 0.5538 | 0.5833 | 0.6584 | 0.4683 | 212.9611 |
| `VP` (fine-tuned MIMO_VNet)        | 0.5063 | 0.5784 | 0.6913 | 0.2453 | 88.1736 |

`D` and `P` correspond to the D-GMJINet and P-GMJINet rows of Table 1 in the manuscript
(see [`results/README.md`](results/README.md) for the side-by-side comparison).

---

## 7. Code notes and caveats

* **This is research code, not a library.** Scripts carry hard-coded experiment
  settings (grid size, class lists, loss weights) near the top of each file; the values
  are the ones used for the manuscript. Expect to edit them to try your own setting.
* **Optional metric plots are not included.** The repository keeps the synthetic
  model/data figures (2-D sections, 3-D views); Dice/misfit curve plotting is not
  distributed.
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
