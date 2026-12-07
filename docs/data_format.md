# Data layout and how to regenerate the datasets

Nothing in this folder is committed. Everything below is produced locally with the
MATLAB code in `matlab/`, and the Python scripts read it through one environment
variable:

| Variable | Default | Contents |
|---|---|---|
| `DL_DATA_ROOT` | `../Forward_modeling` | kernel matrices, synthetic datasets |

The layout expected under `DL_DATA_ROOT` is the one the original project used, so the
defaults reproduce it exactly.

---

## 1. Forward modelling chain

```
python/synthetic_models/*.py        MATLAB kernel matrix        MATLAB forward
   property models  ──────────►  G  (HDF5 .mat)  ──────────►  data{i}.mat  (m, d)
   model{i}.dat                   Generate_kernelmatrix/        Generate_*_data*.m
```

### 1.1 Property models (`python/synthetic_models/`)

Each generator writes one `.dat` file per model: whitespace-separated columns
`i j k 1` on a 1-based grid, i.e. a sparse list of occupied cells with a unit property
value (scaled later in MATLAB). `Regrand.py` builds six families of regular bodies
(vertical prism, dipping dyke, vertically separated prisms, syncline prisms, parallel
upright prisms, faulted prism); `Random_walk.py` / `Random_walk_type.py` grow a body by
a random walk from a `2 × 2 × 2` seed with reflecting boundaries; `Partials.py`
additionally emits a *partially co-located* variant, used for the
same-source / different-source experiments (`_diff`, `_same`, `part`).

### 1.2 Kernel matrix (`matlab/kernel_matrix/`)

```matlab
KernelMatrix_Gravity_Jining.m     % G for gravity,   56 × 64 × 24, 300 m cubes
KernelMatrix_Magnetic_Jining.m    % G for magnetics, I = 90°, D = 0°
```

The current paper geometry: `nx = 56`, `ny = 64`, `nz = 24`, cube edge 300 m
(area 16.8 × 19.2 × 7.2 km), observation surface `z = -0.1 m`, padding 3 cells.
Only this geometry is used by the released code.

Output: `G56x64x24_grav_Jining.mat` / `G56x64x24_deltaT_I90_D0_Jining.mat`
(≈ 0.6–2.4 GB each), stored as **HDF5** containers, single variable `G`.
Read from Python with `h5py` and transposed to match Fortran-order flattening:

```python
import h5py, numpy as np
G = np.array(h5py.File(path, 'r')['G']).T   # (n_model, n_data)
```

### 1.3 Datasets (`matlab/forward/`)

```matlab
Generate_gravity_data_RW.m            % random-walk models
Generate_magnetic_data_RW.m
Generate_gravity_data_CB.m            % cuboid / multi-body models
Generate_gravity_data_REG.m           % regular models
Generate_gravity_data_singlepropCB.m  % single-property variant
```

Each script loads the property models, computes `d = G·m`, and writes one `.mat` per
sample:

```
<dataset>/tra_part_grav/data{i}.mat     ->  m  (model)      d  (anomaly grid)
<dataset>/tra_part_mag/data{i}.mat
<dataset>/val_part_grav/data{i}.mat
<dataset>/test_part_grav/data{i}.mat    % test splits, for evaluate_*.py
```

`m` and `d` are the only variables the Python code expects. Observation grids are
reshaped to `(1, 64, 56)` inside the loaders.

Dataset directory names encode the configuration. Example (illustrates the naming
scheme; this particular variant is not distributed):

```
data56x64_Jining_den0.6mag27(I90_D0,rand32x16x105_diff,0.75)
 │      │      │     │         │      │          │     └ 75 % co-located
 │      │      │     │         │      │          └ same / diff source
 │      │      │     │         │      └ 32 body types × 16 start depths × 105 samples
 │      │      │     │         └ geomagnetic inclination / declination
 │      │      │     └ baseline density and magnetization
 │      │      └ survey whose geometry/kernel is used (Jining)
 │      └ grid nx × ny (nz = 24)
 └ synthetic data
```

Datasets referenced by the scripts:

| Dataset | Samples (tra / val / test) | Role |
|---|---|---|
| `data56x64_Jining_multibodyCB` | 17,920 / 7,680 / 3,200 (archive) | multi-body (cuboid) models; `train_pretrain.py` reads the first 4,480 / 1,920 |
| `data56x64_Jining_singlebodyRW160` | 17,920 / 7,680 (archive) | single-body random-walk models, all read by `train_pretrain.py` |

The cuboid archive contains more models than the paper uses: `train_pretrain.py` reads
4,480 training and 1,920 validation cuboid models together with all 17,920 / 7,680
random-walk models, giving 22,400 training and 9,600 validation samples per modality
(cuboid : random-walk = 1 : 4), the numbers reported in the paper.

These are the two datasets the released scripts read, and they are the two archived on
Zenodo. Other dataset variants generated during the study are not referenced by this
code and are not distributed.

---

## 2. Field data

Not distributed. The Jining surveys are not ours to
redistribute, and the survey-processing scripts (Surfer grid conversion, reduction to
the pole, vertical derivative) and the field fine-tuning / prediction scripts are
withheld with them.

If you want to apply this method to your own survey, you will need, at minimum:

* a kernel matrix built on **your** grid and observation geometry (otherwise the
  forward-operator misfit is meaningless);
* the survey anomaly grids in the same shape the network expects (`56 × 64`);
* a fine-tuning script adapted to your data — the released pipeline is the synthetic
  case and can be used as the template.

---

## 3. Regenerating everything (order matters)

```bash
# 1) property models  (Python)
cd python/synthetic_models && python generate_models.py

# 2) kernel matrices  (MATLAB)
cd matlab/kernel_matrix     % run KernelMatrix_Gravity_Jining.m, KernelMatrix_Magnetic_Jining.m

# 3) forward modelling: d = G·m  (MATLAB)
cd matlab/forward           % run Generate_{gravity,magnetic}_data_*.m

# 4) point the environment at the result
export DL_DATA_ROOT=<path containing Generate_kernelmatrix/ and Generate_data/>
```

Forward modelling of one dataset takes roughly minutes per 10 k samples per modality;
the full published set is ~10^5 samples and is the reason the datasets are not shipped.
