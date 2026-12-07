# Where to put the data

No data file is tracked in this repository (see `.gitignore`). The code locates the
datasets through one environment variable:

```bash
export DL_DATA_ROOT=/path/to/data            # Linux / macOS
$env:DL_DATA_ROOT = "D:\path\to\data"        # Windows PowerShell
```

There are two ways to obtain that directory.

---

## Option 1 — download the archived datasets (recommended)

The synthetic datasets and kernel matrices used in the paper are archived on Zenodo:

> **GMJINet — synthetic datasets and kernel matrices**
> DOI: <https://doi.org/10.5281/zenodo.24890472>

Download the five `.tar` archives, extract them **into the same directory**, and set
`DL_DATA_ROOT` to it. Total download ≈ 4.5 GB, ≈ 108 800 `.mat` files.

**Note on sample counts.** The archives contain more cuboid models than the paper uses.
`train_pretrain.py` reads 4,480 training and 1,920 validation cuboid models plus all
17,920 training and 7,680 validation random-walk models, i.e. 22,400 training and 9,600
validation samples per modality (cuboid : random-walk = 1 : 4), as reported in the paper.
The remaining cuboid models are not read by the released code; training on the full
archive would give a 1 : 1 ratio and different results.

The resulting layout is:

```
DL_DATA_ROOT/
├── Generate_data/
│   ├── data56x64_Jining_multibodyCB/         # cuboid models
│   │   ├── tra_part_grav/ data{i}.mat        i = 0 … 17919
│   │   ├── tra_part_mag/  data{i}.mat
│   │   ├── val_part_grav/ data{i}.mat        i = 0 … 7679
│   │   ├── val_part_mag/  data{i}.mat
│   │   ├── test_part_grav/ data{i}.mat       i = 0 … 3199
│   │   └── test_part_mag/  data{i}.mat
│   └── data56x64_Jining_singlebodyRW160/     # random-walk models
│       ├── tra_part_grav/ tra_part_mag/     i = 0 … 17919
│       └── val_part_grav/ val_part_mag/     i = 0 … 7679
└── Generate_kernelmatrix/
    ├── G56x64x24_grav_Jining.mat             # HDF5, variable G, (86016, 3584)
    └── G56x64x24_deltaT_I90_D0_Jining.mat
```

Checksums for the archives are in `SHA256SUMS.txt` of the same record.

---

## Option 2 — regenerate everything locally

Everything in the archives is produced by the code in this repository:

```bash
# 1) property models  (Python)
cd python/synthetic_models && python generate_models.py

# 2) kernel matrices  (MATLAB)
cd matlab/kernel_matrix      # KernelMatrix_Gravity_Jining.m, KernelMatrix_Magnetic_Jining.m

# 3) forward modelling d = G·m  (MATLAB)
cd matlab/forward            # Generate_{gravity,magnetic}_data_{CB,RW}.m
```

This is the path to use if you want a different grid, different class values or your own
model geometries. Expect hours of MATLAB time for the full 108 800-sample set.

Full description of every file format: [`../docs/data_format.md`](../docs/data_format.md).

---
