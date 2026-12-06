# Where to put the data

This directory is a placeholder so the repository explains the expected folder shape.
No data file is tracked — see `.gitignore`.

The code never looks inside this folder directly. It reads one environment variable:

```bash
export DL_DATA_ROOT=/path/to/Forward_modeling   # kernel matrices + synthetic datasets
```

If it is unset, the default `../Forward_modeling` is used, i.e. the layout of the
original research project. You can either

1. point the variable at your own data (recommended), or
2. create this structure next to the repository:

```
<parent>/
├── GMJINet/                 # this repository
└── Forward_modeling/        # DL_DATA_ROOT
    ├── Generate_kernelmatrix/
    │   ├── G56x64x24_grav_Jining.mat
    │   └── G56x64x24_deltaT_I90_D0_Jining.mat
    └── Generate_data/
        └── data56x64_Jining_multibodyCB/
            ├── tra_part_grav/data{i}.mat
            ├── tra_part_mag/data{i}.mat
            ├── val_part_grav/data{i}.mat
            └── ...
```

Full format description and the MATLAB steps that generate each file:
[`../docs/data_format.md`](../docs/data_format.md).

The synthetic datasets are reproducible from the MATLAB code in this repository but are
~132 GB in total, hence not committed. Field survey data (Jining 济宁, Galinge 尕林格)
and the survey-processing scripts are not distributed at all.
