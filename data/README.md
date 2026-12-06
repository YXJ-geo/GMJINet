# Where to put the data

This directory is a placeholder so the repository explains the expected folder shape.
No data file is tracked — see `.gitignore`.

The code never looks inside this folder directly. It reads two environment variables:

```bash
export DL_DATA_ROOT=/path/to/Forward_modeling   # kernel matrices + synthetic datasets
export DL_FIELD_ROOT=/path/to/Fielddata         # processed field data
```

If both are unset, the defaults `../Forward_modeling` and `../Fielddata` are used,
i.e. the layout of the original research project. You can either

1. point the variables at your own data (recommended), or
2. create this structure next to the repository:

```
<parent>/
├── GMJINet/                 # this repository
├── Forward_modeling/        # DL_DATA_ROOT
│   ├── Generate_kernelmatrix/
│   │   ├── G56x64x24_grav_Jining.mat
│   │   └── G56x64x24_deltaT_I90_D0_Jining.mat
│   └── Generate_data/
│       └── data56x64_Jining_multibodyCB/
│           ├── tra_part_grav/data{i}.mat
│           ├── tra_part_mag/data{i}.mat
│           ├── val_part_grav/data{i}.mat
│           └── ...
└── Fielddata/               # DL_FIELD_ROOT
    └── data_processed/
        ├── grav/Jining_Fielddata_grav.mat
        └── mag/Jining_Fielddata_RTPmag.mat
```

Full format description and the MATLAB steps that generate each file:
[`../docs/data_format.md`](../docs/data_format.md).

The field data from the Jining (济宁) and Galinge (尕林格) surveys are not included and
cannot be redistributed; the synthetic data are reproducible from the MATLAB code but
are ~132 GB, hence not committed either.
