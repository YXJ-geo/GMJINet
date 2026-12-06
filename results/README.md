# Reproduced results

Outputs of the released code on the synthetic case used for Table 1 of the manuscript.
Everything here was produced by `python/multiclass/predict_synthetic.py` from a clean
clone of this repository, with the datasets and kernel matrices from the Zenodo record.

## Metrics

`metrics.csv` holds the same numbers in machine-readable form.

| Variant | Weight | Consistent Dice | Density Dice | Magnetization Dice | Gravity misfit (mGal) | Magnetic misfit (nT) |
|---|---|---|---|---|---|---|
| `D`  | `pretrained_mbiovnet_ep80.pth`      | 0.7076 | 0.6864 | 0.7490 | 0.5668 | 135.9287 |
| `P`  | `finetuned_synthetic_2000_25w2.pth` | 0.7330 | 0.7084 | 0.7689 | 0.2359 | 82.6437 |
| `VD` | `pretrained_mimovnet_ep80.pth`      | 0.5538 | 0.5833 | 0.6584 | 0.4683 | 212.9611 |
| `VP` | `finetuned_synthetic_vnet.pth`      | 0.5063 | 0.5784 | 0.6913 | 0.2453 | 88.1736 |

Comparison with the values printed in the manuscript:

| Row | Consistent | Density | Magnetization | Gravity misfit | Magnetic misfit |
|---|---|---|---|---|---|
| D-GMJINet, paper | 0.708 | 0.686 | 0.749 | 0.567 | 135.929 |
| D-GMJINet, here | 0.7076 | 0.6864 | 0.7490 | 0.5668 | 135.9287 |
| P-GMJINet, paper | 0.733 | 0.708 | 0.769 | 0.240 | 82.644 |
| P-GMJINet, here | 0.7330 | 0.7084 | 0.7689 | 0.2359 | 82.6437 |

D matches to every printed digit. P matches on four of the five numbers; the gravity
misfit reproduces as 0.236 instead of 0.240.

## Figures

`truth/` holds the synthetic model and its anomalies (shared by all variants); the other
four folders hold the inversion of each variant. All names end with the variant tag.

| File | Content |
|---|---|
| `tru_m_grav_regs.png`, `tru_m_mag_regs.png` | true 3-D density / magnetization model |
| `tru_d_grav_regs.png`, `tru_d_mag_regs.png` | synthetic gravity / magnetic anomalies (1 % noise) |
| `tru_m_AA*.png`, `tru_m_BB*.png`, `tru_m_CC*.png` | true model on the three section lines |
| `pre_m_grav_regs*.png`, `pre_m_mag_regs*.png` | recovered density / magnetization (3-D) |
| `pre_m_homo*.png` | recovered consistent-source region (3-D) |
| `pre_m_AA*.png`, `pre_m_BB*.png`, `pre_m_CC*.png` | recovered sections: combined (`_AA`), density (`_AA_grav`), magnetization (`_AA_mag`) |
| `pre_d_grav_regs*.png`, `pre_d_mag_regs*.png` | anomalies predicted by the recovered model |
| `res_d_grav*.png`, `res_d_mag*.png` | data residuals (observed − predicted) |
| `cross_plot_regs*.png` | density–magnetization cross-plot |

The section figures use a true plane slice (fixed `x` for AA/CC, fixed `y` for BB).

## Regenerating

```bash
cd python/multiclass
GMJINET_VARIANT=D  python predict_synthetic.py    # writes *XD.png next to the script
GMJINET_VARIANT=P  python predict_synthetic.py    # *XP.png
GMJINET_VARIANT=VD python predict_synthetic.py    # *VD.png
GMJINET_VARIANT=VP python predict_synthetic.py    # *VP.png
```

Each run prints the five metrics to stdout and writes the figures at 600 dpi. The copies
committed here were downscaled to 1400 px wide and stored as 256-colour PNG to keep the
repository small; re-running the script produces the full-resolution versions.

`DL_DATA_ROOT` must point at the directory holding the datasets and kernel matrices
(see the top-level README).
