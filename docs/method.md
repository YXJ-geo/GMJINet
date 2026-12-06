# Method notes (as implemented)

This page describes what the code actually does, in the order the data flows. It
mirrors `python/multiclass/`, the pipeline used for the paper.

---

## 1. Problem setting

Recover two 3-D property distributions from two surface anomaly grids:

* density `ρ` (5 classes, `0.4 / 0.5 / 0.6 / 0.7 / 0.8` × 10³ kg·m⁻³)
* magnetization `M` (5 classes, `16 / 21 / 27 / 33 / 39` A·m⁻¹)

on a `56 × 64 × 24` grid of 300 m cubes (16.8 × 19.2 × 7.2 km), with the observation
surface at `z = -0.1 m`. The forward operators are the dense kernel matrices `G_grav`
and `G_mag` (see `docs/data_format.md`), so the observed grid is `d = G·m` with `m`
flattened in Fortran order.

Instead of regressing a continuous property field, the network predicts a **per-class
occupancy map** for each modulus: 5 sigmoid channels for density and 5 for
magnetization. A class is "present" where its channel exceeds a threshold; the
thresholds (`w_grav`, `w_mag`) are set per experiment.

---

## 2. Network — `MBIOVnet` (`MBIOVnet.py`)

The 2-D anomaly grids are promoted to 3-D by treating the survey as a thin slab:
`InputFusion` / `InputTransition` upsample the two `(64, 56)` maps along `z` and apply a
3-D convolution to produce a 16-channel 3-D input.

```
                    ┌── Task1Encoder (32→16→8) ──┐
 d_grav (1,64,56) ──┤                             ├── SharedEncoder ── DynamicDecouple ──┬── Task1Decoder ──► ρ classes (5)
                    │                             │        (channel attention →       │
 d_mag  (1,64,56) ──┴── Task2Encoder (32→16→8) ──┘         two task masks)           └── Task2Decoder ──► M classes (5)
                                                                                              │
                                                                                    PropertyShapeAttention
                                                                                    (one 3-D mask per class)
```

| Component | Role |
|---|---|
| `Task1Encoder` / `Task2Encoder` | modality-specific encoders (32 → 16 → 8 resolution) |
| `SharedEncoder` | concatenates both feature stacks, convolves at the coarsest scale |
| `DynamicDecouple` | channel attention that splits shared features into one mask per task |
| `Task1Decoder` / `Task2Decoder` | upsample back to `56 × 64 × 24` |
| `PropertyShapeAttention` | per-property-class 3-D shape mask, so each class channel can localise independently |

Output activation is `nla="none"`: the loss functions apply their own sigmoid /
softmax handling.

Baseline in the same folder: `MIMO_VNet.py` (multi-input multi-output VNet), used by
`finetune_regular_vnet.py` for the architecture comparison.

---

## 3. Stage 1 — supervised multiclass pre-training (`train_pretrain.py`)

Trained on pairs `(d_grav, d_mag) → (m_grav, m_mag)` from the synthetic datasets, where
each property channel is a binary occupancy map.

Loss (`Methods.py`): multi-label Dice / BCE combinations, `Multi_binary_dice_loss` or
`stable_dice_bce_loss` (Dice + BCE with a configurable `dice_weight`), applied per
class and averaged; the joint objective is `0.5·(L_grav + L_mag)`.

Reference settings: batch size 32, Adam `1e-3`, `StepLR(step=30, γ=0.5)`,
early stopping with patience 10, 30–80 epochs.

---

## 4. Stage 2 — physics-constrained fine-tuning (`finetune_*.py`)

The pre-trained network is adapted to a target (a synthetic test case or a field
survey). Only the output layers stay trainable by default:

* `freeze_module()` is applied to `task1encoder`, `task2encoder`, `shared_encoder`, and
  to the decoder upsampling / property-attention blocks;
* individual output channels are unfrozen per experiment (selected classes only).

The objective (see `finetune_field.py`, the final loss assembly):

```
L_grav = w1g·L_data + w2g·L_struct + w3g·L_smooth + w4g·L_depth
L_mag  = w1m·L_data + w2m·L_struct + w3m·L_smooth + w4m·L_depth
L      = 0.5·(L_grav + L_mag)
```

| Term | Implementation |
|---|---|
| `L_data` | `RMSE` between the observed grid and `G·m̂` computed with the kernel matrix on GPU (`pre_d = G @ vec_F(m̂)`, both normalised with the training-set mean/std) |
| `L_struct` | `1 − Dice(soft_mask_grav, soft_mask_mag)`: a differentiable soft mask `σ((m̂ − w)·T − 5)` replaces the hard threshold, then a soft Dice measures structural agreement between the two recovered models |
| `L_smooth` | `body_smooth_loss` — smoothness inside the recovered bodies |
| `L_depth` | depth weighting, `1/z^{3/2}` for gravity and `1/z^{1}` for magnetics |
| annealing | `w2g`, `w2m` decay linearly from their initial values to `model_weight_final` over the run, so structural agreement dominates early and data fit late |

Fine-tuning can run for many thousands of epochs (up to ~12 000 in the paper runs), so
it dominates the compute budget; the script keeps the best / last checkpoints next to
itself.

---

## 5. Inversion, evaluation, figures

| Script | Output |
|---|---|
| `predict_synthetic.py` | inverted models, cross-plots, depth slices for synthetic cases |
| `predict_field.py` | inverted density / magnetization for the field survey, plus anomaly fit |
| `evaluate_testset.py`, `evaluate_dice_misfit.py` | Dice, RMSE, R², MAE; Dice-vs-misfit trade-off curves |
| `heat_map.py`, `point_cloud.py`, `triangle_map.py` | statistical / 3-D visualisations |
| `plot_*.py` | loss and metric curves |

`Methods.py` holds the shared loss functions, metrics, normalisation statistics and the
plotting helpers (`plot_xoy`, `plot_xoy_with_border`, …) used by all of the above.

---

## 6. Known simplifications

* Normalisation statistics are computed once from the training split and reused; they
  are not part of the released artefacts.
* Thresholds `w_grav`, `w_mag` are experiment settings, set at the top of each script.
* The forward operator is dense and held in memory; no wavelet/born approximation is
  used, which is why full runs need a GPU with several GB free.
