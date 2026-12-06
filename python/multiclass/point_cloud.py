import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter
from mpl_toolkits.mplot3d import Axes3D

df = pd.read_csv("table_20260713.csv")
DICE_METRICS = ["dice homo", "dice grav", "dice mag"]
ED_METRICS = ["ed grav", "ed mag"]
ALL_METRICS = DICE_METRICS + ED_METRICS

for col in ALL_METRICS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

x = np.log10(df["w2"].values)
y = np.log10(df["w3"].values)
z = np.log10(df["w4"].values)

target_mask = (df["w2"] == 25) & (df["w3"] == 1) & (df["w4"] == 1)
target_idx = np.where(target_mask)[0]

DICE_VMIN = 0.59
DICE_VMAX = 0.71

DICE_TICKS = np.linspace(0.6, 0.7, 5)
DICE_VMIN_MAG = 0.64
DICE_VMAX_MAG = 0.76
DICE_TICKS_MAG = np.linspace(0.65, 0.75, 5)

EDG_VMIN = -2.3
EDG_VMAX = 0
EDG_TICKS = np.linspace(-2, -0, 5)
EDM_VMIN = -450
EDM_VMAX = 0
EDM_TICKS = np.linspace(-400, 0, 5)

X_TICKS = np.arange(-1, 2.01, 0.5)
Y_TICKS = np.arange(-0.5, 1.01, 0.5)
Z_TICKS = np.arange(-0.5, 1.01, 0.5)

CB_LABEL = {
    "dice homo": "Dice",
    "dice grav": "Dice",
    "dice mag": "Dice",
    "ed grav": "Ed (mGal)",
    "ed mag": "Ed (nT)",
}

def plot_3d_cloud(metric_name, is_dice=True):
    vals = df[metric_name].values
    mask = ~np.isnan(vals)
    n = mask.sum()
    if n == 0:
        print(f"[skip] {metric_name}: no valid data")
        return

    xv, yv, zv, vv = x[mask], y[mask], z[mask], vals[mask]

    if is_dice:
        if metric_name == "dice mag":
            color_vals = vv

            cb_ticks = DICE_TICKS_MAG
            cb_formatter = FuncFormatter(lambda val, pos: f"{val:.2f}")
            norm = Normalize(vmin=DICE_VMIN_MAG, vmax=DICE_VMAX_MAG)
        else:
            color_vals = vv

            cb_ticks = DICE_TICKS
            cb_formatter = FuncFormatter(lambda val, pos: f"{val:.2f}")
            norm = Normalize(vmin=DICE_VMIN, vmax=DICE_VMAX)
    elif metric_name== 'ed grav':
        color_vals = -vv

        cb_ticks = EDG_TICKS

        cb_formatter = FuncFormatter(lambda val, pos: f"{val:.1f}")
        norm = Normalize(vmin=EDG_VMIN, vmax=EDG_VMAX)
    else:
        color_vals = -vv

        cb_ticks = EDM_TICKS

        cb_formatter = FuncFormatter(lambda val, pos: f"{val:.0f}")
        norm = Normalize(vmin=EDM_VMIN, vmax=EDM_VMAX)

    fig = plt.figure(figsize=(10, 8.5))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        xv, yv, zv,
        c=color_vals, cmap="viridis", norm=norm,
        s=80, edgecolors="black", linewidths=0.1,
        depthshade=False, alpha=0.95
    )

    if len(target_idx) > 0 and mask[target_idx[0]]:
        tx = x[target_idx[0]]
        ty = y[target_idx[0]]
        tz = z[target_idx[0]]
        ax.scatter(
            tx, ty, tz,
            s=160, facecolors="none",
            edgecolors=[1,0,0,1], linewidths=2,
            depthshade=False, zorder=5
        )

        ax.text(
            tx + 0.06, ty + 0.06, tz + 0.06,
            r"$w2$=25, $w3$=1, $w4$=1",
            color=[1,0,0,1], fontsize=10,
            zorder=5
        )

    ax.set_xlim(-1, 2)
    ax.set_ylim(-0.5, 1)
    ax.set_zlim(-0.5, 1)
    ax.set_xticks(X_TICKS)
    ax.set_yticks(Y_TICKS)
    ax.set_zticks(Z_TICKS)

    ax.tick_params(axis="x", which="both", length=0)
    ax.tick_params(axis="y", which="both", length=0)
    ax.tick_params(axis="z", which="both", length=0)

    ax.set_xlabel(r"$\log_{10}(w_2)$", fontsize=12, labelpad=10)
    ax.set_ylabel(r"$\log_{10}(w_3)$", fontsize=12, labelpad=10)
    ax.set_zlabel(r"$\log_{10}(w_4)$", fontsize=12, labelpad=10)
    ax.view_init(elev=25, azim=-55)
    ax.grid(True, alpha=0.3)

    cbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap="viridis"),
        ax=ax, shrink=0.65, pad=0.12, ticks=cb_ticks, format=cb_formatter
    )
    cbar.set_label(CB_LABEL[metric_name], fontsize=11)
    cbar.ax.tick_params(labelsize=9, length=0)

    ax.set_title(f"{metric_name}", fontsize=14, pad=18)

    safe_name = metric_name.replace(" ", "_")
    out_path = f"cloud3d_{safe_name}.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out_path}  (points: {n})")

if __name__ == "__main__":
    print("=" * 55)
    print("  3-D sensitivity point cloud (highlight w2=25, w3=1, w4=1)")
    print(f"  w2 axis: [-1, 2] step=0.5")
    print(f"  w3/w4 axes: [-1, 1] step=0.5")

    print("=" * 55)

    for m in DICE_METRICS:
        plot_3d_cloud(m, is_dice=True)

    for m in ED_METRICS:
        plot_3d_cloud(m, is_dice=False)

    print("\nDone。")
