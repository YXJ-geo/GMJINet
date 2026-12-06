
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

df = pd.read_csv("table_20260713.csv")

PARAMS = ["w2", "w3", "w4"]
METRICS = ["dice homo", "dice grav", "dice mag", "ed grav", "ed mag"]

METRIC_DIRECTION = {
    "dice homo": True,
    "dice grav": True,
    "dice mag": True,
    "ed grav": False,
    "ed mag": False,
}

for col in METRICS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

TRI_HEIGHT = np.sqrt(3) / 2

def log10_to_norm11(values):
    log_vals = np.log10(values)
    vmin, vmax = log_vals.min(), log_vals.max()

    norm = 2 * (log_vals - vmin) / (vmax - vmin) - 1
    return norm

def norm11_to_barycentric(a_n, b_n, c_n):
    a = (a_n + 1) / 2
    b = (b_n + 1) / 2
    c = (c_n + 1) / 2
    total = a + b + c
    return a / total, b / total, c / total

def barycentric_to_cartesian(a, b, c):
    a, b, c = np.asarray(a), np.asarray(b), np.asarray(c)
    x = b + 0.5 * c
    y = TRI_HEIGHT * c
    return x, y

param_norm = {}
for p in PARAMS:
    param_norm[p] = log10_to_norm11(df[p].values)

a_n = param_norm["w2"]
b_n = param_norm["w3"]
c_n = param_norm["w4"]
a, b, c = norm11_to_barycentric(a_n, b_n, c_n)
px, py = barycentric_to_cartesian(a, b, c)

def draw_ternary_frame(ax):

    v0 = np.array([0.0, 0.0])
    v1 = np.array([1.0, 0.0])
    v2 = np.array([0.5, TRI_HEIGHT])

    frame = np.vstack([v0, v1, v2, v0])
    ax.plot(frame[:, 0], frame[:, 1], "k-", linewidth=1.5, zorder=3)

    pad = 0.04

    ax.text(0, -pad, "-1", ha="center", va="top", fontsize=12)
    ax.text(1, -pad, "1", ha="center", va="top", fontsize=12)

    dx, dy = pad * 0.5, pad * TRI_HEIGHT
    ax.text(1 + dx, 0 + dy, "-1", ha="left", va="center", fontsize=12, rotation=-60)
    ax.text(0.5 + dx, TRI_HEIGHT + dy, "1", ha="left", va="center", fontsize=12, rotation=-60)

    ax.text(0 - dx, 0 + dy, "-1", ha="right", va="center", fontsize=12, rotation=60)
    ax.text(0.5 - dx, TRI_HEIGHT + dy, "1", ha="right", va="center", fontsize=12, rotation=60)

    ax.text(0.5, -0.08, "log$_{10}$w2", ha="center", fontsize=12)
    ax.text(0.8, TRI_HEIGHT / 2, "log$_{10}$w3", ha="center",
            fontsize=12, rotation=-60)
    ax.text(0.2, TRI_HEIGHT / 2, "log$_{10}$w4 ", ha="center",
            fontsize=12, rotation=60)

def plot_ternary(metric_name, direction_positive=True):
    values = df[metric_name].values
    valid_mask = ~pd.isna(values)
    n_valid = valid_mask.sum()

    if n_valid == 0:
        print(f"[skip] metric [{metric_name}] no valid data")
        return

    valid_px = px[valid_mask]
    valid_py = py[valid_mask]
    valid_vals = values[valid_mask]

    if direction_positive:
        color_vals = valid_vals
    else:
        color_vals = -valid_vals

    fig, ax = plt.subplots(figsize=(9, 8.5))
    draw_ternary_frame(ax)

    sc = ax.scatter(valid_px, valid_py, c=color_vals, cmap="jet",
                    s=80, edgecolors="black", linewidths=0.1, zorder=2.5)

    sm = ScalarMappable(norm=Normalize(vmin=color_vals.min(), vmax=color_vals.max()),
                        cmap="jet")
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.02)
    cbar.ax.set_ylabel(metric_name, fontsize=11)
    cbar.ax.tick_params(labelsize=9)

    ax.set_title(f"{metric_name}", fontsize=14, pad=25)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-0.2, 1.22)
    ax.set_ylim(-0.15, TRI_HEIGHT + 0.18)

    safe_name = metric_name.replace(" ", "_")
    out_path = f"ternary_{safe_name}.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out_path}  (points: {n_valid})")

if __name__ == "__main__":
    print("=" * 50)
    print("Parameter ranges (raw):")
    for p in PARAMS:
        print(f"  {p}: {sorted(df[p].unique())}")
    print(f"\nTotal parameter combinations: {len(df)}")
    print("Axes: log10 scaled to [-1, 1]")
    print("=" * 50)

    for metric in METRICS:
        plot_ternary(metric, direction_positive=METRIC_DIRECTION[metric])

    print("\nDone！")
