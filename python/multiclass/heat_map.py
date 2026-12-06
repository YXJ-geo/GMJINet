from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter

CSV_PATH = Path(r"table_20260713.csv")
OUTPUT_DIR = Path(r"heatmap_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TICK_FONT_SIZE = 18
AXIS_LABEL_FONT_SIZE = 20
TITLE_FONT_SIZE = 18
COLORBAR_LABEL_FONT_SIZE = 20
COLORBAR_TICK_FONT_SIZE = 18
SUPTITLE_FONT_SIZE = 19

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": TICK_FONT_SIZE,
    "axes.labelsize": AXIS_LABEL_FONT_SIZE,
    "axes.titlesize": TITLE_FONT_SIZE,
    "xtick.labelsize": TICK_FONT_SIZE,
    "ytick.labelsize": TICK_FONT_SIZE,
    "axes.linewidth": 0.8,
    "axes.unicode_minus": False,
    "savefig.dpi": 600
})

df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")

df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
)

required_columns = [
    "w1", "w2", "w3", "w4",
    "dice homo", "dice grav", "dice mag",
    "ed grav", "ed mag"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"CSV is missing columns: {missing_columns}\n"
        f"current columns: {df.columns.tolist()}"
    )

df[required_columns] = df[required_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

if df[required_columns].isna().any().any():
    bad_rows = df[df[required_columns].isna().any(axis=1)]
    raise ValueError(
        "Table has empty or non-numeric values: \n"
        f"{bad_rows}"
    )

W2_LEVELS = [1, 10, 25, 50]

W3_LEVELS = [0.5, 1, 5, 10]
W4_LEVELS = [0.5, 1, 5, 10]

DICE_METRICS = [
    "dice homo",
    "dice grav",
    "dice mag"
]

ANNOT_FONT_SIZE = 18

SENSITIVITY_ANNOT_FONT_SIZE = 18

dice_subset = df[
    df["w2"].isin(W2_LEVELS)
    & df["w3"].isin(W3_LEVELS)
    & df["w4"].isin(W4_LEVELS)
]

dice_all_values = dice_subset[DICE_METRICS].to_numpy(
    dtype=float
).ravel()

dice_all_values = dice_all_values[
    np.isfinite(dice_all_values)
]

if dice_all_values.size == 0:
    raise ValueError("No valid Dice data; cannot build a common colour scale.")

DICE_VMIN = np.floor(
    np.nanmin(dice_all_values) * 10
) / 10

DICE_VMAX = np.ceil(
    np.nanmax(dice_all_values) * 10
) / 10

if np.isclose(DICE_VMIN, DICE_VMAX):
    DICE_VMAX = DICE_VMIN + 0.1

DICE_TICKS = np.arange(
    DICE_VMIN,
    DICE_VMAX + 0.05,
    0.1
)

DICE_NORMALIZATION = Normalize(
    vmin=DICE_VMIN,
    vmax=DICE_VMAX
)

METRICS = {
    "dice homo": {
        "label": r"Dice",
        "filename": "heatmap_dice_homo",
        "number_format": ".3f",
        "higher_is_better": True
    },
    "dice grav": {
        "label": r"Dice",
        "filename": "heatmap_dice_grav",
        "number_format": ".3f",
        "higher_is_better": True
    },
    "dice mag": {
        "label": r"Dice",
        "filename": "heatmap_dice_mag",
        "number_format": ".3f",
        "higher_is_better": True
    },
    "ed grav": {
        "label": r"mGal",
        "filename": "heatmap_ed_grav",
        "number_format": ".3f",
        "higher_is_better": False
    },
    "ed mag": {
        "label": r"nT",
        "filename": "heatmap_ed_mag",
        "number_format": ".1f",
        "higher_is_better": False
    }
}

def build_pivot_table(metric, w2_value):

    subset = df[np.isclose(df["w2"], w2_value)]

    pivot_table = subset.pivot_table(
        index="w3",
        columns="w4",
        values=metric,
        aggfunc="mean"
    )

    pivot_table = pivot_table.reindex(
        index=W3_LEVELS,
        columns=W4_LEVELS
    )

    if pivot_table.isna().any().any():
        warnings.warn(
            f"w2={w2_value}, metric={metric} combination is incomplete; "
            "missing positions are left blank."
        )

    return pivot_table

def plot_metric_heatmap(
        metric,
        label,
        filename,
        number_format,
        higher_is_better,
        mark_best=True):

    pivot_tables = {
        w2: build_pivot_table(metric, w2)
        for w2 in W2_LEVELS
    }

    if metric in DICE_METRICS:

        vmin = DICE_VMIN
        vmax = DICE_VMAX

        normalization = DICE_NORMALIZATION

        colorbar_ticks = DICE_TICKS

    else:

        all_values = np.concatenate([
            table.to_numpy(dtype=float).ravel()
            for table in pivot_tables.values()
        ])

        finite_values = all_values[
            np.isfinite(all_values)
        ]

        if finite_values.size == 0:
            raise ValueError(
                f"No valid values for metric {metric}."
            )

        vmin = finite_values.min()
        vmax = finite_values.max()

        if np.isclose(vmin, vmax):
            vmax = vmin + 1e-12

        normalization = Normalize(
            vmin=vmin,
            vmax=vmax
        )

        colorbar_ticks = None

    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(7.6, 7.8),
        sharex=True,
        sharey=True,
        constrained_layout=True
    )

    axes = axes.ravel()
    image = None

    for ax, w2_value in zip(axes, W2_LEVELS):

        table = pivot_tables[w2_value]
        values = table.to_numpy(dtype=float)
        cmap_name = "viridis" if higher_is_better else "viridis_r"
        image = ax.imshow(
            values,
            origin="lower",
            aspect="equal",
            interpolation="nearest",
            vmin=vmin,
            vmax=vmax,
            cmap=cmap_name
        )

        ax.set_title(
            rf"$w_2={w2_value:g}$",
            pad=5
        )

        ax.set_xticks(np.arange(len(W4_LEVELS)))
        ax.set_yticks(np.arange(len(W3_LEVELS)))

        ax.set_xticklabels([
            f"{value:g}" for value in W4_LEVELS
        ])

        ax.set_yticklabels([
            f"{value:g}" for value in W3_LEVELS
        ])

        ax.set_xlabel(
            r"$w_4$"
        )

        ax.set_ylabel(
            r"$w_3$"
        )

        ax.set_xticks(
            np.arange(-0.5, len(W4_LEVELS), 1),
            minor=True
        )

        ax.set_yticks(
            np.arange(-0.5, len(W3_LEVELS), 1),
            minor=True
        )

        ax.grid(
            which="minor",
            linewidth=0.5
        )

        ax.tick_params(
            which="minor",
            bottom=False,
            left=False
        )

        for row_index in range(values.shape[0]):
            for column_index in range(values.shape[1]):

                value = values[row_index, column_index]

                if not np.isfinite(value):
                    continue

                normalized_value = normalization(value)

                display_level = (
                    normalized_value
                    if higher_is_better
                    else 1.0 - normalized_value
                )

                text_color = (
                    "white"
                    if display_level < 0.55
                    else "black"
                )

                ax.text(
                    column_index,
                    row_index,
                    format(value, number_format),
                    ha="center",
                    va="center",
                    fontsize=ANNOT_FONT_SIZE,
                    fontweight="normal",
                    color=text_color
                )

        if mark_best and np.isfinite(values).any():

            if higher_is_better:
                best_flat_index = np.nanargmax(values)
            else:
                best_flat_index = np.nanargmin(values)

            best_row, best_column = np.unravel_index(
                best_flat_index,
                values.shape
            )

            best_rectangle = Rectangle(
                xy=(best_column - 0.5, best_row - 0.5),
                width=1,
                height=1,
                fill=False,
                linewidth=1.8
            )

            ax.add_patch(best_rectangle)

    colorbar = fig.colorbar(
        image,
        ax=axes.tolist(),
        shrink=0.84,
        pad=0.025,
        ticks=colorbar_ticks
    )

    colorbar.set_label(
        label,
        fontsize=COLORBAR_LABEL_FONT_SIZE
    )

    colorbar.ax.yaxis.set_major_formatter(
        FormatStrFormatter("%.1f")
    )

    colorbar.ax.tick_params(
        labelsize=COLORBAR_TICK_FONT_SIZE
    )

    if not higher_is_better:
        colorbar.ax.invert_yaxis()

    fig.suptitle(
        label,
        fontsize=SUPTITLE_FONT_SIZE
    )

    fig.savefig(
        OUTPUT_DIR / f"{filename}.png",
        dpi=600,
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT_DIR / f"{filename}.tif",
        dpi=600,
        bbox_inches="tight"
    )

    plt.close(fig)

SAVE_INDIVIDUAL_FIGURES = True

if SAVE_INDIVIDUAL_FIGURES:

    for metric_name, settings in METRICS.items():

        plot_metric_heatmap(
            metric=metric_name,
            label=settings["label"],
            filename=settings["filename"],
            number_format=settings["number_format"],
            higher_is_better=settings["higher_is_better"],
            mark_best=True
        )

COMBINED_ROWS = [
    ("dice homo", "Dice", "a"),
    ("dice grav", "Dice", "b"),
    ("dice mag", "Dice", "c"),
    ("ed grav", "mGal", "d"),
    ("ed mag", "nT", "e"),
]

COMBINED_FIGSIZE = (10.9, 11.8)
COMB_ANNOT_FONT_SIZE = 15
COMB_TICK_FONT_SIZE = 16
COMB_TITLE_FONT_SIZE = 16
COMB_ROW_LABEL_FONT_SIZE = 16
COMB_AXIS_LABEL_FONT_SIZE = 18
COMB_COLORBAR_LABEL_FONT_SIZE = 17
COMB_COLORBAR_TICK_FONT_SIZE = 15

COMBINED_FILENAME = "heatmap_combined_5x4"

def get_metric_normalization(metric, pivot_tables):

    if metric in DICE_METRICS:
        return DICE_NORMALIZATION, DICE_TICKS

    all_values = np.concatenate([
        table.to_numpy(dtype=float).ravel()
        for table in pivot_tables.values()
    ])

    finite_values = all_values[np.isfinite(all_values)]

    if finite_values.size == 0:
        raise ValueError(f"No valid values for metric {metric}.")

    vmin = finite_values.min()
    vmax = finite_values.max()

    if np.isclose(vmin, vmax):
        vmax = vmin + 1e-12

    return Normalize(vmin=vmin, vmax=vmax), None

def annotate_heatmap_cells(ax, values, normalization,
                           number_format, higher_is_better,
                           font_size):

    for row_index in range(values.shape[0]):
        for column_index in range(values.shape[1]):

            value = values[row_index, column_index]

            if not np.isfinite(value):
                continue

            normalized_value = normalization(value)

            display_level = (
                normalized_value
                if higher_is_better
                else 1.0 - normalized_value
            )

            ax.text(
                column_index,
                row_index,
                format(value, number_format),
                ha="center",
                va="center",
                fontsize=font_size,
                color="white" if display_level < 0.55 else "black"
            )

def mark_best_cell(ax, values, higher_is_better):

    if not np.isfinite(values).any():
        return

    if higher_is_better:
        best_flat_index = np.nanargmax(values)
    else:
        best_flat_index = np.nanargmin(values)

    best_row, best_column = np.unravel_index(best_flat_index, values.shape)

    ax.add_patch(
        Rectangle(
            xy=(best_column - 0.5, best_row - 0.5),
            width=1,
            height=1,
            fill=False,
            linewidth=1.6
        )
    )

def plot_combined_heatmap():

    row_count = len(COMBINED_ROWS)
    column_count = len(W2_LEVELS)

    fig, axes = plt.subplots(
        nrows=row_count,
        ncols=column_count,
        figsize=COMBINED_FIGSIZE,
        sharex=True,
        sharey=True,
        constrained_layout=True
    )

    metric_images = {}

    for row_index, (metric, row_label, letter) in enumerate(COMBINED_ROWS):

        settings = METRICS[metric]
        higher_is_better = settings["higher_is_better"]
        number_format = settings["number_format"]
        cmap_name = "viridis" if higher_is_better else "viridis_r"

        pivot_tables = {
            w2: build_pivot_table(metric, w2)
            for w2 in W2_LEVELS
        }

        normalization, _ = get_metric_normalization(metric, pivot_tables)
        vmin, vmax = normalization.vmin, normalization.vmax

        for column_index, w2_value in enumerate(W2_LEVELS):

            ax = axes[row_index, column_index]
            values = pivot_tables[w2_value].to_numpy(dtype=float)

            image = ax.imshow(
                values,
                origin="lower",
                aspect="equal",
                interpolation="nearest",
                vmin=vmin,
                vmax=vmax,
                cmap=cmap_name
            )

            metric_images.setdefault(metric, image)

            ax.set_xticks(np.arange(len(W4_LEVELS)))
            ax.set_yticks(np.arange(len(W3_LEVELS)))

            ax.set_xticklabels([f"{value:g}" for value in W4_LEVELS])
            ax.set_yticklabels([f"{value:g}" for value in W3_LEVELS])

            ax.tick_params(
                axis="both",
                which="major",
                labelsize=COMB_TICK_FONT_SIZE,
                length=3,
                width=0.8
            )

            ax.set_xticks(
                np.arange(-0.5, len(W4_LEVELS), 1),
                minor=True
            )
            ax.set_yticks(
                np.arange(-0.5, len(W3_LEVELS), 1),
                minor=True
            )
            ax.grid(which="minor", linewidth=0.4)
            ax.tick_params(which="minor", bottom=False, left=False)

            annotate_heatmap_cells(
                ax,
                values,
                normalization,
                number_format,
                higher_is_better,
                COMB_ANNOT_FONT_SIZE
            )

            mark_best_cell(ax, values, higher_is_better)

            if row_index == 0:
                ax.set_title(
                    rf"$w_2={w2_value:g}$",
                    fontsize=COMB_TITLE_FONT_SIZE,
                    pad=4
                )

            if column_index == 0:
                ax.set_ylabel(
                    f"({letter}) {row_label}",
                    fontsize=COMB_ROW_LABEL_FONT_SIZE
                )

    fig.supxlabel(
        r"$w_4$",
        fontsize=COMB_AXIS_LABEL_FONT_SIZE
    )

    fig.supylabel(
        r"$w_3$",
        fontsize=COMB_AXIS_LABEL_FONT_SIZE
    )

    def add_colorbar(image, axes_subset, label, ticks, invert_axis):

        colorbar = fig.colorbar(
            image,
            ax=axes_subset,
            shrink=0.98,
            pad=0.015,
            ticks=ticks
        )

        colorbar.set_label(
            label,
            fontsize=COMB_COLORBAR_LABEL_FONT_SIZE
        )

        colorbar.ax.tick_params(
            labelsize=COMB_COLORBAR_TICK_FONT_SIZE
        )

        colorbar.ax.yaxis.set_major_formatter(
            FormatStrFormatter("%.1f")
        )

        if invert_axis:
            colorbar.ax.invert_yaxis()

    add_colorbar(
        metric_images["dice homo"],
        axes[0:3, :].ravel().tolist(),
        "Dice",
        DICE_TICKS,
        invert_axis=False
    )

    add_colorbar(
        metric_images["ed grav"],
        axes[3, :].tolist(),
        "mGal",
        None,
        invert_axis=True
    )

    add_colorbar(
        metric_images["ed mag"],
        axes[4, :].tolist(),
        "nT",
        None,
        invert_axis=True
    )

    fig.savefig(
        OUTPUT_DIR / f"{COMBINED_FILENAME}.png",
        dpi=600,
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT_DIR / f"{COMBINED_FILENAME}.tif",
        dpi=600,
        bbox_inches="tight"
    )

    plt.close(fig)

plot_combined_heatmap()

def plot_w2_sensitivity_heatmap():

    subset = df[
        np.isclose(df["w3"], 1.0)
        & np.isclose(df["w4"], 1.0)
    ].copy()

    subset = subset.sort_values("w2")

    if subset.empty:
        warnings.warn(
            "No rows with w3=1 and w4=1; "
            "cannot draw the w2 sensitivity heatmap."
        )
        return

    w2_values = subset["w2"].to_numpy()

    fig, axes = plt.subplots(
        nrows=len(METRICS),
        ncols=1,
        figsize=(9.6, 8.6),
        constrained_layout=True
    )

    for ax, (metric_name, settings) in zip(
            axes, METRICS.items()):

        values = subset[
            metric_name
        ].to_numpy(dtype=float)[None, :]

        vmin = np.nanmin(values)
        vmax = np.nanmax(values)

        if np.isclose(vmin, vmax):
            vmax = vmin + 1e-12

        normalization = Normalize(
            vmin=vmin,
            vmax=vmax
        )

        cmap_name = (
            "viridis"
            if settings["higher_is_better"]
            else "viridis_r"
        )

        image = ax.imshow(
            values,
            aspect="auto",
            interpolation="nearest",
            vmin=vmin,
            vmax=vmax,
            cmap=cmap_name
        )

        ax.set_yticks([])

        ax.set_xticks(
            np.arange(len(w2_values))
        )

        ax.set_xticklabels([
            f"{value:g}"
            for value in w2_values
        ])

        ax.set_xlabel(
            r"$w_2$"
        )

        ax.set_title(
            settings["label"],
            loc="left",
            pad=4
        )

        for column_index, value in enumerate(
                values.ravel()):
            normalized_value = normalization(value)

            display_level = (
                normalized_value
                if settings["higher_is_better"]
                else 1.0 - normalized_value
            )

            text_color = (
                "white"
                if display_level < 0.55
                else "black"
            )

            ax.text(
                column_index,
                0,
                format(
                    value,
                    settings["number_format"]
                ),
                ha="center",
                va="center",
                fontsize=SENSITIVITY_ANNOT_FONT_SIZE,
                color=text_color
            )

        if settings["higher_is_better"]:
            best_column = int(np.nanargmax(values))
        else:
            best_column = int(np.nanargmin(values))

        ax.add_patch(
            Rectangle(
                xy=(best_column - 0.5, -0.5),
                width=1,
                height=1,
                fill=False,
                linewidth=1.8
            )
        )

        colorbar = fig.colorbar(
            image,
            ax=ax,
            pad=0.015,
            fraction=0.025
        )

        colorbar.ax.tick_params(
            labelsize=15
        )

        if not settings["higher_is_better"]:
            colorbar.ax.invert_yaxis()

    fig.suptitle(
        r"Sensitivity to $w_2$ at $w_3=w_4=1$",
        fontsize=SUPTITLE_FONT_SIZE
    )

    fig.savefig(
        OUTPUT_DIR / "heatmap_w2_sensitivity.png",
        dpi=600,
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT_DIR / "heatmap_w2_sensitivity.tif",
        dpi=600,
        bbox_inches="tight"
    )

    plt.close(fig)

plot_w2_sensitivity_heatmap()

print(
    "All heatmaps done, saved to: ",
    OUTPUT_DIR.resolve()
)
