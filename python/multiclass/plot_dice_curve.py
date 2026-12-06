import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import re

csv_path = './gmjinet_dice_curve_test.csv'

save_path = './GMJINet-Dice_Curve_Plot_test.png'

plot_title = 'Dice Coefficient Curve on Testing Set'

x_label = 'Epochs'
y_label = 'Dice'

colors = ['red', 'blue', (50/255, 255/255, 50/255)]

markers = ['o', 's', '^']

labels = ['Inverted Density Mask', 'Inverted Magnetization Mask', 'Inverted Consistent Source']

start_epoch_for_mean = 20

def plot_dice_curve():

    try:
        df = pd.read_csv(csv_path)

        required_cols = ['epoch', 'GRAV DICE', 'MAG DICE', 'HOMO DICE']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"CSV is missing required column: {col}")

        def extract_tensor_value(tensor_str):

            match = re.search(r'tensor\(([-+]?\d*\.\d+|\d+)', str(tensor_str))
            if match:
                return float(match.group(1))
            else:
                return None

        df['GRAV DICE'] = df['GRAV DICE'].apply(extract_tensor_value)
        df['MAG DICE'] = df['MAG DICE'].apply(extract_tensor_value)
        df['HOMO DICE'] = df['HOMO DICE'].apply(extract_tensor_value)

        df = df.dropna(subset=required_cols)
        df = df[df['GRAV DICE'].between(0, 1)]
        df = df[df['MAG DICE'].between(0, 1)]
        df = df[df['HOMO DICE'].between(0, 1)]
        print(f"Loaded CSV with {len(df)} epochs")

        df_filtered = df[df['epoch'] >= start_epoch_for_mean]
        if len(df_filtered) == 0:
            print(f"Warning: start epoch {start_epoch_for_mean} exceeds the maximum epoch {df['epoch'].max()}; cannot compute the mean.")
        else:

            grav_mean = round(df_filtered['GRAV DICE'].mean(), 4)
            mag_mean = round(df_filtered['MAG DICE'].mean(), 4)
            homo_mean = round(df_filtered['HOMO DICE'].mean(), 4)

            print(f"\n===== Epoch {start_epoch_for_mean} — mean Dice after it =====")
            print(f"{labels[0]} mean: {grav_mean:.4f}")
            print(f"{labels[1]} mean: {mag_mean:.4f}")
            print(f"{labels[2]} mean: {homo_mean:.4f}")
            mean_results = {
                'grav': grav_mean,
                'mag': mag_mean,
                'homo': homo_mean
            }

    except FileNotFoundError:
        print(f"Error: CSV not found at {csv_path}")
        return
    except Exception as e:
        print(f"Failed to read CSV: {str(e)}")
        return

    epochs = df['epoch'].values
    grav_dice = df['GRAV DICE'].values
    mag_dice = df['MAG DICE'].values
    homo_dice = df['HOMO DICE'].values

    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 20
    plt.rcParams['axes.linewidth'] = 1.2
    plt.figure(figsize=(8, 7))

    plt.plot(epochs, grav_dice, color=colors[0], marker=markers[0],
             markersize=6, linewidth=2, label=labels[0], alpha=0.9)
    plt.plot(epochs, mag_dice, color=colors[1], marker=markers[1],
             markersize=6, linewidth=2, label=labels[1], alpha=0.9)
    plt.plot(epochs, homo_dice, color=colors[2], marker=markers[2],
             markersize=6, linewidth=2, label=labels[2], alpha=0.9)

    if len(df_filtered) > 0:

        annotation_text = (
            f"           Mean Dice (Epoch ≥ {start_epoch_for_mean})\n"
            f"Inverted Density Mask: {grav_mean:.4f}\n"
            f"Inverted Magnetization Mask: {mag_mean:.4f}\n"
            f"Inverted Consistent Source: {homo_mean:.4f}"
        )

        plt.text(
            x=epochs.max() * 0.29,
            y=0.6,
            s=annotation_text,
            fontsize=20,
            fontweight='normal',
            bbox=dict(boxstyle="round,pad=0.4", facecolor='white', edgecolor='gray', alpha=0.9),
            verticalalignment='top',
            horizontalalignment='left'
        )

    plt.xlabel(x_label, fontsize=20, fontweight='bold')
    plt.ylabel(y_label, fontsize=20, fontweight='bold')
    plt.title(plot_title, fontsize=20, fontweight='bold', pad=20)
    plt.xlim(epochs.min(), epochs.max())
    plt.ylim(0, 1.0)
    plt.grid(True, alpha=0.3, linestyle='--', linewidth=1)
    plt.legend(loc='lower right', fontsize=20, framealpha=0.9)

    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    print(f"\nFigure saved to: {save_path}")

    plt.show()

if __name__ == '__main__':
    plot_dice_curve()
