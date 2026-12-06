

import os as _os

_DATA_ROOT = _os.environ.get('DL_DATA_ROOT', '../Forward_modeling')
import scipy.io as scio
import pandas as pd
import numpy as np
import torch
import random
import time
import os
import h5py

from tqdm import tqdm
from torchsummary import summary
from torch.cuda.amp import autocast, GradScaler

from MIMO_VNet import MIMO_VNet
from MBIOVnet import *

from MakeDataset import MakeDataset
from Methods import *

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import Locator, MaxNLocator

if __name__ == '__main__':
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

    plt.rc('font', family='Times New Roman', size=16)
    cuda = True if torch.cuda.is_available() else False
    print(torch.cuda.is_available())

    test_num = 3200

    batch_size_val = 16
    num_workers_val = 0

    density = 0.6
    magnetization = 27
    density_list = [0.4, 0.5, 0.6, 0.7, 0.8]
    magnetization_list = [16, 21, 27, 33, 39]
    L = 300
    pad = 3
    nx = 56
    ny = 64
    nz = 24
    xobs = 56
    yobs = 64

    epochs = 80
    eval_epoch = 80

    NUM_CLASSES_GRAV = len(density_list)
    NUM_CLASSES_MAG = len(magnetization_list)

    enabled = True

    noise_levels = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15]
    noise_seeds = [11]

    filepath_test_grav = _DATA_ROOT + r'/Generate_data/data56x64_Jining_multibodyCB/test_part_grav/data{}.mat'
    filepath_test_mag = _DATA_ROOT + r'/Generate_data/data56x64_Jining_multibodyCB/test_part_mag/data{}.mat'

    train_conditions = [
        (r'pretrained_mbiovnet_ep', '1% noise training'),
        (r'pretrained_mbiovnet_ep', 'Noise-free training'),
    ]

    filepath_loss = './mbiovnet_noise_ladder_test.csv'
    filepath_table = './mbiovnet_noise_ladder_mean.csv'

    print('__Plotting Noise Robustness Curve__')
    df = pd.read_csv(filepath_loss)

    df.groupby(['TRAIN', 'noise(%)'])[['HOMO DICE', 'GRAV DICE', 'MAG DICE']].agg(['mean', 'std']).round(4).to_csv(filepath_table)

    plt.rcParams.update({'font.size': 28, 'axes.titlesize': 28, 'axes.labelsize': 28,
                         'xtick.labelsize': 28, 'ytick.labelsize': 28, 'legend.fontsize': 28})

    metrics = [('GRAV DICE', '(a) Inverted density mask', './mbiovnet_noise_ladder_density.png'),
               ('MAG DICE', '(b) Inverted magnetization mask', './mbiovnet_noise_ladder_magnetization.png'),
               ('HOMO DICE', '(c) Inverted consistent source', './mbiovnet_noise_ladder_consistent_source.png')]
    colors = ['red', 'blue']
    markers = ['o', 's']

    for metric, title, filepath_fig in metrics:
        fig, ax = plt.subplots(figsize=(8, 7))
        for idx, (filepath_nn_params, train_tag) in enumerate(train_conditions):
            sub = df[df['TRAIN'] == train_tag].groupby('noise(%)')[metric].agg(['mean', 'std'])
            ax.plot(sub.index.values, sub['mean'].values,
                    color=colors[idx], marker=markers[idx], markersize=10, linewidth=4,
                    label=train_tag, alpha=0.9)
        ax.set_title(title, fontsize=28, fontweight='bold')
        ax.set_xlabel('Noise level (%)', fontsize=28, fontweight='bold')
        ax.set_ylabel('Dice', fontsize=28, fontweight='bold')
        ax.set_xticks([0, 1, 3, 5, 10, 15])
        ax.set_xlim(-0.4, 15.6)
        ax.set_ylim(0, 0.85)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=4)
        ax.legend(loc='upper right', fontsize=28, framealpha=0.9)
        plt.tight_layout()
        try:
            plt.savefig(filepath_fig, dpi=600, bbox_inches='tight')
        except OSError:

            filepath_fig = filepath_fig.replace('noise_ladder', 'NoiseLadder')
            plt.savefig(filepath_fig, dpi=600, bbox_inches='tight')
        print('Figure saved to: {}'.format(filepath_fig))
        plt.close(fig)

    release_gpu_memory()
