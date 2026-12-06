# ---------------------------------------------------------------------------
# Data locations. Override with environment variables instead of editing code:
#   DL_DATA_ROOT   synthetic datasets / kernel matrices  (default ../Forward_modeling)
#   DL_FIELD_ROOT  field data (Jining survey)            (default ../Fielddata)
# ---------------------------------------------------------------------------
import os as _os

_DATA_ROOT = _os.environ.get('DL_DATA_ROOT', '../Forward_modeling')
_FIELD_ROOT = _os.environ.get('DL_FIELD_ROOT', '../Fielddata')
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
matplotlib.use('Agg')  # 后台运行时只保存图片、不弹窗
import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import Locator, MaxNLocator

if __name__ == '__main__':
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

    plt.rc('font', family='Times New Roman', size=16)
    cuda = True if torch.cuda.is_available() else False
    print(torch.cuda.is_available())

    # -------------------------- 1. 提前定义全局参数 + 数值转索引/one-hot函数 --------------------------
    # # # # # 测区/训练参数（保持你的原有值）
    # val_num_cuboid = 32
    # val_num_random = 32

    test_num = 3200

    batch_size_val = 16
    num_workers_val = 0  # 测试数据常驻内存，num_workers 取 0，避免 Windows 多进程反复拷贝大张量

    # 物性参数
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

    # 网络训练参数
    epochs = 80
    eval_epoch = 80  # 噪声阶梯实验取最后一轮权重，两组训练条件保持一致
    # 多分类
    NUM_CLASSES_GRAV = len(density_list)
    NUM_CLASSES_MAG = len(magnetization_list) # 多分类类别数

    enabled = True

    # 测试阶段噪声阶梯（比例，相对单样本最大幅值；与训练阶段加噪方式完全一致）
    noise_levels = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15]
    noise_seeds = [11]  # 每个噪声水平固定 1 次随机数种子，保证结果可复现

    # # 文件路径（保持原有）
    filepath_test_grav = _DATA_ROOT + r'/Generate_data/data56x64_Jining_multibodyCB/test_part_grav/data{}.mat'
    filepath_test_mag = _DATA_ROOT + r'/Generate_data/data56x64_Jining_multibodyCB/test_part_mag/data{}.mat'

    # 两组训练条件的权重前缀（{}.pth 为轮次编号）：1%含噪训练 / 无噪训练
    train_conditions = [
        (r'Param_MBIOVnet_变物性数据集_注意力', '1% noise training'),
        (r'Param_MBIOVnet_变物性数据集_注意力_无噪', 'Noise-free training'),
    ]

    filepath_loss = './MBIOVnet_噪声阶梯_测试集.csv'
    filepath_table = './MBIOVnet_噪声阶梯_均值表.csv'

    # -------------------------- 5. 噪声阶梯曲线（含均值±标准差） --------------------------
    print('__Plotting Noise Robustness Curve__')
    df = pd.read_csv(filepath_loss)
    # 汇总均值/标准差，便于直接写入回复信与表格
    df.groupby(['TRAIN', 'noise(%)'])[['HOMO DICE', 'GRAV DICE', 'MAG DICE']].agg(['mean', 'std']).round(4).to_csv(filepath_table)

    # 每张子图单独成图（单种子、无误差棒），按 GJI 版心设计画幅
    plt.rcParams.update({'font.size': 28, 'axes.titlesize': 28, 'axes.labelsize': 28,
                         'xtick.labelsize': 28, 'ytick.labelsize': 28, 'legend.fontsize': 28})

    metrics = [('GRAV DICE', '(a) Inverted density mask', './MBIOVnet_噪声阶梯_Density.png'),
               ('MAG DICE', '(b) Inverted magnetization mask', './MBIOVnet_噪声阶梯_Magnetization.png'),
               ('HOMO DICE', '(c) Inverted consistent source', './MBIOVnet_噪声阶梯_ConsistentSource.png')]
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
            # 极少数情况下中文文件名会被占用/拒绝写入，退回 ASCII 文件名
            filepath_fig = filepath_fig.replace('噪声阶梯', 'NoiseLadder')
            plt.savefig(filepath_fig, dpi=600, bbox_inches='tight')
        print('图片已保存至：{}'.format(filepath_fig))
        plt.close(fig)

    release_gpu_memory()
