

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

    def value_to_index(m_prop, prop_list, tol=1e-6):
        index = np.full_like(m_prop, fill_value=-1, dtype=np.int64)

        for idx, target_val in enumerate(prop_list):
            index[np.isclose(m_prop, target_val, atol=tol)] = idx
        return index

    def index_to_binary_masks(index, num_classes):
        nx, ny, nz = index.shape

        binary_masks = np.zeros((num_classes, nx, ny, nz), dtype=np.float32)

        for c in range(num_classes):
            binary_masks[c] = (index == c)
        return binary_masks

    def density_value_to_binary_masks(m_grav, num_classes, prop_list):
        index = value_to_index(m_grav, prop_list)
        return index_to_binary_masks(index, num_classes)

    def mag_value_to_binary_masks(m_mag, num_classes, prop_list):
        index = value_to_index(m_mag, prop_list)
        return index_to_binary_masks(index, num_classes)

    print('__Loading Testing Data__')
    stt = time.time()
    test_d_grav = []
    test_m_grav = []
    test_d_mag = []
    test_m_mag = []

    for i in range(test_num):
        data = scio.loadmat(filepath_test_grav.format(i))
        m = data['m']
        d = data['d']
        d = np.nan_to_num(d)
        d = np.reshape(d, (1, xobs, yobs), order='F')
        d = d.T.transpose(2, 0, 1)
        m = np.reshape(m, (nx, ny, nz), order='F')

        m_multiprop_masks = density_value_to_binary_masks(m, NUM_CLASSES_GRAV, density_list)

        test_d_grav.append(d)
        test_m_grav.append(m_multiprop_masks)

    for i in range(test_num):
        data = scio.loadmat(filepath_test_mag.format(i))
        m = data['m']
        d = data['d']
        d = np.nan_to_num(d)
        d = np.reshape(d, (1, xobs, yobs), order='F')
        d = d.T.transpose(2, 0, 1)
        m = np.reshape(m, (nx, ny, nz), order='F')

        m_multiprop_masks = mag_value_to_binary_masks(m, NUM_CLASSES_MAG, magnetization_list)

        test_d_mag.append(d)
        test_m_mag.append(m_multiprop_masks)

    edt = time.time()
    print('__Done__{}s'.format(edt - stt))

    print('__Ruffling Data__')
    stt = time.time()
    random.seed(2e3)
    random.shuffle(test_d_grav)
    random.seed(2e3)
    random.shuffle(test_m_grav)
    random.seed(2e3)
    random.shuffle(test_d_mag)
    random.seed(2e3)
    random.shuffle(test_m_mag)
    edt = time.time()
    print('__Done__{}s'.format(edt - stt))

    print('__Transforming Data Type__')
    stt = time.time()

    test_d_grav_raw = np.array(test_d_grav).astype(float)
    test_d_mag_raw = np.array(test_d_mag).astype(float)
    test_m_grav = np.array(test_m_grav).astype(float)
    test_m_grav = torch.tensor(test_m_grav, dtype=torch.float32)
    test_m_mag = np.array(test_m_mag).astype(float)
    test_m_mag = torch.tensor(test_m_mag, dtype=torch.float32)
    edt = time.time()
    print('__Done__{}s'.format(edt - stt))

    tra_d_grav_mean = 2.947265625
    tra_d_grav_std = 3.919921875
    tra_d_mag_mean = 307.0
    tra_d_mag_std = 1201.0

    def add_noise_to_data(d_raw, level, seed):
        if level <= 0:
            return torch.tensor(d_raw, dtype=torch.float16)
        rng = np.random.RandomState(seed)
        d_noisy = np.empty_like(d_raw)
        for i in range(len(d_raw)):
            sigma = level * np.max(d_raw[i])
            d_noisy[i] = d_raw[i] + rng.normal(0, sigma, d_raw[i].shape)
        return torch.tensor(d_noisy, dtype=torch.float16)

    def make_test_loader(d_raw, m_tensor, level, seed, mean, std):
        d_noisy = add_noise_to_data(d_raw, level, seed)
        d_normalized = Zscore_Normalization_Val_t(d_noisy, mean, std)
        dataset = MakeDataset(d_normalized, m_tensor)
        loader = torch.utils.data.DataLoader(dataset=dataset, batch_size=batch_size_val,
                                             shuffle=False, num_workers=num_workers_val, pin_memory=False)
        return loader

    model = MBIOVnet(nla="none", num_classes_grav=NUM_CLASSES_GRAV, num_classes_mag=NUM_CLASSES_MAG)
    model.cuda()

    def dice(pre_logits, tru, smooth=1e-6, dice_weight=0.5):
        p = torch.sigmoid(pre_logits)

        intersection = (p * tru).sum(dim=[2, 3, 4])
        union = p.sum(dim=[2, 3, 4]) + tru.sum(dim=[2, 3, 4])

        dice = (2. * intersection + smooth) / (union + smooth).clamp_min(smooth)
        return dice.mean()

    lossfn = dice
    summary(model, input_size=[(1, ny, nx), (1, ny, nx)])

    loss_file = pd.DataFrame(
        columns=['noise(%)', 'seed', 'TRAIN', 'HOMO DICE', 'GRAV DICE', 'MAG DICE'])
    loss_file.to_csv(filepath_loss, index=False)

    start_time = time.time()

    for level in noise_levels:
        for seed in noise_seeds:

            val_loader_grav = make_test_loader(test_d_grav_raw, test_m_grav, level, seed,
                                               tra_d_grav_mean, tra_d_grav_std)
            val_loader_mag = make_test_loader(test_d_mag_raw, test_m_mag, level, seed,
                                              tra_d_mag_mean, tra_d_mag_std)

            for filepath_nn_params, train_tag in train_conditions:
                model.load_state_dict(torch.load(filepath_nn_params+'{}.pth'.format(eval_epoch)))

                val_loader_joint = zip(val_loader_grav, val_loader_mag)
                iters = 0

                batch_val_loss_grav = []
                batch_val_loss_mag = []
                batch_val_loss_joint = []

                model.eval()

                for (tru_d_grav, tru_m_grav), (tru_d_mag, tru_m_mag) in tqdm(val_loader_joint, desc=f"Noise {level*100:.0f}% | {train_tag} | Epoch {eval_epoch}", total=len(val_loader_grav)):
                    with torch.no_grad() and torch.amp.autocast(device_type='cuda', enabled=enabled):
                        pre_m_grav, pre_m_mag = model(tru_d_grav.cuda(), tru_d_mag.cuda())

                        pre_m_grav = pre_m_grav.max(dim=1, keepdim=True)[0]
                        pre_m_mag = pre_m_mag.max(dim=1, keepdim=True)[0]
                        tru_m_grav = tru_m_grav.max(dim=1, keepdim=True)[0]
                        tru_m_mag = tru_m_mag.max(dim=1, keepdim=True)[0]

                        val_loss_grav = lossfn(pre_m_grav, tru_m_grav.cuda())
                        val_loss_mag = lossfn(pre_m_mag, tru_m_mag.cuda())

                        pre_grav_mask = (torch.sigmoid(pre_m_grav) > 0.5).float()
                        pre_mag_mask = (torch.sigmoid(pre_m_mag) > 0.5).float()

                        pre_m_homo = pre_grav_mask * pre_mag_mask
                        tru_m_homo = tru_m_grav.cuda() * tru_m_mag.cuda()

                        smooth = 1e-6
                        homo_inter = (pre_m_homo * tru_m_homo).sum(dim=[2, 3, 4])
                        homo_union = pre_m_homo.sum(dim=[2, 3, 4]) + tru_m_homo.sum(dim=[2, 3, 4])
                        val_loss_joint = (2 * homo_inter + smooth) / (homo_union + smooth).clamp_min(smooth)
                        val_loss_joint = val_loss_joint.mean()

                        batch_val_loss_grav.append(val_loss_grav.data)
                        batch_val_loss_mag.append(val_loss_mag.data)
                        batch_val_loss_joint.append(val_loss_joint.data)

                val_losses_joint = torch.mean(torch.stack(batch_val_loss_joint))
                val_losses_grav = torch.mean(torch.stack(batch_val_loss_grav))
                val_losses_mag = torch.mean(torch.stack(batch_val_loss_mag))

                end_time = time.time()
                time_cost = end_time - start_time
                print(
                    'Noise: {0}%, Seed: {1}, Train: {2}, Time(s): {3}, HOMO DICE: {4}, GRAV DICE: {5}, MAG DICE: {6}'.format(
                        level * 100, seed, train_tag, time_cost, val_losses_joint, val_losses_grav, val_losses_mag))

                datalist = [round(level * 100, 2), seed, train_tag, val_losses_joint.item(),
                            val_losses_grav.item(), val_losses_mag.item()]
                data = pd.DataFrame([datalist])
                data.to_csv(filepath_loss, mode='a', header=False, index=False)

    print('__Plotting Noise Robustness Curve__')
    df = pd.read_csv(filepath_loss)

    df.groupby(['TRAIN', 'noise(%)'])[['HOMO DICE', 'GRAV DICE', 'MAG DICE']].agg(['mean', 'std']).round(4).to_csv(filepath_table)

    plt.rcParams.update({'font.size': 20, 'axes.titlesize': 20, 'axes.labelsize': 20,
                         'xtick.labelsize': 20, 'ytick.labelsize': 20, 'legend.fontsize': 20})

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
                    color=colors[idx], marker=markers[idx], markersize=6, linewidth=1.8,
                    label=train_tag, alpha=0.9)
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_xlabel('Noise level (%)', fontsize=20, fontweight='bold')
        ax.set_ylabel('Dice coefficient', fontsize=20, fontweight='bold')
        ax.set_xticks([0, 1, 3, 5, 10, 15])
        ax.set_xlim(-0.4, 15.6)
        ax.set_ylim(0, 0.85)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=1)
        ax.legend(loc='upper right', fontsize=20, framealpha=0.9)
        plt.tight_layout()
        try:
            plt.savefig(filepath_fig, dpi=600, bbox_inches='tight')
        except OSError:

            filepath_fig = filepath_fig.replace('noise_ladder', 'NoiseLadder')
            plt.savefig(filepath_fig, dpi=600, bbox_inches='tight')
        print('Figure saved to: {}'.format(filepath_fig))
        plt.close(fig)

    release_gpu_memory()
