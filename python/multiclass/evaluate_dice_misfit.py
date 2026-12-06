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


    # -------------------------- 数值转索引 + one-hot编码函数（优化版） --------------------------
    def value_to_index(m_prop, prop_list, tol=1e-6):
        """
        极简版：数值转索引（仅用于标记每个物性的位置，无冗余逻辑）
        :param m_prop: 三维numpy数组 (nx, ny, nz)，0为背景
        :param prop_list: 物性列表（如[0.4,0.5,0.6,0.7,0.8]）
        :param tol: 浮点精度容差
        :return: 三维索引数组 (nx, ny, nz)，背景= -1，有效物性=对应索引
        """
        index = np.full_like(m_prop, fill_value=-1, dtype=np.int64)
        # 向量化匹配（核心逻辑保留，极简）
        for idx, target_val in enumerate(prop_list):
            index[np.isclose(m_prop, target_val, atol=tol)] = idx
        return index


    def index_to_binary_masks(index, num_classes):
        """
        多二分类掩码（适配sigmoid）
        :param index: 三维索引数组 (nx, ny, nz)，背景=-1
        :param num_classes: 类别数（如5）
        :return: 二分类掩码数组 (num_classes, nx, ny, nz)，每个通道=该类的二分类掩码（1=是该类，0=否）
        """
        nx, ny, nz = index.shape
        # 初始化：num_classes个通道，全0
        binary_masks = np.zeros((num_classes, nx, ny, nz), dtype=np.float32)
        # 对每个类别，直接标记“等于该索引的位置=1”（极简核心）
        for c in range(num_classes):
            binary_masks[c] = (index == c)
        return binary_masks


    # 密度：数值 → 二分类掩码（极简封装）
    def density_value_to_binary_masks(m_grav, num_classes, prop_list):
        index = value_to_index(m_grav, prop_list)
        return index_to_binary_masks(index, num_classes)


    # 磁化强度：数值 → 二分类掩码（极简封装）
    def mag_value_to_binary_masks(m_mag, num_classes, prop_list):
        index = value_to_index(m_mag, prop_list)
        return index_to_binary_masks(index, num_classes)

    # -------------------------- 读取验证数据 + one-hot编码 --------------------------
    print('__Loading Testing Data__')
    stt = time.time()
    test_d_grav = []
    test_m_grav = []  # 原始密度数值标签（保留，可选）
    test_d_mag = []
    test_m_mag = []  # 原始磁化强度数值标签（保留，可选）

    # 重力验证数据（密度）
    for i in range(test_num):
        data = scio.loadmat(filepath_test_grav.format(i))
        m = data['m']
        d = data['d']
        d = np.nan_to_num(d)
        d = np.reshape(d, (1, xobs, yobs), order='F')
        d = d.T.transpose(2, 0, 1)
        m = np.reshape(m, (nx, ny, nz), order='F')

        # -------------------------- 关键：密度数值→one-hot --------------------------
        m_multiprop_masks = density_value_to_binary_masks(m, NUM_CLASSES_GRAV, density_list)

        test_d_grav.append(d)
        test_m_grav.append(m_multiprop_masks)

    # 磁力验证数据（磁化强度）
    for i in range(test_num):
        data = scio.loadmat(filepath_test_mag.format(i))
        m = data['m']
        d = data['d']
        d = np.nan_to_num(d)
        d = np.reshape(d, (1, xobs, yobs), order='F')
        d = d.T.transpose(2, 0, 1)
        m = np.reshape(m, (nx, ny, nz), order='F')

        # -------------------------- 关键：磁化强度数值→one-hot --------------------------
        m_multiprop_masks = mag_value_to_binary_masks(m, NUM_CLASSES_MAG, magnetization_list)

        test_d_mag.append(d)
        test_m_mag.append(m_multiprop_masks)

    edt = time.time()
    print('__Done__{}s'.format(edt - stt))
    # -------------------------- 打乱排序！！！！（固定随机数种子确保乱序时重磁数据对应） --------------------------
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
    # -------------------------- 数据类型转换 --------------------------
    print('__Transforming Data Type__')
    stt = time.time()
    # 保留原始（未加噪、未标准化）观测数据，测试阶段按不同噪声水平重新加噪
    test_d_grav_raw = np.array(test_d_grav).astype(float)
    test_d_mag_raw = np.array(test_d_mag).astype(float)
    test_m_grav = np.array(test_m_grav).astype(float)
    test_m_grav = torch.tensor(test_m_grav, dtype=torch.float32)
    test_m_mag = np.array(test_m_mag).astype(float)
    test_m_mag = torch.tensor(test_m_mag, dtype=torch.float32)
    edt = time.time()
    print('__Done__{}s'.format(edt - stt))

    # 训练集全局标准化参数（保持原有）
    tra_d_grav_mean = 2.947265625
    tra_d_grav_std = 3.919921875
    tra_d_mag_mean = 307.0
    tra_d_mag_std = 1201.0


    # -------------------------- 测试阶段加噪 + 构造测试集 --------------------------
    def add_noise_to_data(d_raw, level, seed):
        """
        按训练阶段的加噪方式给测试数据加高斯白噪声：σ = level × 单样本最大幅值
        :param d_raw: 原始观测数据 (N, 1, ny, nx)，未标准化
        :param level: 噪声比例（0 表示无噪）
        :param seed: 随机种子，保证同一噪声水平可复现
        :return: 加噪后的 float16 张量
        """
        if level <= 0:
            return torch.tensor(d_raw, dtype=torch.float16)
        rng = np.random.RandomState(seed)
        d_noisy = np.empty_like(d_raw)
        for i in range(len(d_raw)):
            sigma = level * np.max(d_raw[i])
            d_noisy[i] = d_raw[i] + rng.normal(0, sigma, d_raw[i].shape)
        return torch.tensor(d_noisy, dtype=torch.float16)


    def make_test_loader(d_raw, m_tensor, level, seed, mean, std):
        """
        加噪 → 用训练集全局参数标准化 → 构造 DataLoader
        """
        d_noisy = add_noise_to_data(d_raw, level, seed)
        d_normalized = Zscore_Normalization_Val_t(d_noisy, mean, std)
        dataset = MakeDataset(d_normalized, m_tensor)
        loader = torch.utils.data.DataLoader(dataset=dataset, batch_size=batch_size_val,
                                             shuffle=False, num_workers=num_workers_val, pin_memory=False)
        return loader


    # ——————————————网络初始化———————————————
    # model = MIMO_VNet(nla="none", num_classes_grav=NUM_CLASSES_GRAV, num_classes_mag=NUM_CLASSES_MAG)
    model = MBIOVnet(nla="none", num_classes_grav=NUM_CLASSES_GRAV, num_classes_mag=NUM_CLASSES_MAG)
    model.cuda()
    # 在你的训练中使用
    def dice(pre_logits, tru, smooth=1e-6, dice_weight=0.5):
        p = torch.sigmoid(pre_logits)
        # 先在空间维度(D, H, W)上求和，这是最稳定的计算方式
        intersection = (p * tru).sum(dim=[2, 3, 4])
        union = p.sum(dim=[2, 3, 4]) + tru.sum(dim=[2, 3, 4])
        # 计算每个样本、每个通道的Dice系数
        dice = (2. * intersection + smooth) / (union + smooth).clamp_min(smooth)
        return dice.mean()

    lossfn = dice
    summary(model, input_size=[(1, ny, nx), (1, ny, nx)])

    # 对全部batch的loss求mean作为每个epoch的loss，一个噪声水平/训练条件一行
    loss_file = pd.DataFrame(
        columns=['noise(%)', 'seed', 'TRAIN', 'HOMO DICE', 'GRAV DICE', 'MAG DICE'])
    loss_file.to_csv(filepath_loss, index=False)

    # 训练循环（改为：遍历噪声水平 × 噪声实现 × 训练条件）
    start_time = time.time()

    for level in noise_levels:
        for seed in noise_seeds:
            # 构造该噪声水平下的重磁测试数据
            val_loader_grav = make_test_loader(test_d_grav_raw, test_m_grav, level, seed,
                                               tra_d_grav_mean, tra_d_grav_std)
            val_loader_mag = make_test_loader(test_d_mag_raw, test_m_mag, level, seed,
                                              tra_d_mag_mean, tra_d_mag_std)

            for filepath_nn_params, train_tag in train_conditions:
                model.load_state_dict(torch.load(filepath_nn_params+'{}.pth'.format(eval_epoch)))
                # zip 只能用一次，每个训练条件都要重新构造
                val_loader_joint = zip(val_loader_grav, val_loader_mag)
                iters = 0
                # 每个batch的loss，必须定义在此！每个噪声水平/训练条件前要清空列表
                batch_val_loss_grav = []
                batch_val_loss_mag = []
                batch_val_loss_joint = []

                # # 测试部分
                # 使用模型预测时必须要使用model.eval()关闭BN和丢弃层！！
                model.eval()

                for (tru_d_grav, tru_m_grav), (tru_d_mag, tru_m_mag) in tqdm(val_loader_joint, desc=f"Noise {level*100:.0f}% | {train_tag} | Epoch {eval_epoch}", total=len(val_loader_grav)):
                    with torch.no_grad() and torch.amp.autocast(device_type='cuda', enabled=enabled):
                        pre_m_grav, pre_m_mag = model(tru_d_grav.cuda(), tru_d_mag.cuda())

                        # ===================== 【完全保留你原始的、正确的重磁代码，一行不改！】 =====================
                        pre_m_grav = pre_m_grav.max(dim=1, keepdim=True)[0]
                        pre_m_mag = pre_m_mag.max(dim=1, keepdim=True)[0]
                        tru_m_grav = tru_m_grav.max(dim=1, keepdim=True)[0]
                        tru_m_mag = tru_m_mag.max(dim=1, keepdim=True)[0]

                        # 重磁Dice计算：完全用你原来的代码，数值和你之前一模一样（0.7~0.8）
                        val_loss_grav = lossfn(pre_m_grav, tru_m_grav.cuda())
                        val_loss_mag = lossfn(pre_m_mag, tru_m_mag.cuda())

                        # ===================== 【仅修复同源：单独计算，不碰重磁，不共用dice函数】 =====================
                        # 步骤1：把max后的logits → 转成0/1前景掩码（和dice函数内的sigmoid逻辑完全一致）
                        pre_grav_mask = (torch.sigmoid(pre_m_grav) > 0.5).float()  # 密度前景掩码（0/1）
                        pre_mag_mask = (torch.sigmoid(pre_m_mag) > 0.5).float()  # 磁化前景掩码（0/1）
                        # 步骤2：同源掩码 = 两个前景掩码相乘（正确的空间交集，不是logits相乘！）
                        pre_m_homo = pre_grav_mask * pre_mag_mask
                        tru_m_homo = tru_m_grav.cuda() * tru_m_mag.cuda()  # 真实同源掩码（0/1）

                        # 步骤3：同源Dice单独计算（掩码vs掩码，不再做sigmoid，避免二次压缩）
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

    # -------------------------- 5. 噪声阶梯曲线（含均值±标准差） --------------------------
    print('__Plotting Noise Robustness Curve__')
    df = pd.read_csv(filepath_loss)
    # 汇总均值/标准差，便于直接写入回复信与表格
    df.groupby(['TRAIN', 'noise(%)'])[['HOMO DICE', 'GRAV DICE', 'MAG DICE']].agg(['mean', 'std']).round(4).to_csv(filepath_table)

    # 每张子图单独成图（单种子、无误差棒），按 GJI 版心设计画幅
    plt.rcParams.update({'font.size': 20, 'axes.titlesize': 20, 'axes.labelsize': 20,
                         'xtick.labelsize': 20, 'ytick.labelsize': 20, 'legend.fontsize': 20})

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
            # 极少数情况下中文文件名会被占用/拒绝写入，退回 ASCII 文件名
            filepath_fig = filepath_fig.replace('噪声阶梯', 'NoiseLadder')
            plt.savefig(filepath_fig, dpi=600, bbox_inches='tight')
        print('图片已保存至：{}'.format(filepath_fig))
        plt.close(fig)

    release_gpu_memory()
