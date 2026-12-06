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

from MBIOVnet import *

from MakeDataset import MakeDataset
from Methods import *

import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import Locator, MaxNLocator

if __name__ == '__main__':
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

    plt.rc('font', family='Times New Roman', size=16)
    cuda = True if torch.cuda.is_available() else False
    print(torch.cuda.is_available())


    # ========== 核心工具函数 ==========
    def get_optimal_ylim(data_list, margin_ratio=0.05):
        """计算最佳y轴范围（不从0开始，预留边距）"""
        valid_data = [x for x in data_list if not (np.isnan(x) or np.isinf(x))]
        if len(valid_data) == 0:
            return (0, 1)
        if len(valid_data) == 1:
            return (valid_data[0] - 0.1, valid_data[0] + 0.1)

        data_min = min(valid_data)
        data_max = max(valid_data)
        data_range = data_max - data_min
        margin = max(data_range * margin_ratio, 0.01)

        y_min = data_min - margin
        y_max = data_max + margin
        return (y_min, y_max)


    def get_equal_spaced_ticks(ylim, num_ticks):
        """
        生成指定数量、等间距的刻度（移除倍数限制，仅保证数量和范围）
        :param ylim: 轴范围 (y_min, y_max)
        :param num_ticks: 刻度数量（和DICE轴一致）
        :return: 等间距、指定数量的刻度列表
        """
        y_min, y_max = ylim

        # 防错：范围为0时扩展微小范围，避免生成重复刻度
        if np.isclose(y_min, y_max):
            y_min -= 0.1
            y_max += 0.1

        # 生成核心等间距刻度（严格保证数量=num_ticks）
        ticks = np.linspace(y_min, y_max, num_ticks)

        # 去重（避免浮点精度导致的重复值）
        ticks = np.unique(ticks)

        # 兜底：若去重后数量不足，重新生成（极端情况防护）
        if len(ticks) < num_ticks:
            ticks = np.linspace(y_min, y_max, num_ticks)

        return ticks

    # ========== 初始化绘图环境 ==========
    plt.ion()
    fig, ax = plt.subplots(figsize=(12, 7))
    # 左主轴：DICE Loss（无单位）
    ax.set_xlabel('Epoch', fontsize=15)
    ax.set_ylabel('DiceLoss', fontsize=15)
    ax.tick_params(axis='both', labelsize=15)
    ax.grid(True, alpha=0.2)
    ax.set_zorder(1)  # 轴在底层

    # 右轴1：重力RMSE（mGal）
    ax2 = ax.twinx()
    ax2.spines['right'].set_position(('outward', 65))  # 偏移避免重叠
    ax2.set_ylabel('Gravity Data RMSE (mGal)', fontsize=15)
    ax2.tick_params(axis='y', labelsize=15)
    ax2.set_zorder(1)  # 轴在底层

    # 右轴2：磁力RMSE（nT）
    ax3 = ax.twinx()
    ax3.set_ylabel('Magnetic Data RMSE (nT)', fontsize=15)
    ax3.tick_params(axis='y', labelsize=15)
    ax3.set_zorder(1)  # 轴在底层

    # 曲线初始化（颜色规范）
    # Joint Loss：黑色
    line_train_joint, = ax.plot([], [], '#000000', linestyle='-',
                                label='Joint Training Loss (DICE)', linewidth=1.5, zorder=0)
    line_val_joint, = ax.plot([], [], '#000000', linestyle='--',
                              label='Joint Validation Loss (DICE)', linewidth=1.5, zorder=0)

    # 重力RMSE：红色
    line_rmse_grav, = ax2.plot([], [], '#d62728', marker='o',
                               label='Gravity Data RMSE (mGal)', markersize=4, linewidth=1.2, zorder=0)

    # 磁力RMSE：蓝色
    line_rmse_mag, = ax3.plot([], [], '#1f77b4', marker='s',
                              label='Magnetic Data RMSE (nT)', markersize=4, linewidth=1.2, zorder=0)

    # 图例（右上方、15号字）
    lines = [line_train_joint, line_val_joint, line_rmse_grav, line_rmse_mag]
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc='upper right', fontsize=15, framealpha=0.9)

    # 初始化数据列表
    epoch_list = []
    tra_joint_list, val_joint_list = [], []
    tra_grav_list, val_grav_list = [], []
    tra_mag_list, val_mag_list = [], []
    rmse_grav_list, rmse_mag_list = [], []


    # -------------------------- 1. 提前定义全局参数 + 数值转索引/one-hot函数 --------------------------
    # # # # # 测区/训练参数（保持你的原有值）
    # tra_num_cuboid = 32
    # val_num_cuboid = 32
    # tra_num_random = 0
    # val_num_random = 0

    tra_num_cuboid = 40 * 16 * 7
    val_num_cuboid = 40 * 16 * 3
    tra_num_random = 160 * 16 * 7
    val_num_random = 160 * 16 * 3

    batch_size_tra = 16
    batch_size_val = 16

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
    patience = 10
    epochs = 80
    learning_rate = 1e-3
    lr_weight_decay_step = epochs // 4
    lr_weight_decay = 0.5
    lr_weight_eps = 5e-4
    accum_iters = 4
    earlystop_threshold = 1e-4
    num_tasks = 2
    weight_decay = 3e-4
    # 多分类
    NUM_CLASSES_GRAV = len(density_list)
    NUM_CLASSES_MAG = len(magnetization_list) # 多分类类别数

    enabled = True

    # # 文件路径（保持原有）
    # multibody cuboid models
    filepath_tra_grav_cuboid = _DATA_ROOT + r'/Generate_data/data56x64_Jining_multibodyCB/tra_part_grav/data{}.mat'
    filepath_tra_mag_cuboid = _DATA_ROOT + r'/Generate_data/data56x64_Jining_multibodyCB/tra_part_mag/data{}.mat'
    filepath_val_grav_cuboid = _DATA_ROOT + r'/Generate_data/data56x64_Jining_multibodyCB/val_part_grav/data{}.mat'
    filepath_val_mag_cuboid = _DATA_ROOT + r'/Generate_data/data56x64_Jining_multibodyCB/val_part_mag/data{}.mat'
    # singlebody RW models
    filepath_tra_grav_RW = _DATA_ROOT + r'/Generate_data/data56x64_Jining_singlebodyRW160/tra_part_grav/data{}.mat'
    filepath_tra_mag_RW = _DATA_ROOT + r'/Generate_data/data56x64_Jining_singlebodyRW160/tra_part_mag/data{}.mat'
    filepath_val_grav_RW = _DATA_ROOT + r'/Generate_data/data56x64_Jining_singlebodyRW160/val_part_grav/data{}.mat'
    filepath_val_mag_RW = _DATA_ROOT + r'/Generate_data/data56x64_Jining_singlebodyRW160/val_part_mag/data{}.mat'

    filepath_field_grav = _FIELD_ROOT + r'/data_processed/grav/Jining_Fielddata_grav.mat'
    filepath_field_mag = _FIELD_ROOT + r'/data_processed/mag/Jining_Fielddata_RTPmag.mat'
    filepath_kernel_grav = _DATA_ROOT + r'/Generate_kernelmatrix/G56x64x24_grav_Jining.mat'
    filepath_kernel_mag = _DATA_ROOT + r'/Generate_kernelmatrix/G56x64x24_deltaT_I90_D0_Jining.mat'

    # 3/4含噪
    # filepath_nn_params = r'Param_MBIOVnet_变物性数据集_注意力'
    # filepath_nn_model = r'Model_Jining_MBIOVnet_Soft变物性数据集.pth'
    # filepath_loss = './MBIOVnet_变物性数据集_注意力.csv'

    # 不含噪声重训练
    filepath_nn_params = r'Param_MBIOVnet_变物性数据集_注意力_无噪'
    filepath_nn_model = r'Model_Jining_MBIOVnet_Soft变物性数据集_无噪.pth'
    filepath_loss = './MBIOVnet_变物性数据集_注意力_无噪.csv'

    # 读取野外数据（仅用于训练过程中的监控；本地没有该数据时自动跳过）
    if _os.path.exists(filepath_field_grav) and _os.path.exists(filepath_field_mag):
        tru_grav = scio.loadmat(filepath_field_grav)
        field_d_grav = np.nan_to_num(tru_grav['A'])
        field_d_grav = field_d_grav.reshape((1, 1, yobs, xobs), order='F')
        field_d_grav = torch.tensor(field_d_grav, dtype=torch.float32)

        tru_mag = scio.loadmat(filepath_field_mag)
        field_d_mag = np.nan_to_num(tru_mag['Tp'])
        field_d_mag = field_d_mag.reshape((1, 1, yobs, xobs), order='F')
        field_d_mag = torch.tensor(field_d_mag, dtype=torch.float32)
    else:
        field_d_grav = field_d_mag = None

    kernel_grav = h5py.File(filepath_kernel_grav)
    kernel_mag = h5py.File(filepath_kernel_mag)
    G_grav = kernel_grav['G']
    G_mag = kernel_mag['G']
    G_grav = np.mat(G_grav).transpose(1, 0)
    G_mag = np.mat(G_mag).transpose(1, 0)
    G_grav_tensor = torch.tensor(G_grav, dtype=torch.float64, device='cuda')
    G_mag_tensor = torch.tensor(G_mag, dtype=torch.float64, device='cuda')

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


    # -------------------------- 读取训练数据 + one-hot编码 --------------------------
    print('__Loading Training Data__')
    stt = time.time()
    tra_d_grav = []
    tra_m_grav = []  # 原始密度数值标签（保留，可选）
    tra_d_mag = []
    tra_m_mag = []  # 原始磁化强度数值标签（保留，可选）

    # 重力训练数据（密度）
    for i in range(tra_num_cuboid):
        data = scio.loadmat(filepath_tra_grav_cuboid.format(i))
        m = data['m']
        d = data['d']
        d = np.nan_to_num(d)
        d = np.reshape(d, (1, xobs, yobs), order='F')
        d = d.T.transpose(2, 0, 1)
        m = np.reshape(m, (nx, ny, nz), order='F')

        # -------------------------- 关键：密度数值→one-hot（提前预处理） --------------------------
        # m_multiprop_masks 维度：（C物性类别, nx, ny, nz）
        m_multiprop_masks = density_value_to_binary_masks(m, NUM_CLASSES_GRAV, density_list)
        # print(m_multiprop_masks.shape)
        # 保存数据
        tra_d_grav.append(d)
        # tra_m_grav.append(m)  # 保留原始数值（可选）
        tra_m_grav.append(m_multiprop_masks)  # 保存one-hot标签

    for i in range(tra_num_random):
        data = scio.loadmat(filepath_tra_grav_RW.format(i))
        m = data['m']
        d = data['d']
        d = np.nan_to_num(d)
        d = np.reshape(d, (1, xobs, yobs), order='F')
        d = d.T.transpose(2, 0, 1)
        m = np.reshape(m, (nx, ny, nz), order='F')

        # -------------------------- 关键：密度数值→one-hot（提前预处理） --------------------------
        m_multiprop_masks = density_value_to_binary_masks(m, NUM_CLASSES_GRAV, density_list)

        # 保存数据
        tra_d_grav.append(d)
        # tra_m_grav.append(m)  # 保留原始数值（可选）
        tra_m_grav.append(m_multiprop_masks)  # 保存one-hot标签

    # 磁力训练数据（磁化强度）
    for i in range(tra_num_cuboid):
        data = scio.loadmat(filepath_tra_mag_cuboid.format(i))
        m = data['m']
        d = data['d']
        d = np.nan_to_num(d)
        d = np.reshape(d, (1, xobs, yobs), order='F')
        d = d.T.transpose(2, 0, 1)
        m = np.reshape(m, (nx, ny, nz), order='F')

        # -------------------------- 关键：磁化强度数值→one-hot（提前预处理） --------------------------
        m_multiprop_masks = mag_value_to_binary_masks(m, NUM_CLASSES_MAG, magnetization_list)

        # 保存数据
        tra_d_mag.append(d)
        # tra_m_mag.append(m)  # 保留原始数值（可选）
        tra_m_mag.append(m_multiprop_masks)  # 保存one-hot标签

    for i in range(tra_num_random):
        data = scio.loadmat(filepath_tra_mag_RW.format(i))
        m = data['m']
        d = data['d']
        d = np.nan_to_num(d)
        d = np.reshape(d, (1, xobs, yobs), order='F')
        d = d.T.transpose(2, 0, 1)
        m = np.reshape(m, (nx, ny, nz), order='F')

        # -------------------------- 关键：磁化强度数值→one-hot（提前预处理） --------------------------
        m_onehot = mag_value_to_binary_masks(m, NUM_CLASSES_MAG, magnetization_list)

        # 保存数据
        tra_d_mag.append(d)
        # tra_m_mag.append(m)  # 保留原始数值（可选）
        tra_m_mag.append(m_onehot)  # 保存one-hot标签

    edt = time.time()
    print('__Done__{}s'.format(edt - stt))
    # -------------------------- 读取验证数据 + one-hot编码 --------------------------
    print('__Loading Validating Data__')
    stt = time.time()
    val_d_grav = []
    val_m_grav = []  # 原始密度数值标签（保留，可选）
    val_d_mag = []
    val_m_mag = []  # 原始磁化强度数值标签（保留，可选）

    # 重力验证数据（密度）
    for i in range(val_num_cuboid):
        data = scio.loadmat(filepath_val_grav_cuboid.format(i))
        m = data['m']
        d = data['d']
        d = np.nan_to_num(d)
        d = np.reshape(d, (1, xobs, yobs), order='F')
        d = d.T.transpose(2, 0, 1)
        m = np.reshape(m, (nx, ny, nz), order='F')

        # -------------------------- 关键：密度数值→one-hot --------------------------
        m_multiprop_masks = density_value_to_binary_masks(m, NUM_CLASSES_GRAV, density_list)

        val_d_grav.append(d)
        # val_m_grav.append(m)
        val_m_grav.append(m_multiprop_masks)

    for i in range(val_num_random):
        data = scio.loadmat(filepath_val_grav_RW.format(i))
        m = data['m']
        d = data['d']
        d = np.nan_to_num(d)
        d = np.reshape(d, (1, xobs, yobs), order='F')
        d = d.T.transpose(2, 0, 1)
        m = np.reshape(m, (nx, ny, nz), order='F')

        # -------------------------- 关键：密度数值→one-hot --------------------------
        m_multiprop_masks = density_value_to_binary_masks(m, NUM_CLASSES_GRAV, density_list)

        val_d_grav.append(d)
        # val_m_grav.append(m)
        val_m_grav.append(m_multiprop_masks)

    # 磁力验证数据（磁化强度）
    for i in range(val_num_cuboid):
        data = scio.loadmat(filepath_val_mag_cuboid.format(i))
        m = data['m']
        d = data['d']
        d = np.nan_to_num(d)
        d = np.reshape(d, (1, xobs, yobs), order='F')
        d = d.T.transpose(2, 0, 1)
        m = np.reshape(m, (nx, ny, nz), order='F')

        # -------------------------- 关键：磁化强度数值→one-hot --------------------------
        m_multiprop_masks = mag_value_to_binary_masks(m, NUM_CLASSES_MAG, magnetization_list)

        val_d_mag.append(d)
        # val_m_mag.append(m)
        val_m_mag.append(m_multiprop_masks)

    for i in range(val_num_random):
        data = scio.loadmat(filepath_val_mag_RW.format(i))
        m = data['m']
        d = data['d']
        d = np.nan_to_num(d)
        d = np.reshape(d, (1, xobs, yobs), order='F')
        d = d.T.transpose(2, 0, 1)
        m = np.reshape(m, (nx, ny, nz), order='F')

        # -------------------------- 关键：磁化强度数值→one-hot --------------------------
        m_multiprop_masks = mag_value_to_binary_masks(m, NUM_CLASSES_MAG, magnetization_list)

        val_d_mag.append(d)
        # val_m_mag.append(m)
        val_m_mag.append(m_multiprop_masks)

    edt = time.time()
    print('__Done__{}s'.format(edt - stt))
    # -------------------------- 打乱排序！！！！（固定随机数种子确保乱序时重磁数据对应） --------------------------
    print('__Ruffling Data__')
    stt = time.time()
    random.seed(1e2)
    random.shuffle(tra_d_grav)
    random.seed(1e2)
    random.shuffle(tra_m_grav)
    random.seed(1e2)
    random.shuffle(tra_d_mag)
    random.seed(1e2)
    random.shuffle(tra_m_mag)
    random.seed(2e3)
    random.shuffle(val_d_grav)
    random.seed(2e3)
    random.shuffle(val_m_grav)
    random.seed(2e3)
    random.shuffle(val_d_mag)
    random.seed(2e3)
    random.shuffle(val_m_mag)
    edt = time.time()
    print('__Done__{}s'.format(edt - stt))
    # -------------------------- 加噪 --------------------------
    print('__Adding Noise__')
    # stt = time.time()
    # for i in range(3 * (tra_num_cuboid + tra_num_random) // 4):
    #     tra_d_grav[i] += np.random.normal(0, 0.01 * np.max(tra_d_grav[i]), (1, ny, nx))
    # for i in range(3 * (tra_num_cuboid + tra_num_random) // 4):
    #     tra_d_mag[i] += np.random.normal(0, 0.01 * np.max(tra_d_mag[i]), (1, ny, nx))
    # edt = time.time()
    print('__Done__{}s'.format(edt - stt))
    # -------------------------- 数据类型转换 --------------------------
    print('__Transforming Data Type__')
    stt = time.time()
    tra_d_grav = np.array(tra_d_grav).astype(float)
    tra_d_grav = torch.tensor(tra_d_grav, dtype=torch.float16)
    tra_m_grav = np.array(tra_m_grav).astype(float)
    tra_m_grav = torch.tensor(tra_m_grav, dtype=torch.float16)
    tra_d_mag = np.array(tra_d_mag).astype(float)
    tra_d_mag = torch.tensor(tra_d_mag, dtype=torch.float16)
    tra_m_mag = np.array(tra_m_mag).astype(float)
    tra_m_mag = torch.tensor(tra_m_mag, dtype=torch.float16)

    val_d_grav = np.array(val_d_grav).astype(float)
    val_d_grav = torch.tensor(val_d_grav, dtype=torch.float16)
    val_m_grav = np.array(val_m_grav).astype(float)
    val_m_grav = torch.tensor(val_m_grav, dtype=torch.float16)
    val_d_mag = np.array(val_d_mag).astype(float)
    val_d_mag = torch.tensor(val_d_mag, dtype=torch.float16)
    val_m_mag = np.array(val_m_mag).astype(float)
    val_m_mag = torch.tensor(val_m_mag, dtype=torch.float16)
    edt = time.time()
    print('__Done__{}s'.format(edt - stt))

    # # 标准化！！！！（做了实验，放在shuffle前会导致乱序）
    print('__Proceeding Data Normalization__')
    stt = time.time()
    # 训练集全局标准化，全局标准化参数mean, std
    tra_d_grav, tra_d_grav_mean, tra_d_grav_std = Zscore_Normalization_Tra_t(tra_d_grav)
    tra_d_mag, tra_d_mag_mean, tra_d_mag_std = Zscore_Normalization_Tra_t(tra_d_mag)
    # tra_m_grav, tra_m_grav_mean, tra_m_grav_std = Zscore_Normalization_label_Tra_t(tra_m_grav)
    # tra_m_mag, tra_m_mag_mean, tra_m_mag_std = Zscore_Normalization_label_Tra_t(tra_m_mag)
    # 验证集标准化，采用全局标准化参数mean, std
    val_d_grav = Zscore_Normalization_Val_t(val_d_grav, tra_d_grav_mean, tra_d_grav_std)
    val_d_mag = Zscore_Normalization_Val_t(val_d_mag, tra_d_mag_mean, tra_d_mag_std)
    if field_d_grav is not None:
        field_d_grav_n = Zscore_Normalization_Val_t(field_d_grav, tra_d_grav_mean, tra_d_grav_std)
        field_d_mag_n = Zscore_Normalization_Val_t(field_d_mag, tra_d_mag_mean, tra_d_mag_std)
    else:
        field_d_grav_n = field_d_mag_n = None
    # val_m_grav = Zscore_Normalization_label_Val_t(val_m_grav, tra_m_grav_mean, tra_m_grav_std)
    # val_m_mag = Zscore_Normalization_label_Val_t(val_m_mag, tra_m_mag_mean, tra_m_mag_std)
    print('tra_d_grav_mean={}, tra_d_grav_std={}'.format(tra_d_grav_mean, tra_d_grav_std))
    print('tra_d_mag_mean={}, tra_d_mag_std={}'.format(tra_d_mag_mean, tra_d_mag_std))
    # print('tra_m_grav_mean={}, tra_m_grav_std={}'.format(tra_m_grav_mean, tra_m_grav_std))
    # print('tra_m_mag_mean={}, tra_m_mag_std={}'.format(tra_m_mag_mean, tra_m_mag_std))
    edt = time.time()
    print('__Done__{}s'.format(edt - stt))

    # 构造数据集
    # CPU: i7-12700H，14核（6大核+8小核），20线程
    print('____Making Dataset____')
    stt = time.time()
    tra1 = MakeDataset(tra_d_grav, tra_m_grav)
    tra_loader_grav = torch.utils.data.DataLoader(dataset=tra1,
                                                  batch_size=batch_size_tra, shuffle=False, num_workers=8, pin_memory=False)

    tra2 = MakeDataset(tra_d_mag, tra_m_mag)
    tra_loader_mag = torch.utils.data.DataLoader(dataset=tra2,
                                                 batch_size=batch_size_tra, shuffle=False, num_workers=8, pin_memory=False)

    val1 = MakeDataset(val_d_grav, val_m_grav)
    val_loader_grav = torch.utils.data.DataLoader(dataset=val1,
                                                  batch_size=batch_size_val, shuffle=False, num_workers=8, pin_memory=False)

    val2 = MakeDataset(val_d_mag, val_m_mag)
    val_loader_mag = torch.utils.data.DataLoader(dataset=val2,
                                                 batch_size=batch_size_val, shuffle=False, num_workers=8, pin_memory=False)

    edt = time.time()
    print('__Done__{}s'.format(edt - stt))

    # ——————————————网络初始化———————————————
    model = MBIOVnet(nla="none", num_classes_grav=NUM_CLASSES_GRAV, num_classes_mag=NUM_CLASSES_MAG)
    model.cuda()
    # 在你的训练中使用
    # lossfn = StableDiceBCELoss_for_Probabilities(dice_weight=0.5)
    # lossfn = Multi_binary_dice_loss
    lossfn = stable_dice_bce_loss

    scaler = GradScaler(enabled=enabled)
    summary(model, input_size=[(1, ny, nx), (1, ny, nx)])
    optimizer_t1 = torch.optim.Adam([{'params': model.task1encoder.parameters(), 'lr': learning_rate, 'eps': lr_weight_eps, 'weight_decay':weight_decay},
                                     {'params': model.task1decoder.parameters(), 'lr': learning_rate, 'eps': lr_weight_eps, 'weight_decay':weight_decay}])
    optimizer_t2 = torch.optim.Adam([{'params': model.task2encoder.parameters(), 'lr': learning_rate, 'eps': lr_weight_eps, 'weight_decay':weight_decay},
                                     {'params': model.task2decoder.parameters(), 'lr': learning_rate, 'eps': lr_weight_eps, 'weight_decay':weight_decay}])
    optimizer_share = torch.optim.Adam([{'params': model.shared_encoder.parameters(), 'lr': learning_rate, 'eps': lr_weight_eps, 'weight_decay':weight_decay}])

    # optimizer = torch.optim.Adam([{'params': model.parameters(), 'lr': learning_rate, 'eps': lr_weight_eps, 'weight_decay':weight_decay}])


    scheduler_t1 = torch.optim.lr_scheduler.StepLR(optimizer_t1, step_size=lr_weight_decay_step, gamma=lr_weight_decay)
    scheduler_t2 = torch.optim.lr_scheduler.StepLR(optimizer_t2, step_size=lr_weight_decay_step, gamma=lr_weight_decay)
    scheduler_shared = torch.optim.lr_scheduler.StepLR(optimizer_share, step_size=lr_weight_decay_step, gamma=lr_weight_decay)

    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=lr_weight_decay_step, gamma=lr_weight_decay)


    # # 训练神经网络
    # 对全部batch的loss求mean作为每个epoch的loss
    tra_losses_joint = []  # tra数据集每一个epoch有313个batch，对313个batch的loss求平均，作为本次epoch的loss值
    val_losses_joint = []  # val数据集每一个epoch有77个batch，对313个batch的loss求平均，作为本次epoch的loss值
    tra_losses_grav = []
    tra_losses_mag = []
    val_losses_grav = []
    val_losses_mag = []

    # 定义梯度储存器
    # 任务1的梯度由任务1的loss产生
    grad_task1 = {}
    for param in model.parameters():
        grad_task1[param] = torch.zeros_like(param, device='cuda')
    # 任务2的梯度由任务2的loss产生
    grad_task2 = {}
    for param in model.parameters():
        grad_task2[param] = torch.zeros_like(param, device='cuda')
    # 共享的梯度由任务1和任务2的加权loss产生
    grad_share = {}
    for param in model.parameters():
        grad_share[param] = torch.zeros_like(param, device='cuda')

    early_stop = EarlyStop(patience=patience, threshold=earlystop_threshold)

    loss_file = pd.DataFrame(
        columns=['epoch', 'time(s)', 'tra_loss_joint', 'val_loss_joint', 'tra_loss_grav',
                 'tra_loss_mag', 'val_loss_grav', 'val_loss_mag', 'Ed_grav', 'Ed_mag'])
    loss_file.to_csv(filepath_loss, index=False)

    # 训练循环
    start_time = time.time()
    epoch = 0

    for epoch in range(epochs):
        tra_loader_joint = zip(tra_loader_grav, tra_loader_mag)
        val_loader_joint = zip(val_loader_grav, val_loader_mag)
        iters = 0
        # 每个batch的loss，必须定义在此！每个epoch训练前要清空列表，用于接收本个epoch的batch_loss
        batch_tra_loss_grav = []
        batch_tra_loss_mag = []
        batch_val_loss_grav = []
        batch_val_loss_mag = []
        batch_tra_loss_joint = []
        batch_val_loss_joint = []

        model.train()
        for (tru_d_grav, tru_m_grav), (tru_d_mag, tru_m_mag) in tqdm(tra_loader_joint, desc=f"Tra Epoch {epoch}/{epochs}", total=len(tra_loader_grav)):
            tru_m_grav = tru_m_grav.cuda()  # one-hot标签：(B, C ,56, 64, 24)
            tru_m_mag = tru_m_mag.cuda()
            tru_d_grav = tru_d_grav.cuda()
            tru_d_mag = tru_d_mag.cuda()
            # # 启用半精度训练
            with torch.amp.autocast(device_type='cuda', enabled=enabled):
                pre_m_grav, pre_m_mag = model(tru_d_grav, tru_d_mag)

                # tra_loss_grav = Multi_binary_dice_loss(pre_m_grav, tru_m_grav)
                # tra_loss_mag = Multi_binary_dice_loss(pre_m_mag, tru_m_mag)
                tra_loss_grav = lossfn(pre_m_grav, tru_m_grav)
                tra_loss_mag = lossfn(pre_m_mag, tru_m_mag)

                total_loss_grav = tra_loss_grav  # 模态1损失 = 自身损失
                total_loss_mag = tra_loss_mag  # 模态2损失 = 自身损失
                total_loss_joint = 0.5 * (total_loss_grav + total_loss_mag)

                batch_tra_loss_grav.append(total_loss_grav.data)
                batch_tra_loss_mag.append(total_loss_mag.data)
                batch_tra_loss_joint.append(total_loss_joint.data)

            # 任务1误差loss1反向传播并保存梯度
            scaler.scale(total_loss_grav).backward(retain_graph=True)
            for param in model.parameters():
                if param.grad is not None:
                    grad_task1[param] += param.grad.detach().clone()
            model.zero_grad()
            # 任务2误差loss2反向传播并保存梯度
            scaler.scale(total_loss_mag).backward(retain_graph=True)
            for param in model.parameters():
                if param.grad is not None:
                    grad_task2[param] += param.grad.detach().clone()
            model.zero_grad()
            # 共享编码器反向传播并保存梯度
            scaler.scale(total_loss_joint).backward(retain_graph=True)
            for param in model.parameters():
                if param.grad is not None:
                    grad_share[param] += param.grad.detach().clone()
            model.zero_grad()

            # scaler.scale(total_loss_joint).backward()

            # 梯度累计参数更新（每iter个batch更新一次）
            iters += 1
            if iters % accum_iters == 0:
                # 任务1模块
                # 将loss1梯度传给模型
                for param in model.parameters():
                    param.grad = grad_task1[param]
                scaler.step(optimizer_t1)
                scaler.update()
                model.zero_grad()
                # 任务2模块
                # 将loss2梯度传给模型
                for param in model.parameters():
                    param.grad = grad_task2[param]
                scaler.step(optimizer_t2)
                scaler.update()
                model.zero_grad()
                # 共享模块
                # 将多任务加权loss梯度传给模型
                for param in model.parameters():
                    param.grad = grad_share[param]
                scaler.step(optimizer_share)
                scaler.update()
                model.zero_grad()

                # 清空梯度储存器
                for param in model.parameters():
                    grad_task1[param].zero_()
                for param in model.parameters():
                    grad_task2[param].zero_()
                for param in model.parameters():
                    grad_share[param].zero_()

                # scaler.step(optimizer)
                # scaler.update()
                # model.zero_grad()

                iters = 0

        # # 测试部分
        # 使用模型预测时必须要使用model.eval()关闭BN和丢弃层！！
        model.eval()

        if field_d_grav is not None:
            # 野外数据预测
            with torch.no_grad() and torch.amp.autocast(device_type='cuda', enabled=enabled):
                pre_m_grav, pre_m_mag = model(field_d_grav_n.cuda(), field_d_mag_n.cuda())
                pre_m_grav, pre_m_mag = torch.sigmoid(pre_m_grav), torch.sigmoid(pre_m_mag)
            # 3. 预测结果转物性值（核心调用）
            # pre_m_grav = preds_to_property_tensor_normalizedsum(pre_m_grav, density_list, prob_threshold=0.1) * 1000  # 密度物性矩阵 (56,64,24)
            # pre_m_mag = preds_to_property_tensor_normalizedsum(pre_m_mag, magnetization_list, prob_threshold=0.1)  # 磁化强度物性矩阵 (56,64,24)
            pre_m_grav = preds_to_property_max_prob(pre_m_grav, density_list, prob_threshold=0.5) * 1000  # 密度物性矩阵 (56,64,24)
            pre_m_mag = preds_to_property_max_prob(pre_m_mag, magnetization_list, prob_threshold=0.5)  # 磁化强度物性矩阵 (56,64,24)
    
            # 正演计算新数据
            # 重塑pre_m_grav和pre_m_mag为列向量（Fortran风格）
            # 使用transpose和reshape组合模拟Fortran风格
            total_voxels = 56 * 64 * 24  # 总体素数
    
            # 模拟Fortran风格的重塑
            def fortran_reshape(x):
                # 重新排列维度以模拟Fortran风格的重塑
                x = x.permute(2, 1, 0)  # 调整为 (24,64,56)
                x = x.reshape(total_voxels, 1)  # 重塑为列向量
                return x
    
            pre_m_grav_flat = fortran_reshape(pre_m_grav)
            pre_m_mag_flat = fortran_reshape(pre_m_mag)
    
            # 执行矩阵乘法（使用batch矩阵乘法）
            pre_d_grav_flat = torch.matmul(G_grav_tensor, pre_m_grav_flat.double())
            pre_d_mag_flat = torch.matmul(G_mag_tensor, pre_m_mag_flat.double())
    
            # 重塑回原始形状
            pre_d_grav = pre_d_grav_flat.reshape(1, 1, yobs, xobs)
            pre_d_mag = pre_d_mag_flat.reshape(1, 1, yobs, xobs)
    
            # 数据拟合项损失
            RMSE_grav = RMSE(pre_d_grav, field_d_grav[0, 0].cuda())
            RMSE_mag = RMSE(pre_d_mag, field_d_mag[0, 0].cuda())
            # 计算残差
            print('重力数据RMSE Ed', RMSE_grav)
            print('磁力数据RMSE Ed',RMSE_mag)

        for (tru_d_grav, tru_m_grav), (tru_d_mag, tru_m_mag) in tqdm(val_loader_joint, desc=f"Val Epoch {epoch}/{epochs}", total=len(val_loader_grav)):
            with torch.no_grad() and torch.amp.autocast(device_type='cuda', enabled=enabled):
                pre_m_grav, pre_m_mag = model(tru_d_grav.cuda(), tru_d_mag.cuda())
                # val_loss_grav = Multi_binary_dice_loss(pre_m_grav, tru_m_grav.cuda())
                # val_loss_mag = Multi_binary_dice_loss(pre_m_mag, tru_m_mag.cuda())
                val_loss_grav = lossfn(pre_m_grav, tru_m_grav.cuda())
                val_loss_mag = lossfn(pre_m_mag, tru_m_mag.cuda())
                val_loss_joint = 0.5 * (val_loss_grav + val_loss_mag)

                batch_val_loss_grav.append(val_loss_grav.data)
                batch_val_loss_mag.append(val_loss_mag.data)
                batch_val_loss_joint.append(val_loss_joint.data)

        scheduler_t1.step()
        scheduler_t2.step()
        scheduler_shared.step()

        # scheduler.step()

        tra_losses_joint.append(torch.mean(torch.stack(batch_tra_loss_joint)))
        val_losses_joint.append(torch.mean(torch.stack(batch_val_loss_joint)))
        tra_losses_grav.append(torch.mean(torch.stack(batch_tra_loss_grav)))
        tra_losses_mag.append(torch.mean(torch.stack(batch_tra_loss_mag)))
        val_losses_grav.append(torch.mean(torch.stack(batch_val_loss_grav)))
        val_losses_mag.append(torch.mean(torch.stack(batch_val_loss_mag)))

        end_time = time.time()
        time_cost = end_time - start_time
        datalist = [epoch, time_cost, tra_losses_joint[epoch], val_losses_joint[epoch], tra_losses_grav[epoch],
                    tra_losses_mag[epoch], val_losses_grav[epoch], val_losses_mag[epoch], RMSE_grav, RMSE_mag]
        data = pd.DataFrame([datalist])
        data.to_csv(filepath_loss, mode='a', header=False, index=False)

        print('Epoch: {0}, Time(s): {1}, Tra Loss: {2}, Val Loss: {3}, Tra Grav: {4}, Tra Mag: {5}, Val Grav: {6}, Val Mag: {7}, Ed Grav: {8}, Ed Mag: {9}'.format(
            epoch + 1, time_cost, tra_losses_joint[epoch], val_losses_joint[epoch], tra_losses_grav[epoch], tra_losses_mag[epoch], val_losses_grav[epoch], val_losses_mag[epoch], RMSE_grav, RMSE_mag))

        # ========== 训练循环内的动态更新逻辑 ==========
        def to_scalar(x):
            """Tensor转标量"""
            if isinstance(x, torch.Tensor):
                return x.detach().cpu().item()
            return float(x)


        # （以下代码放入训练循环，每个epoch执行）
        epoch_num = epoch + 1
        epoch_list.append(epoch_num)

        # 1. 收集数据（转标量）
        tra_joint_list.append(to_scalar(tra_losses_joint[epoch]))
        val_joint_list.append(to_scalar(val_losses_joint[epoch]))
        rmse_grav_list.append(to_scalar(RMSE_grav))
        rmse_mag_list.append(to_scalar(RMSE_mag))

        # 2. 更新曲线数据
        line_train_joint.set_data(epoch_list, tra_joint_list)
        line_val_joint.set_data(epoch_list, val_joint_list)
        line_rmse_grav.set_data(epoch_list, rmse_grav_list)
        line_rmse_mag.set_data(epoch_list, rmse_mag_list)

        # 3. 动态计算轴范围 + 统一刻度数量
        # DICE Loss轴范围
        all_dice_data = tra_joint_list + val_joint_list
        dice_ylim = get_optimal_ylim(all_dice_data, margin_ratio=0.05)
        ax.set_ylim(dice_ylim)
        ax.set_xlim(left=1, right=epoch_num + 1)

        # 获取DICE轴的刻度数量
        dice_ticks = ax.get_yticks()
        num_ticks = len(dice_ticks)  # 刻度数量基准

        # 重力RMSE轴（500倍数，刻度数量=num_ticks）
        grav_ylim = get_optimal_ylim(rmse_grav_list, margin_ratio=0.1)
        ax2.set_ylim(grav_ylim)
        grav_ticks = get_equal_spaced_ticks(grav_ylim, num_ticks=num_ticks)
        ax2.set_yticks(grav_ticks)

        # 磁力RMSE轴（50倍数，刻度数量=num_ticks）
        mag_ylim = get_optimal_ylim(rmse_mag_list, margin_ratio=0.1)
        ax3.set_ylim(mag_ylim)
        mag_ticks = get_equal_spaced_ticks(mag_ylim, num_ticks=num_ticks)
        ax3.set_yticks(mag_ticks)

        # 4. 刷新图像
        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(0.01)

        if (epoch + 1) % 1 == 0:
            torch.save(model.state_dict(), filepath_nn_params + '{}.pth'.format(epoch + 1))
            plt.savefig('training_metrics_dynamic_range.png', dpi=600, bbox_inches='tight')
        else:
            torch.save(model.state_dict(), filepath_nn_params)
            plt.savefig('training_metrics_dynamic_range.png', dpi=600, bbox_inches='tight')
    # 训练结束后保留图像
    plt.ioff()
    plt.savefig('X损失下降-注意力_无噪{}.png'.format(epochs), dpi=600, bbox_inches='tight')
    plt.show()

release_gpu_memory()
