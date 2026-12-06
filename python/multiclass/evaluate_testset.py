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
    # 多分类
    NUM_CLASSES_GRAV = len(density_list)
    NUM_CLASSES_MAG = len(magnetization_list) # 多分类类别数

    enabled = True

    # # 文件路径（保持原有）
    filepath_test_grav = _DATA_ROOT + r'/Generate_data/data56x64_Jining_multibodyCB/test_part_grav/data{}.mat'
    filepath_test_mag = _DATA_ROOT + r'/Generate_data/data56x64_Jining_multibodyCB/test_part_mag/data{}.mat'

    # filepath_nn_params = r'Param_MBIOVnet_变物性数据集_注意力'
    filepath_nn_params = r'Param_MIMOVnet_变物性数据集_注意力'

    # filepath_loss = './GMJINet_Dice曲线_测试集.csv'
    filepath_loss = './VNet_Dice曲线_测试集.csv'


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
    test_d_grav = np.array(test_d_grav).astype(float)
    test_d_grav = torch.tensor(test_d_grav, dtype=torch.float16)
    test_m_grav = np.array(test_m_grav).astype(float)
    test_m_grav = torch.tensor(test_m_grav, dtype=torch.float32)
    test_d_mag = np.array(test_d_mag).astype(float)
    test_d_mag = torch.tensor(test_d_mag, dtype=torch.float16)
    test_m_mag = np.array(test_m_mag).astype(float)
    test_m_mag = torch.tensor(test_m_mag, dtype=torch.float32)
    edt = time.time()
    print('__Done__{}s'.format(edt - stt))

    # # 标准化！！！！（做了实验，放在shuffle前会导致乱序）
    print('__Proceeding Data Normalization__')
    stt = time.time()
    # 训练集全局标准化，全局标准化参数mean, std
    tra_d_grav_mean = 2.947265625
    tra_d_grav_std = 3.919921875
    tra_d_mag_mean = 307.0
    tra_d_mag_std = 1201.0
    # 验证集标准化，采用全局标准化参数mean, std
    test_d_grav = Zscore_Normalization_Val_t(test_d_grav, tra_d_grav_mean, tra_d_grav_std)
    test_d_mag = Zscore_Normalization_Val_t(test_d_mag, tra_d_mag_mean, tra_d_mag_std)

    edt = time.time()
    print('__Done__{}s'.format(edt - stt))

    # 构造数据集
    # CPU: i7-12700H，14核（6大核+8小核），20线程
    print('____Making Dataset____')
    stt = time.time()

    val1 = MakeDataset(test_d_grav, test_m_grav)
    val_loader_grav = torch.utils.data.DataLoader(dataset=val1,
                                                  batch_size=batch_size_val, shuffle=False, num_workers=8, pin_memory=False)

    val2 = MakeDataset(test_d_mag, test_m_mag)
    val_loader_mag = torch.utils.data.DataLoader(dataset=val2,
                                                 batch_size=batch_size_val, shuffle=False, num_workers=8, pin_memory=False)

    edt = time.time()
    print('__Done__{}s'.format(edt - stt))

    # ——————————————网络初始化———————————————
    # model = MBIOVnet(nla="none", num_classes_grav=NUM_CLASSES_GRAV, num_classes_mag=NUM_CLASSES_MAG)
    model = MIMO_VNet(nla="none", num_classes_grav=NUM_CLASSES_GRAV, num_classes_mag=NUM_CLASSES_MAG)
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

    # # 训练神经网络
    # 对全部batch的loss求mean作为每个epoch的loss
    val_losses_joint = []  # val数据集每一个epoch有77个batch，对313个batch的loss求平均，作为本次epoch的loss值
    val_losses_grav = []
    val_losses_mag = []

    loss_file = pd.DataFrame(
        columns=['epoch', 'time(s)', 'HOMO DICE',  'GRAV DICE', 'MAG DICE'])
    loss_file.to_csv(filepath_loss, index=False)

    # 训练循环
    start_time = time.time()
    epoch = 0

    for epoch in range(epochs):
        model.load_state_dict(torch.load(filepath_nn_params+'{}.pth'.format(epoch+1)))
        val_loader_joint = zip(val_loader_grav, val_loader_mag)
        iters = 0
        # 每个batch的loss，必须定义在此！每个epoch训练前要清空列表，用于接收本个epoch的batch_loss
        batch_val_loss_grav = []
        batch_val_loss_mag = []
        batch_val_loss_joint = []

        # # 测试部分
        # 使用模型预测时必须要使用model.eval()关闭BN和丢弃层！！
        model.eval()

        for (tru_d_grav, tru_m_grav), (tru_d_mag, tru_m_mag) in tqdm(val_loader_joint, desc=f"Val Epoch {epoch}/{epochs}", total=len(val_loader_grav)):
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

        val_losses_joint.append(torch.mean(torch.stack(batch_val_loss_joint)))
        val_losses_grav.append(torch.mean(torch.stack(batch_val_loss_grav)))
        val_losses_mag.append(torch.mean(torch.stack(batch_val_loss_mag)))

        end_time = time.time()
        time_cost = end_time - start_time
        print(
            'Epoch: {0}, Time(s): {1}, HOMO DICE: {2}, GRAV DICE: {3}, MAG DICE: {4}'.format(
                epoch + 1, time_cost, val_losses_joint[epoch], val_losses_grav[epoch], val_losses_mag[epoch]))

        datalist = [epoch, time_cost, val_losses_joint[epoch], val_losses_grav[epoch], val_losses_mag[epoch]]
        data = pd.DataFrame([datalist])
        data.to_csv(filepath_loss, mode='a', header=False, index=False)

release_gpu_memory()
