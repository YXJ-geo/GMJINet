# ---------------------------------------------------------------------------
# Data locations. Override with environment variables instead of editing code:
#   DL_DATA_ROOT   synthetic datasets / kernel matrices  (default ../Forward_modeling)
#   DL_FIELD_ROOT  field data (Jining survey)            (default ../Fielddata)
# ---------------------------------------------------------------------------
import os as _os

_DATA_ROOT = _os.environ.get('DL_DATA_ROOT', '../Forward_modeling')
_FIELD_ROOT = _os.environ.get('DL_FIELD_ROOT', '../Fielddata')
import torch
import h5py
import random

import torch.backends.cudnn as cudnn
from MIMO_VNet import *
from MBIOVnet import *
import matplotlib as mpl
from  torch.cuda.amp import autocast
from Methods import *
import scipy.io as scio
import numpy as np
import os

nx = 56
ny = 64
nz = 24
xobs = 56
yobs = 64
line_pad0 = 9
line_pad56 = 11
density = 0.8 * 1000
magnetization = -39
density_real = 0.8 * 1000
magnetization_real = -39
ratio_den = density_real / density
ratio_mag = magnetization_real / magnetization
w_grav = 0.3e3
w_mag = 14
print_true_profile = True

density_list = [0.4, 0.5, 0.8, 0.7, 0.6]
magnetization_list = [27, 21, 16, 33, 39]
# ----------------生成RandomWalk模型和数据--------------------
# m_grav, m_mag = synthesize_gm_model_RW(
#     density_list=density_list,
#     magnetization_list=magnetization_list,
#     block_size=(4, 4, 3),
#     random_seed=500,
#     Xbound=[8,nx-8],  # [x_start, x_end]：X方向起始角点和内部边界（块体从x_start向内部生成）
#     Ybound=[8,ny-8],  # [y_start, y_end]：Y方向起始角点和内部边界（块体从y_start向内部生成）
#     Zbound=[3,nz-3],  # [z_start, z_end]：Z方向起始角点和内部边界（块体从z_start向内部生成）
#     walk_step_length=1,  # 每步移动x格
#     walk_steps=95,  # 每个初始块体游走x步
#     pad = 3
# )
# # ----------------生成Cuboid模型和数据--------------------
m_grav, m_mag = synthesize_gm_model_CB(
        density_list,
        magnetization_list,
        block_size=(7,7,6),
        random_seed=100,
        Xbound=[6,nx-6],  # [x_start, x_end]：X方向起始角点和内部边界（块体从x_start向内部生成）
        Ybound=[6,ny-6],  # [y_start, y_end]：Y方向起始角点和内部边界（块体从y_start向内部生成）
        Zbound=[3,nz-3],  # [z_start, z_end]：Z方向起始角点和内部边界（块体从z_start向内部生成）
        gap = 1
)
filepath_kernel_grav = _DATA_ROOT + r'/Generate_kernelmatrix/G56x64x24_grav_Jining.mat'
filepath_kernel_mag = _DATA_ROOT + r'/Generate_kernelmatrix/G56x64x24_deltaT_I90_D0_Jining.mat'
# 读取核矩阵
kernel_grav = h5py.File(filepath_kernel_grav)
kernel_mag = h5py.File(filepath_kernel_mag)
G_grav = kernel_grav['G']
print('G_grav Dtype', G_grav.dtype)
G_mag = kernel_mag['G']
G_grav = np.mat(G_grav).transpose(1, 0)
G_mag = np.mat(G_mag).transpose(1, 0)
G_grav_tensor = torch.tensor(G_grav, dtype=torch.float64, device='cuda')
G_mag_tensor = torch.tensor(G_mag, dtype=torch.float64, device='cuda')
m_grav = np.nan_to_num(m_grav)
m_grav = m_grav.reshape((nx,ny,nz),order='F')
m_mag = np.nan_to_num(m_mag)
m_mag = m_mag.reshape((nx,ny,nz),order='F')
# 绘制实测数据预测模型的正演结果图
m_grav_re = m_grav.reshape((56 * 64 * 24, 1), order='F')
m_mag_re = m_mag.reshape((56 * 64 * 24, 1), order='F')
d_grav = np.mat(G_grav) * np.mat(m_grav_re) * 1000
d_mag = np.mat(G_mag) * np.mat(-m_mag_re)
d_grav = d_grav.A.reshape((yobs,xobs))
d_mag = d_mag.A.reshape((yobs,xobs))
# 加噪
random.seed(1)
d_grav += np.random.normal(0, 0.01 * np.max(d_grav), (yobs,xobs))
random.seed(2)
d_mag += np.random.normal(0, 0.01 * np.max(d_mag), (yobs,xobs))

scio.savemat('CB_Combination_Grav.mat', {'d': d_grav, 'm': m_grav})
scio.savemat('CB_Combination_mag.mat', {'d': d_mag, 'm': m_mag})