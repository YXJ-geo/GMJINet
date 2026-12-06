# ---------------------------------------------------------------------------
# Data locations. Override with environment variables instead of editing code:
#   DL_DATA_ROOT   synthetic datasets / kernel matrices  (default ../Forward_modeling)
#   DL_FIELD_ROOT  field data (Jining survey)            (default ../Fielddata)
# ---------------------------------------------------------------------------
import os as _os

_DATA_ROOT = _os.environ.get('DL_DATA_ROOT', '../Forward_modeling')
_FIELD_ROOT = _os.environ.get('DL_FIELD_ROOT', '../Fielddata')
_WEIGHTS = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                      '..', '..', 'weights')
import torch
import torch.nn as nn

from MIMO_VNet import MIMO_VNet
from MBIOVnet import *

import matplotlib as mpl

from Methods import *
import scipy.io as scio
import h5py
import numpy as np
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
mpl.use('Qt5Agg')

nx = 56
ny = 64
nz = 24
xobs = 56
yobs = 64
xline = 30 # 0，28，56
yline = 43 # 0，32，64
density = 0.8 * 1000
magnetization = -39
density_real = 0.8 * 1000
magnetization_real = -39
ratio_den = density_real / density
ratio_mag = magnetization_real / magnetization
# w_grav = density_real // 2
# w_mag = abs(magnetization_real // 2)
w_grav = 0.3e3
w_mag = 14
density_list = [0.4, 0.5, 0.6, 0.7, 0.8]
magnetization_list = [16, 21, 27, 33, 39]
# 多分类
NUM_CLASSES_GRAV = len(density_list)
NUM_CLASSES_MAG = len(magnetization_list)  # 多分类类别数

# azim = 30

# GMJINET-datadriven
# 重力数据RMSE Ed tensor(1.4259, dtype=torch.float64)
# 磁力数据RMSE Ed tensor(237.8339, dtype=torch.float64)
# GMJINET-Physics
# 重力数据RMSE Ed tensor(0.5478, dtype=torch.float64)
# 磁力数据RMSE Ed tensor(61.1543, dtype=torch.float64)

# filepath_nn = _WEIGHTS + r'/Param_MBIOVnet_变物性数据集_注意力80.pth'
filepath_nn = r'./实测_迁移微调0w2.pth'


# 导入模型
model = MBIOVnet(nla="none", num_classes_grav=NUM_CLASSES_GRAV, num_classes_mag=NUM_CLASSES_MAG)
# model = MIMO_VNet(nla="none", num_classes_grav=NUM_CLASSES_GRAV, num_classes_mag=NUM_CLASSES_MAG)

filepath_grav = _FIELD_ROOT + r'/data_processed/grav/Jining_Fielddata_grav.mat'
filepath_mag = _FIELD_ROOT + r'/data_processed/mag/Jining_Fielddata_RTPmag.mat'
filepath_kernel_grav = _DATA_ROOT + r'/Generate_kernelmatrix/G56x64x24_grav_Jining.mat'
filepath_kernel_mag = _DATA_ROOT + r'/Generate_kernelmatrix/G56x64x24_deltaT_I90_D0_Jining.mat'

# 读取数据
tru_grav = scio.loadmat(filepath_grav)
d_grav = tru_grav['A']
d_grav = np.nan_to_num(d_grav)
d_grav = d_grav.reshape((1,1,yobs,xobs),order='F')

tru_mag = scio.loadmat(filepath_mag)
d_mag = tru_mag['Tp']
d_mag = np.nan_to_num(d_mag)
d_mag = d_mag.reshape((1,1,yobs,xobs),order='F')

# # 绘制二维图
# plot_contour_d_Jining_res_auto(d_grav[0,0], dtype='grav', name='tru_d_grav', low=-2, high=16, ncolor=18, tick_interval=2)
# plot_contour_d_Jining_res_auto(d_mag[0,0], dtype='mag', name='tru_d_mag', low=-500, high=5500, ncolor=12, tick_interval=2)

# # 按密度比例缩放观测异常
# d_grav = d_grav * ratio_den
# d_mag = d_mag * ratio_mag

# 标准化
# # 变物性数据集——————————————————————————————————————————————————
tra_d_grav_mean=2.947265625
tra_d_grav_std=3.919921875
tra_d_mag_mean=307.0
tra_d_mag_std=1201.0
# #——————————————————————————————————————————————————————————
d_grav_n = Zscore_Normalization_Val(d_grav,mean=tra_d_grav_mean, std=tra_d_grav_std)
d_mag_n = Zscore_Normalization_Val(d_mag,mean=tra_d_mag_mean, std=tra_d_mag_std)

d_grav_n = torch.tensor(d_grav_n, dtype=torch.float32)
d_mag_n = torch.tensor(d_mag_n, dtype=torch.float32)

# 调用模型预测
model.load_state_dict(torch.load(filepath_nn, map_location=torch.device('cpu')))
model = model.cuda()
model.eval()
with torch.no_grad():
    pre_m_grav, pre_m_mag = model(d_grav_n.cuda(), d_mag_n.cuda())
    pre_m_grav, pre_m_mag = torch.sigmoid(pre_m_grav), torch.sigmoid(pre_m_mag)

# 3. 预测结果转物性值（核心调用）
pre_m_grav = preds_to_property_max_prob(pre_m_grav, density_list, prob_threshold=0)*1000    # 密度物性矩阵 (56,64,24)
pre_m_mag = preds_to_property_max_prob(pre_m_mag, magnetization_list, prob_threshold=0)   # 磁化强度物性矩阵 (56,64,24)

pre_m_grav_3D = pre_m_grav.cpu().numpy()
pre_m_mag_3D = pre_m_mag.cpu().numpy()
pre_m_grav = pre_m_grav.cpu().numpy()
pre_m_mag = pre_m_mag.cpu().numpy()

# # # 绘制三维图
Model_field_Jining(pre_m_grav, w_grav, type='grav', name='pre_m_grav', pltcb=False)
Model_field_Jining(pre_m_mag, w_mag, type='mag', name='pre_m_mag', pltcb=False)

# 物性交会图
plot_property_crossplot(pre_m_grav / 1000, pre_m_mag, name='cross_plot_field{}'.format('p'),
                        density_unit='g/cm³', magnetization_unit='A/m', color='blue', alpha=0.3, figsize=(8, 7))

# 保留大于截断值的模型区域（非掩码）
pre_m_grav_th = np.where(pre_m_grav > w_grav, pre_m_grav, 0)
pre_m_mag_th = np.where(pre_m_mag > w_mag, pre_m_mag, 0)

# 转换为掩码
pre_m_grav_th = pre_m_grav_th != 0
pre_m_mag_th = pre_m_mag_th != 0

# plot_3d_model_borders(pre_m_grav_th, pre_m_mag_th)

# 绘制模型重合区域三维图（同源区域）（掩码）
pre_m_homo = pre_m_grav_th & pre_m_mag_th
# Model_homo(pre_m_homo)
# Model_binary(pre_m_grav_th,type="grav")
# Model_binary(pre_m_mag_th,type="mag")
Model_binary(pre_m_homo,type="homo")

# # 绘制模型（重、磁、同源区域绘制在同一个3D图中）（掩码）
pre_m_grav_only = pre_m_grav_th & ~pre_m_homo
pre_m_mag_only = pre_m_mag_th & ~pre_m_homo
# Model_together(pre_m_grav_only, pre_m_mag_only, pre_m_homo)

# 绘制实测数据预测模型的正演结果图
kernel_grav = h5py.File(filepath_kernel_grav)
kernel_mag = h5py.File(filepath_kernel_mag)
G_grav = kernel_grav['G']
print('G_grav Dtype',G_grav.dtype)
G_mag = kernel_mag['G']
G_grav = np.mat(G_grav).transpose(1,0)
G_mag = np.mat(G_mag).transpose(1,0)
pre_m_grav = pre_m_grav.reshape((56*64*24,1),order='F')
pre_m_mag = pre_m_mag.reshape((56*64*24,1),order='F')
pre_d_grav = np.mat(G_grav) * np.mat(pre_m_grav)
print('pre_d_grav Dtype',pre_d_grav.dtype)
pre_d_mag = np.mat(G_mag) * np.mat(-pre_m_mag)
pre_d_grav = pre_d_grav.reshape((yobs,xobs))
pre_d_mag = pre_d_mag.reshape((yobs,xobs))


# 计算残差
res_d_grav = pre_d_grav - np.mat(d_grav[0, 0])
res_d_mag = pre_d_mag - np.mat(d_mag[0, 0])
print('重力数据RMSE Ed', RMSE(pre_d_grav, np.mat(d_grav[0, 0])))
print('磁力数据RMSE Ed', RMSE(pre_d_mag, np.mat(d_mag[0, 0])))

# # #绘制带测线的二维图
# x = 0，28，56
# y = 0，32，64

# # 绘制预测模型深度剖面图（X-迁移学习-数据拟合+结构约束）
if filepath_nn == _WEIGHTS + r'/Param_MBIOVnet_变物性数据集_注意力80.pth':
    plot_contour_d_Jining_res_auto(pre_d_grav, dtype='grav', name='pre_d_grav{}'.format('D'), low=-2, high=16, ncolor=18, tick_interval=2)
    plot_contour_d_Jining_res_auto(pre_d_mag, dtype='mag', name='pre_d_mag{}'.format('D'), low=-500, high=5500, ncolor=12, tick_interval=2)
    plot_contour_d_Jining_res_auto(res_d_grav, dtype='grav', name='res_d_grav{}'.format('D'), low=-5, high=5, ncolor=10, tick_interval=2)
    plot_contour_d_Jining_res_auto(res_d_mag, dtype='mag', name='res_d_mag{}'.format('D'), low=-500, high=500, ncolor=10, tick_interval=2)

    plot_xoz_border_combined(pre_m_grav_3D, pre_m_mag_3D, xline_grav=28, xline_mag=28, zend=21, name='lineX_interpr{}'.format('D'))
    plot_yoz_border_combined(pre_m_grav_3D, pre_m_mag_3D, yline_grav=44, yline_mag=44, zend=21, name='lineY_interpr{}'.format('D'))
    plot_xoz_border(pre_m_grav_3D, pre_m_mag_3D, xline_grav=28, xline_mag=28, zend=21, dtype='grav', name='lineX_grav{}'.format('D'))
    plot_xoz_border(pre_m_grav_3D, pre_m_mag_3D, xline_grav=28, xline_mag=28, zend=21, dtype='mag', name='lineX_mag{}'.format('D'))
    plot_yoz_border(pre_m_grav_3D, pre_m_mag_3D, yline_grav=44, yline_mag=44, zend=21, dtype='grav', name='lineY_grav{}'.format('D'))
    plot_yoz_border(pre_m_grav_3D, pre_m_mag_3D, yline_grav=44, yline_mag=44, zend=21, dtype='mag', name='lineY_mag{}'.format('D'))
else:
    plot_contour_d_Jining_res_auto(pre_d_grav, dtype='grav', name='pre_d_grav{}'.format('P'), low=-2, high=16, ncolor=18, tick_interval=2)
    plot_contour_d_Jining_res_auto(pre_d_mag, dtype='mag', name='pre_d_mag{}'.format('P'), low=-500, high=5500, ncolor=12, tick_interval=2)
    plot_contour_d_Jining_res_auto(res_d_grav, dtype='grav', name='res_d_grav{}'.format('P'), low=-5, high=5, ncolor=10, tick_interval=2)
    plot_contour_d_Jining_res_auto(res_d_mag, dtype='mag', name='res_d_mag{}'.format('P'), low=-500, high=500, ncolor=10, tick_interval=2)

    plot_xoz_border_combined(pre_m_grav_3D, pre_m_mag_3D, xline_grav=28, xline_mag=28, zend=21, name='lineX_interpr{}'.format('P'))
    plot_yoz_border_combined(pre_m_grav_3D, pre_m_mag_3D, yline_grav=44, yline_mag=44, zend=21, name='lineY_interpr{}'.format('P'))
    plot_xoz_border(pre_m_grav_3D, pre_m_mag_3D, xline_grav=28, xline_mag=28, zend=21, dtype='grav', name='lineX_grav{}'.format('P'))
    plot_xoz_border(pre_m_grav_3D, pre_m_mag_3D, xline_grav=28, xline_mag=28, zend=21, dtype='mag', name='lineX_mag{}'.format('P'))
    plot_yoz_border(pre_m_grav_3D, pre_m_mag_3D, yline_grav=44, yline_mag=44, zend=21, dtype='grav', name='lineY_grav{}'.format('P'))
    plot_yoz_border(pre_m_grav_3D, pre_m_mag_3D, yline_grav=44, yline_mag=44, zend=21, dtype='mag', name='lineY_mag{}'.format('P'))



