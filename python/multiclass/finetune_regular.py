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
import time
from MBIOVnet import *
from Methods import *
import scipy.io as scio
import h5py
import numpy as np
import os
import pandas as pd
import torch.backends.cudnn as cudnn
import random

"""
反演-迁移学习

（1）使用结构一致性约束损失，微调‘Inv_MBIOV.py’中训练完成的网络参数

    Loss = w * (Loss_structural_consistency - lamda)
    （w为权重系数，用于防止Loss过大导致预优模型特征偏移；lamda为同源系数，用于约束联合反演结果模型间的结构相似度）
    损失函数意为：令网络模型能够实现重磁同源度为lamda的反演结果

    微调网络模型将结合新输入数据的结构一致性特征生成反演结果
    
（2）使用数据拟合损失，微调‘Inv_MBIOV.py’中训练完成的网络参数

    Loss = d_obs - d_pre
    损失函数意为：令网络模型能够实现最小化重磁数据拟合差的反演结果

    微调网络模型将结合新输入数据的异常特征生成反演结果
    
（3）使用模型平滑损失，微调‘Inv_MBIOV.py’中训练完成的网络参数

    Loss = body_smooth_loss（）
    损失函数意为：令网络模型能够实现平滑边缘的反演结果
    
    微调网络模型将压制边缘非地质假象生成反演结果
"""

# 固定随机种子
# 固定种子值（可自定义，如42）
seed = 42

# 1. 固定Python自带的随机数生成器
random.seed(seed)

# 2. 固定NumPy的随机数生成器
np.random.seed(seed)

# 3. 固定PyTorch的CPU随机数生成器
torch.manual_seed(seed)

# 4. 固定PyTorch的GPU随机数生成器（单卡）
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)  # 单卡种子

# 5. 禁用cuDNN的自动优化（避免因算法选择随机性导致的差异）
cudnn.benchmark = False  # 关闭自动优化（确保每次运行用相同算法）
cudnn.deterministic = True  # 强制使用确定性算法

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
mpl.use('Qt5Agg')

# 预优模型路径
filepath_nn_params = _WEIGHTS + r'/Param_MBIOVnet_变物性数据集_注意力80.pth'

# 工区数据路径
filepath_grav_field = _FIELD_ROOT + r'/data_processed/grav/Jining_Fielddata_grav.mat'
filepath_mag_field = _FIELD_ROOT + r'/data_processed/mag/Jining_Fielddata_RTPmag.mat'

# 记录训练损失
# filepath_loss = '合成_迁移微调CB.csv'
# filepath_loss = '实测_时间测试_仅数据项.csv'
# filepath_loss = '实测_迁移微调.csv'
# filepath_loss = '{}合成_旧数据集_迁移微调（结构一致_数据拟合_边界平滑）.csv'.format(data_num)

# 微调模型保存路径
# filepath_nn_params_save = r'./合成_迁移微调CB.pth'
filepath_nn_params_save = r'./合成_迁移微调REGS-newcenter.pth'

# 重磁核矩阵路径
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

nx = 56
ny = 64
nz = 24
xobs = 56
yobs = 64
# 迁移学习物性范围
# 10类输入输出
density_list = [0.4, 0.5, 0.6, 0.7, 0.8]
magnetization_list = [16, 21, 27, 33, 39]

# 新1类 输入
density_list = [0.45, 0.45, 0.45, 0.45, 0.45]
magnetization_list = [30, 30, 30, 30, 30]
# 新1类 输出
density_list1 = [0.45, 0.45, 0.45, 0.45, 0.45]
magnetization_list1 = [30, 30, 30, 30, 30]

# # 新1类 输入
# density_list = [0.45, 0.45, 0.45, 0.45, 0.45]
# magnetization_list = [30, 30, 30, 30, 30]
# # 旧10类输出
# density_list1 = [0.4, 0.5, 0.6, 0.7, 0.8]
# magnetization_list1 = [16, 21, 27, 33, 39]

# 新10类 输入
density_list = [0.4, 0.45, 0.6, 0.7, 0.8]
magnetization_list = [10, 30, 27, 21, 39]
# 新10类输出
density_list1 = [0.4, 0.45, 0.6, 0.7, 0.8]
magnetization_list1 = [10, 30, 27, 21, 39]

# 新10类 输入
density_list = [0.3, 0.45, 0.6, 0.7, 0.8]
magnetization_list = [13, 30, 27, 21, 39]
# 新10类输出
density_list1 = [0.3, 0.45, 0.6, 0.7, 0.8]
magnetization_list1 = [13, 30, 27, 21, 39]
## 良好
# 新10类 输入
density_list = [0.3, 0.45, 0.6, 0.7, 0.8]
magnetization_list = [13, 21, 30, 21, 39]
# 新10类输出
density_list1 = [0.3, 0.45, 0.6, 0.7, 0.8]
magnetization_list1 = [13, 21, 30, 21, 39]

# 新10类 输入
density_list = [0.35, 0.45, 0.55, 0.65, 0.75]
magnetization_list = [13, 18, 24, 30, 36]
# 新10类输出
density_list1 = [0.35, 0.45, 0.55, 0.65, 0.75]
magnetization_list1 = [13, 18, 24, 30, 36]

w_grav = 0.3e3
w_mag = 8
# 多分类
NUM_CLASSES_GRAV = len(density_list)
NUM_CLASSES_MAG = len(magnetization_list)  # 多分类类别数

# 重力模块学习率
learning_rate_grav = 1e-5 # 修改前1e-6
# 磁力模块学习率
learning_rate_mag = 1e-5 # 修改前1e-6
# 单次反传的学习率
learning_rate = 1e-9

epochs = 2000 # 修改前为12000
lr_weight_decay_step = epochs//2 # 修改前为epochs//5
lr_weight_decay = 0.5 # 修改前为0.5
lr_weight_eps = 1e-7 # 修改前1e-7
accum_iters = 4
earlystop_threshold = 1e-4
patience = epochs
num_tasks = 2
weight_decay = 0

# 数据拟合停止阈值
threshold_grav = 0.00005 # 修改前为0.0005
threshold_mag = 0.00005
# 模型项（L2、L3、L4）的初始权重和最终权重（冷却法参数）
model_weight_final = 0.1  # 最终小权重（弱化模型约束）
# ——————————————————————————关键参数备份！！！！！（实际没加结构约束--消融W2）——————————————————————————
# # 初始化模型项权重（合成RW）
# w1g, w2g, w3g, w4g = 250*(5*1e0), 1*(1*1e2), 1*(1.5*3e2), 1.5*(0.5*1e1)
# w1m, w2m, w3m, w4m = 2*(5*1e0), 1.5*(1*5e1), 1*(1.5*3e2), 1.5*(0.5*1e1)
# # 初始化模型项权重（合成CB）
# w1g, w2g, w3g, w4g = 250*(5*1e0), 1*(1*1e2), 1*(1.5*3e2), 1.5*(0.5*1e1)
# w1m, w2m, w3m, w4m = 2*(5*1e0), 1.5*(1*5e1), 1*(1.5*3e2), 1.5*(0.5*1e1)
# # 初始化模型项权重（实测）
# w1g, w2g, w3g, w4g = 250,300,50,1
# w1m, w2m, w3m, w4m = 5,300,50,5
# ——————————————————————————关键参数备份！！！！！（正确版）——————————————————————————
# # 初始化模型项权重（合成RW）GJI中RW的可替代参数方案
# w1g, w2g, w3g, w4g = 250*(5*1e0), 1*(1*1e2)*1e1, 1*(1.5*3e2), 1.5*(0.5*1e1)
# w1m, w2m, w3m, w4m = 2*(5*1e0), 1.5*(1*5e1)*1e1, 1*(1.5*3e2), 1.5*(0.5*1e1)
# # 初始化模型项权重（合成CB）
# w1g, w2g, w3g, w4g = 250*(5*1e0), 1*(1*1e2)*1e1, 1*(1.5*3e2), 1.5*(0.5*1e1)
# w1m, w2m, w3m, w4m = 2*(5*1e0), 1.5*(1*5e1)*1e1, 1*(1.5*3e2), 1.5*(0.5*1e1)
# # 初始化模型项权重（实测）
# w1g, w2g, w3g, w4g = 250,0,0,0
# w1m, w2m, w3m, w4m = 5,0,0,0
# ——————————————————————————关键参数备份！！！！！（调参使用）——————————————————————————
# 初始化模型项权重（合成REGS）数据+结构耦合+平滑+深度加权
# 初始平衡量级
w1g, w2g, w3g, w4g = 1, 1, 1, 1e-2
w1m, w2m, w3m, w4m = 1, 1e2, 1e2, 1e1
# 逐步调参
# w1g, w2g, w3g, w4g = 1, 16, 1, 1e-2
# w1m, w2m, w3m, w4m = 1, 16e2, 1e2, 1e1
w1g, w2g, w3g, w4g = 1, 25, 1, 1e-2
w1m, w2m, w3m, w4m = 1, 25e2, 1e2, 1e1

# 读取预优模型
model = MBIOVnet(nla="none", num_classes_grav=NUM_CLASSES_GRAV, num_classes_mag=NUM_CLASSES_MAG)
model.load_state_dict(torch.load(filepath_nn_params, map_location='cpu'))
# # 关键操作：冻结BN层的统计量更新，强制使用预训练的running_mean/running_var
for m in model.modules():
    if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d, nn.BatchNorm1d)):
        # 1. 固定BN层的running_mean和running_var，不随新数据更新
        m.eval()  # 此操作会让BN层使用running_mean而非批次统计量
        m.training = False  # 显式锁定training属性为False，防止被后续model.train()覆盖
        # 2. 但允许BN层的gamma和beta参数被微调（如需）
        m.weight.requires_grad = True  # 保留缩放参数的可训练性
        m.bias.requires_grad = True    # 保留偏移参数的可训练性
# 冻结特定模块（如shared_encoder）
def freeze_module(module):
    for param in module.parameters():
        param.requires_grad = False  # 固定参数，不计算梯度
    # 递归冻结所有子模块（关键！）
    for child in module.children():
        freeze_module(child)

# 冻结特定模块特定通道
def freeze_conv1_channels(module, freeze_channel_indices, out_channels):
    """
    冻结OutputTransition模块中指定输出通道的参数
    :param module: OutputTransition实例
    :param freeze_channel_indices: 要冻结的通道索引列表（如[0,2]表示冻结第0、2通道）
    :param out_channels: 总输出通道数（如你的outchan=5）
    """
    # 1. 校验通道索引合法性
    for idx in freeze_channel_indices:
        if idx < 0 or idx >= out_channels:
            raise ValueError(f"通道索引{idx}超出范围（0~{out_channels - 1}）")

    # 2. 处理卷积层（conv0/conv1）的权重和偏置
    for conv_layer in [module.conv1]:
        # 处理权重：shape [out_chans, in_chans, d, h, w]
        weight = conv_layer.weight  # nn.Parameter
        # 遍历要冻结的通道，设置对应权重的requires_grad=False
        for chan_idx in freeze_channel_indices:
            weight.data[chan_idx].requires_grad = False  # 仅冻结该通道的权重

        # 处理偏置（如果有）：shape [out_chans]
        if conv_layer.bias is not None:
            bias = conv_layer.bias
            for chan_idx in freeze_channel_indices:
                bias.data[chan_idx].requires_grad = False

    # 3. 可选：同步冻结BatchNorm层中对应通道的参数（若需要）
    bn_weight = module.bn.weight
    bn_bias = module.bn.bias
    for chan_idx in freeze_channel_indices:
        bn_weight.data[chan_idx].requires_grad = False
        bn_bias.data[chan_idx].requires_grad = False


def init_specific_channels(module, init_channel_indices, out_channels, init_type="constant", init_kwargs=None):
    """
    进阶版：支持多种初始化方式（常量/正态/均匀）
    :param init_type: 初始化类型：constant（常量）/normal（正态）/uniform（均匀）
    :param init_kwargs: 初始化参数（如constant传{"val":0.0}，normal传{"mean":0, "std":0.01}）
    """
    init_kwargs = init_kwargs or {}
    for idx in init_channel_indices:
        if idx < 0 or idx >= out_channels:
            raise ValueError(f"通道索引{idx}超出范围（0~{out_channels - 1}）")

    # 定义初始化函数
    def _init_tensor(tensor, indices, type_, kwargs):
        if type_ == "constant":
            tensor[indices] = kwargs.get("val", 0.0)
        elif type_ == "normal":
            tensor[indices] = torch.normal(kwargs.get("mean", 0), kwargs.get("std", 0.01), size=tensor[indices].shape)
        elif type_ == "uniform":
            tensor[indices] = torch.uniform(kwargs.get("low", 0), kwargs.get("high", 1), size=tensor[indices].shape)
        return tensor

    # 初始化卷积层
    for conv_layer in [module.conv0, module.conv1]:
        conv_layer.weight.data = _init_tensor(conv_layer.weight.data, init_channel_indices, init_type, init_kwargs)
        if conv_layer.bias is not None:
            conv_layer.bias.data = _init_tensor(conv_layer.bias.data, init_channel_indices, init_type, init_kwargs)

    # 初始化BN层
    module.bn.weight.data = _init_tensor(module.bn.weight.data, init_channel_indices, init_type, init_kwargs)
    module.bn.bias.data = _init_tensor(module.bn.bias.data, init_channel_indices, init_type, init_kwargs)

# # # REGS冻结-旧10类
# freeze_module(model.task1encoder)
# freeze_module(model.task2encoder)
# freeze_module(model.shared_encoder)
#
# freeze_module(model.task1decoder.upto8)
# freeze_module(model.task1decoder.upto16)
# freeze_module(model.task1decoder.upto32)
# freeze_module(model.task1decoder.prop_shape_attn)
# freeze_module(model.task1decoder.output32.conv0)
# # freeze_conv1_channels(module=model.task1decoder.output32, freeze_channel_indices=[1,2,3], out_channels=5)
#
#
# freeze_module(model.task2decoder.upto8)
# freeze_module(model.task2decoder.upto16)
# freeze_module(model.task2decoder.upto32)
# freeze_module(model.task2decoder.prop_shape_attn)
# freeze_module(model.task2decoder.output32.conv0)
# # freeze_conv1_channels(module=model.task2decoder.output32, freeze_channel_indices=[1,2,3], out_channels=5)

# # 冻结共享编码器（保留任务专属编码器和解码器的可训练性）
# REGS冻结-新10类-差异较大-开放更多参数微调
freeze_module(model.task1encoder)
freeze_module(model.task2encoder)
freeze_module(model.shared_encoder)

freeze_module(model.task1decoder.upto8)
freeze_module(model.task1decoder.upto16)
freeze_module(model.task1decoder.upto32)
freeze_module(model.task1decoder.prop_shape_attn)
freeze_module(model.task1decoder.output32.conv0)
# freeze_conv1_channels(module=model.task1decoder.output32, freeze_channel_indices=[1,2,3], out_channels=5)


freeze_module(model.task2decoder.upto8)
freeze_module(model.task2decoder.upto16)
freeze_module(model.task2decoder.upto32)
freeze_module(model.task2decoder.prop_shape_attn)
freeze_module(model.task2decoder.output32.conv0)
# freeze_conv1_channels(module=model.task2decoder.output32, freeze_channel_indices=[1,2,3], out_channels=5)




# 检查可训练参数数量
trainable_params_t1 = sum(p.numel() for p in model.task1encoder.parameters() if p.requires_grad) + \
                      sum(p.numel() for p in model.task1decoder.parameters() if p.requires_grad)
print(f"重力任务可训练参数数量: {trainable_params_t1}")  # 若为0，则无参数可更新
# 检查可训练参数数量
trainable_params_t2 = sum(p.numel() for p in model.task2encoder.parameters() if p.requires_grad) + \
                      sum(p.numel() for p in model.task2decoder.parameters() if p.requires_grad)
print(f"磁力任务可训练参数数量: {trainable_params_t2}")  # 若为0，则无参数可更新
# 检查可训练参数数量
trainable_params_share = sum(p.numel() for p in model.shared_encoder.parameters() if p.requires_grad)
print(f"融合模块可训练参数数量: {trainable_params_share}")  # 若为0，则无参数可更新

# # 读取工区数据
# tru_grav = scio.loadmat(filepath_grav_field)
# d_grav = tru_grav['A']
# d_grav = np.nan_to_num(d_grav)
# d_grav = d_grav.reshape((1,1,yobs,xobs))
#
# tru_mag = scio.loadmat(filepath_mag_field)
# d_mag = tru_mag['Tp']
# d_mag = np.nan_to_num(d_mag)
# d_mag = d_mag.reshape((1,1,yobs,xobs))

# # # # 生成合成数据
# # ----------------生成REGS模型和数据--------------------
mspace = (56, 64, 24)
def add_model(m, mspace, size, loc, value=1):
    """
    向已有三维模型中叠加一个立方体异常体（唯一基础生成函数）

    参数:
        m : np.ndarray
            已有三维数值模型数组，0代表背景，非0代表异常体
        mspace : tuple[int, int, int]
            模型空间总尺寸 (nx, ny, nz)
        size : tuple[int, int, int]
            立方体的长宽高 (sx, sy, sz)，对应x/y/z三个方向的网格数
        loc : tuple[int, int, int]
            立方体最小角点起始坐标 (x0, y0, z0)
        value : int/float, 可选
            该立方体对应的物理赋值，默认值为1

    返回:
        np.ndarray
            叠加后的模型数组（原地修改后返回）
    """
    nx, ny, nz = mspace
    sx, sy, sz = size
    x0, y0, z0 = loc
    L, W, H = np.indices((nx, ny, nz))

    # 生成立方体布尔区域，超出空间边界自动截断
    cube = (L >= x0) & (L < x0 + sx) & \
           (W >= y0) & (W < y0 + sy) & \
           (H >= z0) & (H < z0 + sz)

    # 立方体区域赋值为指定value，重叠区域后写入的会覆盖先写入的数值
    m[cube] = value
    return m


# -------------------- 重力模型组合 m_grav --------------------
val1g = density_list[0]  # Type Ⅰ：单个长方体
val2g = density_list[1]  # Type Ⅱ：倾斜岩脉
val3g = density_list[2]  # Type Ⅲ：垂直分离双棱柱
val4g = density_list[3]  # Type Ⅳ：向斜
val5g = density_list[4]  # Type Ⅴ：平行垂直双棱柱
# 初始化数值型模型，0为背景
m = np.zeros(mspace, dtype=np.float32)
# 左上长条——深
m = add_model(m, mspace, size=(18, 6, 6), loc=(5, 46, 13), value=val3g)
# 左下方块——浅
m = add_model(m, mspace, size=(6, 6, 6), loc=(5, 7, 3), value=val4g)
# 中心台阶
m = add_model(m, mspace, size=(6, 12, 3), loc=(21, 28, 15), value=val2g)
m = add_model(m, mspace, size=(6, 12, 3), loc=(24, 28, 12), value=val2g)
m = add_model(m, mspace, size=(6, 12, 3), loc=(27, 28, 9), value=val2g)
m = add_model(m, mspace, size=(6, 12, 3), loc=(31, 28, 6), value=val2g)
#
x0, y0, z0 = 45, 18, 3
step, step2, deep = 3, 15, 3
# 右下
# m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0, z0), value=val2g)
# m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0 + step, z0 + deep), value=val2g)
# m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0 + 2 * step, z0 + 2 * deep), value=val2g)
m = add_model(m, mspace, size=(8, 18, 3), loc=(x0, y0 - step - 6 - 3, z0), value=val1g)
# 右上
m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0 + 2 * step + step2, z0 + 2 * deep), value=val5g)
m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0 + 3 * step + step2, z0 + deep), value=val5g)
m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0 + 4 * step + step2, z0), value=val5g)
m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0 + 1 * step + step2, z0 + 3 * deep), value=val5g)
# m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0 + 0 * step + step2, z0 + 4 * deep), value=val2g)
# m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0 - 1 * step + step2, z0 + 5 * deep), value=val2g)
# m_grav = m[:, :, ::-1]  # Z轴反转
m_grav = m

# -------------------- 磁力模型组合 m_mag --------------------
val1g = magnetization_list[0]  # Type Ⅰ：单个长方体
val2g = magnetization_list[1]  # Type Ⅱ：倾斜岩脉
val3g = magnetization_list[2]  # Type Ⅲ：垂直分离双棱柱
val4g = magnetization_list[3]  # Type Ⅳ：向斜
val5g = magnetization_list[4]  # Type Ⅴ：平行垂直双棱柱
# 初始化数值型模型，0为背景
m = np.zeros(mspace, dtype=np.float32)
# 左上方块——浅
m = add_model(m, mspace, size=(6, 6, 6), loc=(5, 46, 5), value=val3g)
# 左下长条——深
m = add_model(m, mspace, size=(18, 6, 6), loc=(5, 7, 13), value=val4g)
# 中心台阶
m = add_model(m, mspace, size=(6, 12, 3), loc=(21, 28, 15), value=val2g)
m = add_model(m, mspace, size=(6, 12, 3), loc=(24, 28, 12), value=val2g)
m = add_model(m, mspace, size=(6, 12, 3), loc=(27, 28, 9), value=val2g)
m = add_model(m, mspace, size=(6, 12, 3), loc=(31, 28, 6), value=val2g)
#
x0, y0, z0 = 45, 18, 3
step, step2, deep = 3, 15, 3
# 右下台阶——浅
m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0, z0), value=val5g)
m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0 + step, z0 + deep), value=val5g)
m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0 + 2 * step, z0 + 2 * deep), value=val5g)
# 右上片状——浅
m = add_model(m, mspace, size=(18, 6, 3), loc=(x0 - 10, y0 + 4 * step + step2, z0), value=val1g)
# m_mag = m[:, :, ::-1]  # Z轴反转
m_mag = m

m_grav = np.nan_to_num(m_grav)
m_grav = m_grav.reshape((nx,ny,nz),order='F')
m_mag = np.nan_to_num(m_mag)
m_mag = m_mag.reshape((nx,ny,nz),order='F')
# # # 绘制实测数据预测模型的正演结果图
m_grav_re = m_grav.reshape((56 * 64 * 24, 1), order='F')
m_mag_re = m_mag.reshape((56 * 64 * 24, 1), order='F')
d_grav = np.mat(G_grav) * np.mat(m_grav_re) * 1000
d_mag = np.mat(G_mag) * np.mat(-m_mag_re)
d_grav = d_grav.A.reshape((1,1,yobs,xobs))
d_mag = d_mag.A.reshape((1,1,yobs,xobs))

# 合成数据加噪
random.seed(1)
d_grav += np.random.normal(0, 0.01 * np.max(d_grav), (1,1,yobs,xobs))
random.seed(2)
d_mag += np.random.normal(0, 0.01 * np.max(d_mag), (1,1,yobs,xobs))


# 全局标准化参数mean, std
# # 变物性数据集——————————————————————————————————————————————————
tra_d_grav_mean=2.947265625
tra_d_grav_std=3.919921875
tra_d_mag_mean=307.0
tra_d_mag_std=1201.0
#——————————————————————————————————————————————————————————
d_grav_n = Zscore_Normalization_Val(d_grav,mean=tra_d_grav_mean, std=tra_d_grav_std)
d_mag_n = Zscore_Normalization_Val(d_mag,mean=tra_d_mag_mean, std=tra_d_mag_std)
# 转为张量
tra_d_grav_mean = torch.tensor(tra_d_grav_mean, dtype=torch.float32)
tra_d_grav_std = torch.tensor(tra_d_grav_std, dtype=torch.float32)
tra_d_mag_mean = torch.tensor(tra_d_mag_mean, dtype=torch.float32)
tra_d_mag_std = torch.tensor(tra_d_mag_std, dtype=torch.float32)
d_grav_n = torch.tensor(d_grav_n, dtype=torch.float32)
d_mag_n = torch.tensor(d_mag_n, dtype=torch.float32)
d_grav = torch.tensor(d_grav, dtype=torch.float32)
d_mag = torch.tensor(d_mag, dtype=torch.float32)

optimizer_t1 = torch.optim.Adam([{'params': model.task1encoder.parameters(), 'lr': learning_rate_grav, 'eps': lr_weight_eps},
                                 {'params': model.task1decoder.parameters(), 'lr': learning_rate_grav,
                                  'eps': lr_weight_eps, 'weight_decay':weight_decay}])
optimizer_t2 = torch.optim.Adam([{'params': model.task2encoder.parameters(), 'lr': learning_rate_mag, 'eps': lr_weight_eps},
                                 {'params': model.task2decoder.parameters(), 'lr': learning_rate_mag,
                                  'eps': lr_weight_eps, 'weight_decay':weight_decay}])
optimizer_share = torch.optim.Adam(
    [{'params': model.shared_encoder.parameters(), 'lr': learning_rate_grav, 'eps': lr_weight_eps, 'weight_decay':weight_decay}])
optimizer = torch.optim.Adam(
    [{'params': model.parameters(), 'lr': learning_rate, 'eps': lr_weight_eps}])

scheduler_t1 = torch.optim.lr_scheduler.StepLR(optimizer_t1, step_size=lr_weight_decay_step, gamma=lr_weight_decay)
scheduler_t2 = torch.optim.lr_scheduler.StepLR(optimizer_t2, step_size=lr_weight_decay_step, gamma=lr_weight_decay)
scheduler_shared = torch.optim.lr_scheduler.StepLR(optimizer_share, step_size=lr_weight_decay_step,
                                                   gamma=lr_weight_decay)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=lr_weight_decay_step,
                                                   gamma=lr_weight_decay)
# 定义梯度储存器
# 任务1的梯度由任务1的loss产生
grad_grav = {}
for param in model.parameters():
    grad_grav[param] = torch.zeros_like(param, device='cuda')
# 任务2的梯度由任务2的loss产生
grad_task2 = {}
for param in model.parameters():
    grad_task2[param] = torch.zeros_like(param, device='cuda')
# 共享的梯度由任务1和任务2的加权loss产生
grad_share = {}
for param in model.parameters():
    grad_share[param] = torch.zeros_like(param, device='cuda')

# loss_file = pd.DataFrame(
#     columns=['epoch', 'Grav Data Loss', 'Mag Data Loss', 'Grav Smooth Loss', 'Mag Smooth Loss', 'Grav Depth Loss', 'Mag Depth Loss'])
# loss_file.to_csv(filepath_loss, index=False)

# # 迁移训练
# 必须在CPU上先完成初始化参数加载和层冻结，在把网络放到GPU上！！！！！
model = model.cuda()
model.train()
# 重新检查并锁定BN层状态（关键步骤）
# for m in model.modules():
#     if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d, nn.BatchNorm1d)):
#         m.training = False  # 强制BN层保持eval模式

# 关键操作：冻结BN层的统计量更新，强制使用预训练的running_mean/running_var
for m in model.modules():
    if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d, nn.BatchNorm1d)):
        # 1. 固定BN层的running_mean和running_var，不随新数据更新
        m.eval()  # 此操作会让BN层使用running_mean而非批次统计量
        m.training = False  # 显式锁定training属性为False，防止被后续model.train()覆盖
        # 2. 但允许BN层的gamma和beta参数被微调（如需）
        m.weight.requires_grad = True  # 保留缩放参数的可训练性
        m.bias.requires_grad = True    # 保留偏移参数的可训练性
# 验证BN层状态（可选）
for m in model.modules():
    if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d)):
        print(f"BN层training属性: {m.training}")  # 应输出False（冻结成功）
print(f"模型整体training属性: {model.training}")  # 应输出True（已开启train模式）
early_stop = EarlyStop(patience=patience, threshold=earlystop_threshold)
# 微调
stt = time.time()
for epoch in range(epochs):
    # # 重磁输入均不为0
    # 预测模型(1,5,56,64,24)
    pre_m_grav, pre_m_mag = model(d_grav_n.cuda(), d_mag_n.cuda())
    pre_m_grav, pre_m_mag = torch.sigmoid(pre_m_grav), torch.sigmoid(pre_m_mag)
    # ————————————————————————————————————————————————————————————————————————————————————边界平滑损失————————————————————————————————————————————————————————————————————————————————————
    # 5D输入
    # 重力通道平滑损失：遍历所有重力通道，计算每个通道的平滑损失后求和平均
    loss_smooth_grav = 0.0
    for c in range(NUM_CLASSES_GRAV):
        loss_smooth_grav += body_smooth_loss(pre_m_grav[0, c])
    loss_smooth_grav /= NUM_CLASSES_GRAV  # 保持原平均逻辑

    # 磁力通道平滑损失：同重力逻辑
    loss_smooth_mag = 0.0
    for c in range(NUM_CLASSES_MAG):
        loss_smooth_mag += body_smooth_loss(pre_m_mag[0, c])
    loss_smooth_mag /= NUM_CLASSES_MAG  # 保持原平均逻辑
    # ————————————————————————————————————————————————————————————————————————————————————深度加权损失————————————————————————————————————————————————————————————————————————————————————
    # 5D输入
    # # 李耀国版本
    # 生成深度坐标（z从1到24，1=最浅层，24=最深层）
    # 先做(24,) → (1,1,24)，再扩展到(56,64,24)，完全匹配模型输出维度
    z_depths = torch.arange(start=1, end=nz + 1, dtype=torch.float32)  # 形状：(24,)
    z_depths = z_depths.view(1, 1, nz)  # 调整为(1,1,24)，为X/Y扩展做准备
    # 深度加权函数：
    W_grav = 1 / ((z_depths) ** (2 / 2))  # 重力：1/(z)^2衰减，指数=2/2
    W_mag = 1 / ((z_depths) ** (3 / 2))  # 磁力：1/(z)^3衰减，指数=3/2
    W_grav = W_grav.expand(nx, ny, -1)  # 扩展到(56,64,24)，与模型输出m完全对齐
    W_mag = W_mag.expand(nx, ny, -1)  # 扩展到(56,64,24)，与模型输出m完全对齐
    # ------------------- 仅修改以下多通道求和部分 -------------------
    # 原错误：直接求和平均，丢失通道信息；新逻辑：多通道独立加权后汇总损失
    # 1. 重力多通道深度加权（保留每个通道的独立贡献）
    wm_grav_list = []
    for c in range(NUM_CLASSES_GRAV):  # 遍历5个重力通道
        # 取单个通道的输出：pre_m_grav[0, c] → (56,64,24)，匹配W_grav形状
        single_channel_grav = pre_m_grav[0, c]
        # 单个通道的深度加权
        wm_single_grav = single_channel_grav * W_grav.cuda()
        wm_grav_list.append(wm_single_grav)
    # 所有通道加权后汇总（求和），替代原有的“求和后平均”
    wm_grav = torch.stack(wm_grav_list, dim=0).sum(dim=0)  # (56,64,24)
    # 2. 磁力多通道深度加权（同重力逻辑）
    wm_mag_list = []
    for c in range(NUM_CLASSES_MAG):  # 遍历5个磁力通道
        single_channel_mag = pre_m_mag[0, c]
        wm_single_mag = single_channel_mag * W_mag.cuda()
        wm_mag_list.append(wm_single_mag)
    wm_mag = torch.stack(wm_mag_list, dim=0).sum(dim=0)  # (56,64,24)
    # 3. 深度加权损失计算（保留原逻辑，仅用新的wm_grav/wm_mag）
    loss_depth_grav = torch.sum(torch.pow(wm_grav, 2))  # 加权平方和，直接作为惩罚项
    loss_depth_mag = torch.sum(torch.pow(wm_mag, 2))
    # ————————————————————————————————————————————————————————————————————————————————————数据拟合项损失————————————————————————————————————————————————————————————————————————————————————
    # 正演计算新数据
    # 3. 预测结果转物性值（核心调用） 转3D
    pre_m_grav = preds_to_property_max_prob(pre_m_grav, density_list1,prob_threshold=0) * 1000 # 密度物性矩阵 (56,64,24)
    pre_m_mag = preds_to_property_max_prob(pre_m_mag, magnetization_list1,prob_threshold=0)  # 磁化强度物性矩阵 (56,64,24)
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
    pre_d_mag_flat = torch.matmul(G_mag_tensor, -pre_m_mag_flat.double())
    # 重塑回原始形状
    pre_d_grav = pre_d_grav_flat.reshape(1, 1, yobs, xobs)
    pre_d_mag = pre_d_mag_flat.reshape(1, 1, yobs, xobs)
    # 2.4 标准化（用PyTorch操作替代NumPy）
    # 全局标准化参数（保持与原代码一致）
    pre_d_grav_n = (pre_d_grav - tra_d_grav_mean.cuda()) / tra_d_grav_std.cuda()
    pre_d_mag_n = (pre_d_mag - tra_d_mag_mean.cuda()) / tra_d_mag_std.cuda()

    # 确保观测数据在GPU上，且为float32
    d_grav_n = d_grav_n.cuda().float()  # 形状：(64,56)
    d_mag_n = d_mag_n.cuda().float()
    d_grav = d_grav.cuda().float()
    d_mag = d_mag.cuda().float()
    # 数据拟合项损失（使用PyTorch操作，确保梯度连接）
    # loss_data_grav = SSE(pre_d_grav_n[0,0], d_grav_n[0,0])
    # loss_data_mag = SSE(pre_d_mag_n[0,0], d_mag_n[0,0])
    loss_data_grav = RMSE_train(pre_d_grav[0,0], d_grav[0,0])
    loss_data_mag = RMSE_train(pre_d_mag[0,0], d_mag[0,0])
    # ————————————————————————————————————————————————————————————————————————————————————结构一致性损失————————————————————————————————————————————————————————————————————————————————————
    # 保留大于截断值的模型区域（非掩码）
    # pre_m_grav_th = torch.where(pre_m_grav > w_grav, pre_m_grav, 0)
    # pre_m_mag_th = torch.where(pre_m_mag > w_mag, pre_m_mag, 0)
    # # 转换为掩码
    # pre_m_grav_mask = pre_m_grav_th != 0
    # pre_m_mag_mask = pre_m_mag_th != 0
    # pre_m_grav_mask.float()
    # pre_m_mag_mask.float()
    # # 预测模型的结构一致性
    # pre_struct_consistency = Dice_re(pre_m_grav_mask.cuda(), pre_m_mag_mask.cuda())
    # loss_structural = torch.abs(1 - pre_struct_consistency)

    # 温度系数：
    T_grav = 10
    T_mag = T_grav * (pre_m_grav.max() - pre_m_grav.min()) / (pre_m_mag.max() - pre_m_mag.min())
    # 1. 生成可导软掩码（完美近似你原"大于阈值=1，小于阈值=0"的bool掩码）
    # 大于w_grav → 掩码≈1；小于w_grav → 掩码≈0；过渡区仅±0.03，几乎无误差
    pre_m_grav_soft_mask = torch.sigmoid((pre_m_grav - w_grav) * T_grav-5)
    pre_m_mag_soft_mask = torch.sigmoid((pre_m_mag - w_mag) * T_mag-5)
    # 2. 生成可导的"大于阈值保留原值、小于阈值置0"张量（完美近似你原pre_m_grav_th/pre_m_mag_th）
    # 如果你不需要这个置0后的张量做其他计算，可以删掉这两行
    pre_m_grav_th = pre_m_grav * pre_m_grav_soft_mask
    pre_m_mag_th = pre_m_mag * pre_m_mag_soft_mask
    # 3. 用软掩码计算可导软Dice（与你原硬掩码Dice计算逻辑完全等价，结果误差<0.001）
    # 完全对应你原"转bool→转0-1→算Dice"的流程，只是用连续可导的软掩码替代了硬掩码
    pred1_flat = pre_m_grav_soft_mask.flatten()
    pred2_flat = pre_m_mag_soft_mask.flatten()
    intersection = torch.sum(pred1_flat * pred2_flat)
    union = torch.sum(pred1_flat) + torch.sum(pred2_flat)
    pre_struct_consistency = (2.0 * intersection + 1e-6) / (union + 1e-6)
    loss_structural = 1.0 - pre_struct_consistency
    # ————————————————————————————————————————————————————————————————————————————————————损失函数————————————————————————————————————————————————————————————————————————————————————
    # #————————————————————————————————————————动态调节，冷却版
    # 2. 冷却法调整模型项权重（线性衰减）
    #    公式：当前权重 = 初始值 - (初始值-最终值) * (当前迭代/总迭代)
    # --------------------------
    # 衰减因子：0→1（随迭代从0增加到1）
    decay_factor = (epoch / epochs) ** 1
    # 模型项权重从初始值线性衰减到最终值
    w2g = w2g - (w2g - model_weight_final) * decay_factor
    # w3g = w3g - (w3g - model_weight_final) * decay_factor
    # w4g = w4g - (w4g - model_weight_final) * decay_factor
    w2m = w2m - (w2m - model_weight_final) * decay_factor
    # w3m = w3m - (w3m - model_weight_final) * decay_factor
    # w4m = w4m - (w4m - model_weight_final) * decay_factor
    # # 迁移学习总损失函数
    # 重力损失 = 结构损失 + 数据拟合 + 边缘平滑
    loss_grav = w1g * loss_data_grav + w2g * loss_structural + w3g * loss_smooth_grav + w4g * loss_depth_grav
    # 磁力损失 = 结构损失 + 数据拟合
    loss_mag = w1m * loss_data_mag + w2m * loss_structural + w3m * loss_smooth_mag + w4m * loss_depth_mag
    # 共享模块损失 = 结构损失
    loss_share = 0.5 * (loss_grav + loss_mag)
    # ————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————
    # # 任务1误差loss1反向传播并保存梯度
    loss_grav.backward(retain_graph=True)
    for param in model.parameters():
        if param.grad is not None:
            grad_grav[param] += param.grad.detach().clone()
    # 计算重力解码器梯度范数
    grav_grad_norm = 0.0
    for param in model.task1decoder.parameters():
        if param.grad is not None:
            grav_grad_norm += param.grad.norm().item() ** 2
    grav_grad_norm = np.sqrt(grav_grad_norm)
    model.zero_grad()
    # 任务2误差loss2反向传播并保存梯度
    loss_mag.backward(retain_graph=True)
    for param in model.parameters():
        if param.grad is not None:
            grad_task2[param] += param.grad.detach().clone()
    mag_grad_norm = 0.0
    for param in model.task2decoder.parameters():
        if param.grad is not None:
            mag_grad_norm += param.grad.norm().item() ** 2
    mag_grad_norm = np.sqrt(mag_grad_norm)
    # dynamic_scale = grav_grad_norm / mag_grad_norm
    model.zero_grad()
    # 共享编码器反向传播并保存梯度
    loss_share.backward(retain_graph=True)
    for param in model.parameters():
        if param.grad is not None:
            grad_share[param] += param.grad.detach().clone()
    model.zero_grad()

    # 任务1模块
    # 将loss1梯度传给模型
    for param in model.parameters():
        param.grad = grad_grav[param]
    optimizer_t1.step()
    model.zero_grad()
    # 任务2模块
    # 将loss2梯度传给模型
    for param in model.parameters():
        param.grad = grad_task2[param]
    optimizer_t2.step()
    model.zero_grad()
    # 共享模块
    # 将多任务加权loss梯度传给模型
    for param in model.parameters():
        param.grad = grad_share[param]
    optimizer_share.step()
    model.zero_grad()

    scheduler_t1.step()
    scheduler_t2.step()
    scheduler_shared.step()


    if epoch % 10 == 0:
        print(
            f"Epoch {epoch}, 预测结构相似度损失: {loss_structural.item():.4f},\n"
            f"  重力Ed: {loss_data_grav.item():.4f}, 磁力Ed: {loss_data_mag.item():.4f},\n"
            f"  重力平滑: {loss_smooth_grav.item():.4f}, 磁力平滑: {loss_smooth_mag.item():.4f},\n"
            f"  重力加权: {loss_depth_grav.item():.4f}, 磁力加权: {loss_depth_mag.item():.4f},\n"
            f"  重力解码器梯度范数: {grav_grad_norm:.4f}, 磁力解码器梯度范数: {mag_grad_norm:.4f}")

        # datalist = [epoch, pre_struct_consistency.item(),
        #             loss_data_grav.item(), loss_data_mag.item(), loss_smooth_grav.item(), loss_smooth_mag.item(), loss_depth_grav.item(), loss_depth_mag.item()]
        # data = pd.DataFrame([datalist])
        # data.to_csv(filepath_loss, mode='a', header=False, index=False)

    torch.save(model.state_dict(), filepath_nn_params_save)

    # early_stop(val_loss=loss_data_grav, model=model)
    # if early_stop.stop:
    #     torch.save(early_stop.best_model, filepath_nn_params_save)
    #     print("触发早停，训练结束于epoch{}!".format(epoch + 1))
    #     break
    # elif early_stop.stop is False and epoch + 1 == epochs:
    #     torch.save(early_stop.best_model, filepath_nn_params_save)
    #     print("训练结束，共 {} epochs!".format(epoch + 1))
    #     break
edt = time.time()
print('训练时间{}s'.format(edt - stt))