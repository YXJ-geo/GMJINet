# ---------------------------------------------------------------------------
# Data locations. Override with environment variables instead of editing code:
#   DL_DATA_ROOT   synthetic datasets / kernel matrices  (default ../Forward_modeling)
#   DL_FIELD_ROOT  field data (Jining survey)            (default ../Fielddata)
# ---------------------------------------------------------------------------
import os as _os

_DATA_ROOT = _os.environ.get('DL_DATA_ROOT', '../Forward_modeling')
_FIELD_ROOT = _os.environ.get('DL_FIELD_ROOT', '../Fielddata')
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
# # 数据编号
# 同源（旧数据集）
num_data_grav = 7000
num_data_mag = 7000
# 半同源（新数据集）
# num_data_grav = 3050
# num_data_mag = 3050

data_num = "{}-{}".format(num_data_grav, num_data_mag)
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

model = MBIOVnet()
# 预优模型路径
# filepath_nn_params = r'./Param_Jining_MBIOVnet_Soft旧数据集45.pth'
filepath_nn_params = r'./Param_Jining_MBIOVnet_Soft新数据集20.pth'
# filepath_nn_params = r'./实测_旧数据集_迁移微调（结构一致_数据拟合_边界平滑）.pth'
# filepath_nn_params = r'./{}合成_新数据集_迁移微调（结构一致_数据拟合_边界平滑）.pth'.format(data_num)

# 读取预优模型
model.load_state_dict(torch.load(filepath_nn_params, map_location='cpu'))

# 关键操作：冻结BN层的统计量更新，强制使用预训练的running_mean/running_var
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
# # 冻结共享编码器（保留任务专属编码器和解码器的可训练性）
# 7000-7000冻结upto8和upto16
# 2900-3800冻结upto8
# 实测冻结
freeze_module(model.task1encoder)
freeze_module(model.task2encoder)
freeze_module(model.shared_encoder)

# freeze_module(model.task1decoder.upto8)
# freeze_module(model.task1decoder.upto16)
# freeze_module(model.task1decoder.upto32)
freeze_module(model.task1decoder.output32)
# 开放物性，取消0-1映射
model.task1decoder.output32.activation = nn.Identity()

# freeze_module(model.task2decoder.upto8)
# freeze_module(model.task2decoder.upto16)
# freeze_module(model.task2decoder.upto32)
freeze_module(model.task2decoder.output32)
# 开放物性，取消0-1映射
model.task2decoder.output32.activation = nn.Identity()

# 检查重力任务优化器的可训练参数数量
trainable_params_t1 = sum(p.numel() for p in model.task1encoder.parameters() if p.requires_grad) + \
                      sum(p.numel() for p in model.task1decoder.parameters() if p.requires_grad)
print(f"重力任务可训练参数数量: {trainable_params_t1}")  # 若为0，则无参数可更新

# 检查磁力任务优化器的可训练参数数量
trainable_params_t2 = sum(p.numel() for p in model.task2encoder.parameters() if p.requires_grad) + \
                      sum(p.numel() for p in model.task2decoder.parameters() if p.requires_grad)
print(f"重力任务可训练参数数量: {trainable_params_t1}")  # 若为0，则无参数可更新

# 工区数据路径
filepath_grav_field = _FIELD_ROOT + r'/data_processed/grav/Jining_Fielddata_grav.mat'
filepath_mag_field = _FIELD_ROOT + r'/data_processed/mag/Jining_Fielddata_RTPmag.mat'
# 合成数据路径
# # 新数据集
# filepath_grav_field = _DATA_ROOT + r'/Generate_data/data56x64_Jining_den0.6mag27(I90_D0,rand32x16x105_diff)/val_part_grav/data{}.mat'.format(num_data_grav)
# filepath_mag_field = _DATA_ROOT + r'/Generate_data/data56x64_Jining_den0.6mag27(I90_D0,rand32x16x105_diff)/val_part_mag/data{}.mat'.format(num_data_mag)
# # 旧数据集
# filepath_grav_field = _DATA_ROOT + r'/Generate_data/data56x64_Jining_den0.6mag27(I90_D0,rand32x16x105_diff,0.75)/val_regrand_grav/data{}.mat'.format(num_data_grav)
# filepath_mag_field = _DATA_ROOT + r'/Generate_data/data56x64_Jining_den0.6mag27(I90_D0,rand32x16x105_diff,0.75)/val_regrand_mag/data{}.mat'.format(num_data_mag)

# 记录训练损失
# filepath_loss = '{}合成_旧数据集_迁移微调（结构一致_数据拟合_边界平滑）.csv'.format(data_num)
# filepath_loss = '{}合成_新数据集_迁移微调（结构一致_数据拟合_边界平滑）.csv'.format(data_num)
filepath_loss = '实测_新数据集_迁移微调（结构一致_数据拟合_边界平滑_开放物性）.csv'
# 微调模型保存路径
# filepath_nn_params_save = r'./{}合成_旧数据集_迁移微调（结构一致_数据拟合_边界平滑）.pth'.format(data_num)
# filepath_nn_params_save = r'./{}合成_新数据集_迁移微调（结构一致_数据拟合_边界平滑）.pth'.format(data_num)
filepath_nn_params_save = r'./实测_新数据集_迁移微调（结构一致_数据拟合_边界平滑_开放物性）.pth'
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
density = 0.6 * 1000
magnetization = 27
density_real = 0.6 * 1000
magnetization_real = 27
ratio_den = density_real / density
ratio_mag = magnetization_real / magnetization

# 迁移学习掩码预测值范围
max_den = 1*1000
min_den = 0*1000
max_mag = -20
min_mag = -30

epochs = 2000
# 同源学习率
# learning_rate = 5e-7 # 修改前1e-2
# 半同源学习率
# learning_rate = 1e-2 # 修改前1e-2
# 重力模块学习率
learning_rate_grav = 1e-6 # 修改前1e-6
# 磁力模块学习率
learning_rate_mag = 1e-6 # 修改前1e-6

lr_weight_decay_step = epochs//5 # 修改前为500
lr_weight_decay = 0.1 # 修改前为0.5
lr_weight_eps = 1e-7 # 修改前1e-7
accum_iters = 4
earlystop_threshold = 1e-6
patience = 800
num_tasks = 2

# 数据拟合停止阈值
threshold_grav = 0.00005 # 修改前为0.0005
threshold_mag = 0.00005
# 模型项（L2、L3、L4）的初始权重和最终权重（冷却法参数）
model_weight_final = 0.1  # 最终小权重（弱化模型约束）
# w1g, w2g, w3g, w4g = 1, 400, 100, 0.8
# w1m, w2m, w3m, w4m = 1, 400, 100, 0.8
# # 初始化模型项权重（同源）N(n*xex)（重磁损失量级平衡因子(梯度贡献因子*任务内损失量级平衡因子)）
# w1g, w2g, w3g, w4g = 1*(2.5*1e0), 1*(2*1e2), 1*(1*1e3), 1*(1*1e1)
# w1m, w2m, w3m, w4m = 1*(2.5*1e0), 1*(2*1e2), 1*(1*1e3), 1*(1*1e2)
# # 初始化模型项权重（半同源）N(n*xex)（重磁损失量级平衡因子(梯度贡献因子*任务内损失量级平衡因子)）
# w1g, w2g, w3g, w4g = 1*(2.5*1e0), 1*(1*1e2), 1*(1*3e3), 1*(1*1e1)
# w1m, w2m, w3m, w4m = 1.5*(2.5*1e0), 1.5*(1*5e1), 1.5*(1*3e3), 1.5*(1*1e1)
# 初始化模型项权重（实测）
w1g, w2g, w3g, w4g = 1*(2.5*1e0) , 1*(1*1e2), 1*(1*3e3), 1*(1*1e1)
w1m, w2m, w3m, w4m = 1.5*(2.5*1e0), 1.5*(1*5e1), 1.5*(1*3e3), 1.5*(1*1e1)

# 读取工区数据
tru_grav = scio.loadmat(filepath_grav_field)
d_grav = tru_grav['A']
d_grav = np.nan_to_num(d_grav)
d_grav = d_grav.reshape((1,1,yobs,xobs))

tru_mag = scio.loadmat(filepath_mag_field)
d_mag = tru_mag['Tp']
d_mag = np.nan_to_num(d_mag)
d_mag = d_mag.reshape((1,1,yobs,xobs))

# # 读取合成数据
# tru_grav = scio.loadmat(filepath_grav_field)
# d_grav = tru_grav['d']
# d_grav = np.nan_to_num(d_grav)
# d_grav = d_grav.reshape((1,1,yobs,xobs))
# m_grav = tru_grav['m']
# m_grav = np.nan_to_num(m_grav)
# m_grav = m_grav.reshape((1,nx,ny,nz),order='F')
# # print(m_grav.max())
# tru_mag = scio.loadmat(filepath_mag_field)
# d_mag = tru_mag['d']
# d_mag = np.nan_to_num(d_mag)
# d_mag = d_mag.reshape((1,1,yobs,xobs))
# m_mag = tru_mag['m']
# m_mag = np.nan_to_num(m_mag)
# m_mag = m_mag.reshape((1,nx,ny,nz),order='F')
#
# # 合成数据加噪
# random.seed(1)
# d_grav += np.random.normal(0, 0.01 * np.max(d_grav), (1,1,yobs,xobs))
# random.seed(2)
# d_mag += np.random.normal(0, 0.01 * np.max(d_mag), (1,1,yobs,xobs))

# 同源度
# homodegree = DiceLoss_re(torch.tensor(m_grav).cuda(), torch.tensor(m_mag).cuda())
# print(homodegree)
homodegree = 0.9

# 全局标准化参数mean, std
# 新数据集——————————————————————————————————————————————————
tra_grav_mean=1.665413471185318
tra_grav_std=2.783672038673866
tra_mag_mean=158.1829826136455
tra_mag_std=1148.8807410102875
#——————————————————————————————————————————————————————————
# d_grav_n = Zscore_Normalization_Val(d_grav,1.6768090135306397, 2.595265692150001)
# d_mag_n = Zscore_Normalization_Val(d_mag,mean=158.0628620998825, std=1009.1289833231449)
# d_grav_n = Zscore_Normalization_Val(d_grav,mean=1.676802392630962, std=2.5952675975142347)
# d_mag_n = Zscore_Normalization_Val(d_mag,mean=117.08320521866449, std=1009.1278546694313)
d_grav_n = Zscore_Normalization_Val(d_grav,mean=tra_grav_mean, std=tra_grav_std)
d_mag_n = Zscore_Normalization_Val(d_mag,mean=tra_mag_mean, std=tra_mag_std)
# d转为张量
d_grav_n = torch.tensor(d_grav_n, dtype=torch.float32)
d_mag_n = torch.tensor(d_mag_n, dtype=torch.float32)



optimizer_t1 = torch.optim.Adam([{'params': model.task1encoder.parameters(), 'lr': learning_rate_grav, 'eps': lr_weight_eps},
                                 {'params': model.task1decoder.parameters(), 'lr': learning_rate_grav,
                                  'eps': lr_weight_eps}])
optimizer_t2 = torch.optim.Adam([{'params': model.task2encoder.parameters(), 'lr': learning_rate_mag, 'eps': lr_weight_eps},
                                 {'params': model.task2decoder.parameters(), 'lr': learning_rate_mag,
                                  'eps': lr_weight_eps}])
optimizer_share = torch.optim.Adam(
    [{'params': model.shared_encoder.parameters(), 'lr': learning_rate_grav, 'eps': lr_weight_eps}])


scheduler_t1 = torch.optim.lr_scheduler.StepLR(optimizer_t1, step_size=lr_weight_decay_step, gamma=lr_weight_decay)
scheduler_t2 = torch.optim.lr_scheduler.StepLR(optimizer_t2, step_size=lr_weight_decay_step, gamma=lr_weight_decay)
scheduler_shared = torch.optim.lr_scheduler.StepLR(optimizer_share, step_size=lr_weight_decay_step,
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

loss_file = pd.DataFrame(
    columns=['epoch', 'Pre Struct Consistency',
             'Grav Data Loss', 'Mag Data Loss', 'Grav Smooth Loss', 'Mag Smooth Loss'])
loss_file.to_csv(filepath_loss, index=False)

# 获得预优网络的反演结果，用于启动迁移训练
# # 迁移前先预测一次
model = model.cuda()
model.eval()
with torch.no_grad():
    pre_m_grav, pre_m_mag = model(d_grav_n.cuda(), d_mag_n.cuda())
    pre_m_grav_bef, pre_m_mag_bef = pre_m_grav, pre_m_mag

# # 迁移训练
# 必须在CPU上先完成初始化参数加载和层冻结，在把网络放到GPU上！！！！！
model = model.cuda()
model.train()
# 重新检查并锁定BN层状态（关键步骤）
for m in model.modules():
    if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d, nn.BatchNorm1d)):
        m.training = False  # 强制BN层保持eval模式
# 验证BN层状态（可选）
for m in model.modules():
    if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d)):
        print(f"BN层training属性: {m.training}")  # 应输出False（冻结成功）
print(f"模型整体training属性: {model.training}")  # 应输出True（已开启train模式）
early_stop = EarlyStop(patience=patience, threshold=earlystop_threshold)
stt = time.time()

for epoch in range(epochs):
    # # 重磁输入均不为0
    # 预测模型(1,1,56,64,24)
    pre_m_grav, pre_m_mag = model(d_grav_n.cuda(), d_mag_n.cuda())
    # ————————————————————————————————————————————————————————————————————————————————————边界平滑损失————————————————————————————————————————————————————————————————————————————————————
    loss_smooth_grav = body_smooth_loss(pre_m_grav[0, 0])
    loss_smooth_mag = body_smooth_loss(pre_m_mag[0, 0])
    # ————————————————————————————————————————————————————————————————————————————————————结构一致性损失————————————————————————————————————————————————————————————————————————————————————
    # 预测模型的结构一致性
    # pre_struct_consistency = Dice_re(pre_m_grav, pre_m_mag)
    # loss_structural = abs(1 - pre_struct_consistency)

    loss_structural = MSE(pre_m_grav, pre_m_mag)
    # ————————————————————————————————————————————————————————————————————————————————————深度加权损失————————————————————————————————————————————————————————————————————————————————————
    # # 李耀国版本
    # 生成深度坐标（z从1到24，1=最浅层，24=最深层）
    # 先做(24,) → (1,1,24)，再扩展到(56,64,24)，完全匹配模型输出维度
    z_depths = torch.arange(start=1, end=nz + 1, dtype=torch.float32)  # 形状：(24,)
    z_depths = z_depths.view(1, 1, nz)  # 调整为(1,1,24)，为X/Y扩展做准备
    # 深度加权函数：
    W_grav = 1/((z_depths) ** (2 / 2))  # 重力：1/(z+z0)^2衰减，指数=2/2
    W_mag = 1/((z_depths) ** (3 / 2))  # 磁力：1/(z+z0)^3衰减，指数=3/2
    W_grav = W_grav.expand(nx, ny, -1)  # 扩展到(56,64,24)，与模型输出m完全对齐
    W_mag = W_mag.expand(nx, ny, -1)  # 扩展到(56,64,24)，与模型输出m完全对齐
    # 直接逐网格加权（W与m同形状=(56,64,24)，无需batch广播）
    wm_grav = pre_m_grav[0, 0] * W_grav.cuda()
    wm_mag = pre_m_mag[0, 0] * W_mag.cuda()
    # L2范数计算模型项
    loss_depth_grav = torch.sum(torch.pow(wm_grav, 2))  # 加权平方和，直接作为惩罚项
    loss_depth_mag = torch.sum(torch.pow(wm_mag, 2))
    # ————————————————————————————————————————————————————————————————————————————————————数据拟合项损失————————————————————————————————————————————————————————————————————————————————————
    # 正演计算新数据
    # 重塑pre_m_grav和pre_m_mag为列向量（Fortran风格）
    # 使用transpose和reshape组合模拟Fortran风格
    total_voxels = 56 * 64 * 24  # 总体素数
    pre_m_grav = pre_m_grav[0,0]
    pre_m_mag = pre_m_mag[0,0]
    # 模拟Fortran风格的重塑
    def fortran_reshape(x):
        # 重新排列维度以模拟Fortran风格的重塑
        x = x.permute(2, 1, 0)  # 调整为 (24,64,56)
        x = x.reshape(total_voxels, 1)  # 重塑为列向量
        return x

    pre_m_grav = pre_m_grav * density * ratio_den   # 截断重力反演结果 torch.clamp(x, min=self.min_rho, max=self.max_rho)
    pre_m_mag = pre_m_mag * (-magnetization) * ratio_mag  # 截断磁力反演结果

    # pre_m_grav = pre_m_grav   # 截断重力反演结果 torch.clamp(x, min=self.min_rho, max=self.max_rho)
    # pre_m_mag = pre_m_mag  # 截断磁力反演结果

    pre_m_grav_flat = fortran_reshape(pre_m_grav)
    pre_m_mag_flat = fortran_reshape(pre_m_mag)

    # 执行矩阵乘法（使用batch矩阵乘法）
    pre_d_grav_flat = torch.matmul(G_grav_tensor, pre_m_grav_flat.double())
    pre_d_mag_flat = torch.matmul(G_mag_tensor, pre_m_mag_flat.double())

    # 重塑回原始形状
    pre_d_grav = pre_d_grav_flat.reshape(1, 1, yobs, xobs)
    pre_d_mag = pre_d_mag_flat.reshape(1, 1, yobs, xobs)

    # 2.4 标准化（用PyTorch操作替代NumPy）
    # 全局标准化参数（保持与原代码一致）
    pre_d_grav_n = (pre_d_grav - tra_grav_mean) / tra_grav_std
    pre_d_mag_n = (pre_d_mag - tra_mag_mean) / tra_mag_std

    # 确保观测数据在GPU上，且为float32
    d_grav_n_cuda = d_grav_n[0,0].cuda().float()  # 形状：(64,56)
    d_mag_n_cuda = d_mag_n[0,0].cuda().float()

    # 数据拟合项损失（使用PyTorch操作，确保梯度连接）
    loss_data_grav = RMSE(pre_d_grav_n, d_grav_n_cuda)
    loss_data_mag = RMSE(pre_d_mag_n, d_mag_n_cuda)
    # ————————————————————————————————————————————————————————————————————————————————————多物性目标损失————————————————————————————————————————————————————————————————————————————————————
    # loss_phypro_den = 1 / (1e-8 + torch.sum(pre_m_grav.eq(800))) + 1 / (1e-8 + torch.sum(pre_m_grav.eq(600))) + 1 / (1e-8 + torch.sum(pre_m_grav.eq(400)))
    # loss_phypro_mag = 1 / (1e-8 + torch.sum(pre_m_mag.eq(39))) + 1 / (1e-8 + torch.sum(pre_m_mag.eq(27))) + 1 / (1e-8 + torch.sum(pre_m_mag.eq(16)))
    # loss_phypro_den = 1000000 / (1e-8 + torch.sum(pre_m_grav.eq(800)))
    # loss_phypro_mag = 1000000 / (1e-8 + torch.sum(pre_m_mag.eq(39)))

    # ————————————————————————————————————————————————————————————————————————————————————损失函数————————————————————————————————————————————————————————————————————————————————————
    # 2. 冷却法调整模型项权重（线性衰减）
    #    公式：当前权重 = 初始值 - (初始值-最终值) * (当前迭代/总迭代)
    # --------------------------
    # 衰减因子：0→1（随迭代从0增加到1）
    decay_factor = (epoch / epochs) ** 1
    # 模型项权重从初始值线性衰减到最终值
    w2g = w2g - (w2g - model_weight_final) * decay_factor
    w3g = w3g - (w3g - model_weight_final) * decay_factor
    w4g = w4g - (w4g - model_weight_final) * decay_factor
    w2m = w2m - (w2m - model_weight_final) * decay_factor
    w3m = w3m - (w3m - model_weight_final) * decay_factor
    w4m = w4m - (w4m - model_weight_final) * decay_factor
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
    model.zero_grad()
    # 任务2误差loss2反向传播并保存梯度
    loss_mag.backward(retain_graph=True)
    for param in model.parameters():
        if param.grad is not None:
            grad_task2[param] += param.grad.detach().clone()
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
        # # 打印激活层的类型
        # print("激活层类型：", type(model.task2decoder.output32.activation))
        # # 打印激活层的详细信息（可选）
        # print("激活层详情：", model.task2decoder.output32.activation)
        print(
            f"Epoch {epoch}, 预测结构相似度损失: {loss_structural.item():.4f},\n"
            f"  重力Ed: {loss_data_grav.item():.4f}, 磁力Ed: {loss_data_mag.item():.4f},\n"
            f"  重力平滑: {loss_smooth_grav.item():.4f}, 磁力平滑: {loss_smooth_mag.item():.4f},\n"
            f"  重力加权: {loss_depth_grav.item():.4f}, 磁力加权: {loss_depth_mag.item():.4f},\n"
            f"  重力max: {torch.max(pre_m_grav).item():.4f}, 磁力max: {torch.max(torch.abs(pre_m_mag)).item():.4f},\n")

        datalist = [epoch, loss_structural.item(),
                    loss_data_grav.item(), loss_data_mag.item(), loss_smooth_grav.item(), loss_smooth_mag.item()]
        data = pd.DataFrame([datalist])
        data.to_csv(filepath_loss, mode='a', header=False, index=False)

    torch.save(model.state_dict(), filepath_nn_params_save)

    if loss_data_grav <= threshold_grav and loss_data_mag <= threshold_mag:
        torch.save(model.state_dict(), filepath_nn_params_save)
        print("数据拟合，训练结束于epoch{}!".format(epoch + 1))
        break
    elif epoch == epochs - 1:
        torch.save(model.state_dict(), filepath_nn_params_save)
        print("数据未拟合，训练结束于epoch{}!".format(epoch + 1))
        break
edt = time.time()
print('训练时间{}s'.format(edt - stt))