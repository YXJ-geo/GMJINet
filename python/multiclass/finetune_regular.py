

import os as _os

_DATA_ROOT = _os.environ.get('DL_DATA_ROOT', '../Forward_modeling')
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

seed = 42

random.seed(seed)

np.random.seed(seed)

torch.manual_seed(seed)

if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)

cudnn.benchmark = False
cudnn.deterministic = True

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
mpl.use(_os.environ.get('MPLBACKEND', 'Agg'))

filepath_nn_params = _WEIGHTS + r'/pretrained_mbiovnet_ep80.pth'

filepath_nn_params_save = r'./finetuned_synthetic_newcenter.pth'

filepath_kernel_grav = _DATA_ROOT + r'/Generate_kernelmatrix/G56x64x24_grav_Jining.mat'
filepath_kernel_mag = _DATA_ROOT + r'/Generate_kernelmatrix/G56x64x24_deltaT_I90_D0_Jining.mat'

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

density_list = [0.4, 0.5, 0.6, 0.7, 0.8]
magnetization_list = [16, 21, 27, 33, 39]

density_list = [0.45, 0.45, 0.45, 0.45, 0.45]
magnetization_list = [30, 30, 30, 30, 30]

density_list1 = [0.45, 0.45, 0.45, 0.45, 0.45]
magnetization_list1 = [30, 30, 30, 30, 30]

density_list = [0.4, 0.45, 0.6, 0.7, 0.8]
magnetization_list = [10, 30, 27, 21, 39]

density_list1 = [0.4, 0.45, 0.6, 0.7, 0.8]
magnetization_list1 = [10, 30, 27, 21, 39]

density_list = [0.3, 0.45, 0.6, 0.7, 0.8]
magnetization_list = [13, 30, 27, 21, 39]

density_list1 = [0.3, 0.45, 0.6, 0.7, 0.8]
magnetization_list1 = [13, 30, 27, 21, 39]

density_list = [0.3, 0.45, 0.6, 0.7, 0.8]
magnetization_list = [13, 21, 30, 21, 39]

density_list1 = [0.3, 0.45, 0.6, 0.7, 0.8]
magnetization_list1 = [13, 21, 30, 21, 39]

density_list = [0.35, 0.45, 0.55, 0.65, 0.75]
magnetization_list = [13, 18, 24, 30, 36]

density_list1 = [0.35, 0.45, 0.55, 0.65, 0.75]
magnetization_list1 = [13, 18, 24, 30, 36]

w_grav = 0.3e3
w_mag = 8

NUM_CLASSES_GRAV = len(density_list)
NUM_CLASSES_MAG = len(magnetization_list)

learning_rate_grav = 1e-5

learning_rate_mag = 1e-5

learning_rate = 1e-9

epochs = 2000
lr_weight_decay_step = epochs//2
lr_weight_decay = 0.5
lr_weight_eps = 1e-7
accum_iters = 4
earlystop_threshold = 1e-4
patience = epochs
num_tasks = 2
weight_decay = 0

threshold_grav = 0.00005
threshold_mag = 0.00005

model_weight_final = 0.1

w1g, w2g, w3g, w4g = 1, 1, 1, 1e-2
w1m, w2m, w3m, w4m = 1, 1e2, 1e2, 1e1

w1g, w2g, w3g, w4g = 1, 25, 1, 1e-2
w1m, w2m, w3m, w4m = 1, 25e2, 1e2, 1e1

model = MBIOVnet(nla="none", num_classes_grav=NUM_CLASSES_GRAV, num_classes_mag=NUM_CLASSES_MAG)
model.load_state_dict(torch.load(filepath_nn_params, map_location='cpu'))

for m in model.modules():
    if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d, nn.BatchNorm1d)):

        m.eval()
        m.training = False

        m.weight.requires_grad = True
        m.bias.requires_grad = True

def freeze_module(module):
    for param in module.parameters():
        param.requires_grad = False

    for child in module.children():
        freeze_module(child)

def freeze_conv1_channels(module, freeze_channel_indices, out_channels):

    for idx in freeze_channel_indices:
        if idx < 0 or idx >= out_channels:
            raise ValueError(f"Output channel {idx} out of range (0-{out_channels - 1})")

    for conv_layer in [module.conv1]:

        weight = conv_layer.weight

        for chan_idx in freeze_channel_indices:
            weight.data[chan_idx].requires_grad = False

        if conv_layer.bias is not None:
            bias = conv_layer.bias
            for chan_idx in freeze_channel_indices:
                bias.data[chan_idx].requires_grad = False

    bn_weight = module.bn.weight
    bn_bias = module.bn.bias
    for chan_idx in freeze_channel_indices:
        bn_weight.data[chan_idx].requires_grad = False
        bn_bias.data[chan_idx].requires_grad = False

def init_specific_channels(module, init_channel_indices, out_channels, init_type="constant", init_kwargs=None):
    init_kwargs = init_kwargs or {}
    for idx in init_channel_indices:
        if idx < 0 or idx >= out_channels:
            raise ValueError(f"Output channel {idx} out of range (0-{out_channels - 1})")

    def _init_tensor(tensor, indices, type_, kwargs):
        if type_ == "constant":
            tensor[indices] = kwargs.get("val", 0.0)
        elif type_ == "normal":
            tensor[indices] = torch.normal(kwargs.get("mean", 0), kwargs.get("std", 0.01), size=tensor[indices].shape)
        elif type_ == "uniform":
            tensor[indices] = torch.uniform(kwargs.get("low", 0), kwargs.get("high", 1), size=tensor[indices].shape)
        return tensor

    for conv_layer in [module.conv0, module.conv1]:
        conv_layer.weight.data = _init_tensor(conv_layer.weight.data, init_channel_indices, init_type, init_kwargs)
        if conv_layer.bias is not None:
            conv_layer.bias.data = _init_tensor(conv_layer.bias.data, init_channel_indices, init_type, init_kwargs)

    module.bn.weight.data = _init_tensor(module.bn.weight.data, init_channel_indices, init_type, init_kwargs)
    module.bn.bias.data = _init_tensor(module.bn.bias.data, init_channel_indices, init_type, init_kwargs)

freeze_module(model.task1encoder)
freeze_module(model.task2encoder)
freeze_module(model.shared_encoder)

freeze_module(model.task1decoder.upto8)
freeze_module(model.task1decoder.upto16)
freeze_module(model.task1decoder.upto32)
freeze_module(model.task1decoder.prop_shape_attn)
freeze_module(model.task1decoder.output32.conv0)

freeze_module(model.task2decoder.upto8)
freeze_module(model.task2decoder.upto16)
freeze_module(model.task2decoder.upto32)
freeze_module(model.task2decoder.prop_shape_attn)
freeze_module(model.task2decoder.output32.conv0)

trainable_params_t1 = sum(p.numel() for p in model.task1encoder.parameters() if p.requires_grad) +\
                      sum(p.numel() for p in model.task1decoder.parameters() if p.requires_grad)
print(f"Trainable parameters, gravity task: {trainable_params_t1}")

trainable_params_t2 = sum(p.numel() for p in model.task2encoder.parameters() if p.requires_grad) +\
                      sum(p.numel() for p in model.task2decoder.parameters() if p.requires_grad)
print(f"Trainable parameters, magnetic task: {trainable_params_t2}")

trainable_params_share = sum(p.numel() for p in model.shared_encoder.parameters() if p.requires_grad)
print(f"Trainable parameters, fusion module: {trainable_params_share}")

mspace = (56, 64, 24)
def add_model(m, mspace, size, loc, value=1):
    nx, ny, nz = mspace
    sx, sy, sz = size
    x0, y0, z0 = loc
    L, W, H = np.indices((nx, ny, nz))

    cube = (L >= x0) & (L < x0 + sx) &\
           (W >= y0) & (W < y0 + sy) &\
           (H >= z0) & (H < z0 + sz)

    m[cube] = value
    return m

val1g = density_list[0]
val2g = density_list[1]
val3g = density_list[2]
val4g = density_list[3]
val5g = density_list[4]

m = np.zeros(mspace, dtype=np.float32)

m = add_model(m, mspace, size=(18, 6, 6), loc=(5, 46, 13), value=val3g)

m = add_model(m, mspace, size=(6, 6, 6), loc=(5, 7, 3), value=val4g)

m = add_model(m, mspace, size=(6, 12, 3), loc=(21, 28, 15), value=val2g)
m = add_model(m, mspace, size=(6, 12, 3), loc=(24, 28, 12), value=val2g)
m = add_model(m, mspace, size=(6, 12, 3), loc=(27, 28, 9), value=val2g)
m = add_model(m, mspace, size=(6, 12, 3), loc=(31, 28, 6), value=val2g)

x0, y0, z0 = 45, 18, 3
step, step2, deep = 3, 15, 3

m = add_model(m, mspace, size=(8, 18, 3), loc=(x0, y0 - step - 6 - 3, z0), value=val1g)

m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0 + 2 * step + step2, z0 + 2 * deep), value=val5g)
m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0 + 3 * step + step2, z0 + deep), value=val5g)
m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0 + 4 * step + step2, z0), value=val5g)
m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0 + 1 * step + step2, z0 + 3 * deep), value=val5g)

m_grav = m

val1g = magnetization_list[0]
val2g = magnetization_list[1]
val3g = magnetization_list[2]
val4g = magnetization_list[3]
val5g = magnetization_list[4]

m = np.zeros(mspace, dtype=np.float32)

m = add_model(m, mspace, size=(6, 6, 6), loc=(5, 46, 5), value=val3g)

m = add_model(m, mspace, size=(18, 6, 6), loc=(5, 7, 13), value=val4g)

m = add_model(m, mspace, size=(6, 12, 3), loc=(21, 28, 15), value=val2g)
m = add_model(m, mspace, size=(6, 12, 3), loc=(24, 28, 12), value=val2g)
m = add_model(m, mspace, size=(6, 12, 3), loc=(27, 28, 9), value=val2g)
m = add_model(m, mspace, size=(6, 12, 3), loc=(31, 28, 6), value=val2g)

x0, y0, z0 = 45, 18, 3
step, step2, deep = 3, 15, 3

m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0, z0), value=val5g)
m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0 + step, z0 + deep), value=val5g)
m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0 + 2 * step, z0 + 2 * deep), value=val5g)

m = add_model(m, mspace, size=(18, 6, 3), loc=(x0 - 10, y0 + 4 * step + step2, z0), value=val1g)

m_mag = m

m_grav = np.nan_to_num(m_grav)
m_grav = m_grav.reshape((nx,ny,nz),order='F')
m_mag = np.nan_to_num(m_mag)
m_mag = m_mag.reshape((nx,ny,nz),order='F')

m_grav_re = m_grav.reshape((56 * 64 * 24, 1), order='F')
m_mag_re = m_mag.reshape((56 * 64 * 24, 1), order='F')
d_grav = np.mat(G_grav) * np.mat(m_grav_re) * 1000
d_mag = np.mat(G_mag) * np.mat(-m_mag_re)
d_grav = d_grav.A.reshape((1,1,yobs,xobs))
d_mag = d_mag.A.reshape((1,1,yobs,xobs))

random.seed(1)
d_grav += np.random.normal(0, 0.01 * np.max(d_grav), (1,1,yobs,xobs))
random.seed(2)
d_mag += np.random.normal(0, 0.01 * np.max(d_mag), (1,1,yobs,xobs))

tra_d_grav_mean=2.947265625
tra_d_grav_std=3.919921875
tra_d_mag_mean=307.0
tra_d_mag_std=1201.0

d_grav_n = Zscore_Normalization_Val(d_grav,mean=tra_d_grav_mean, std=tra_d_grav_std)
d_mag_n = Zscore_Normalization_Val(d_mag,mean=tra_d_mag_mean, std=tra_d_mag_std)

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

grad_grav = {}
for param in model.parameters():
    grad_grav[param] = torch.zeros_like(param, device='cuda')

grad_task2 = {}
for param in model.parameters():
    grad_task2[param] = torch.zeros_like(param, device='cuda')

grad_share = {}
for param in model.parameters():
    grad_share[param] = torch.zeros_like(param, device='cuda')

model = model.cuda()
model.train()

for m in model.modules():
    if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d, nn.BatchNorm1d)):

        m.eval()
        m.training = False

        m.weight.requires_grad = True
        m.bias.requires_grad = True

for m in model.modules():
    if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d)):
        print(f"BatchNorm training flag: {m.training}")
print(f"Model training flag: {model.training}")
early_stop = EarlyStop(patience=patience, threshold=earlystop_threshold)

stt = time.time()
for epoch in range(epochs):

    pre_m_grav, pre_m_mag = model(d_grav_n.cuda(), d_mag_n.cuda())
    pre_m_grav, pre_m_mag = torch.sigmoid(pre_m_grav), torch.sigmoid(pre_m_mag)

    loss_smooth_grav = 0.0
    for c in range(NUM_CLASSES_GRAV):
        loss_smooth_grav += body_smooth_loss(pre_m_grav[0, c])
    loss_smooth_grav /= NUM_CLASSES_GRAV

    loss_smooth_mag = 0.0
    for c in range(NUM_CLASSES_MAG):
        loss_smooth_mag += body_smooth_loss(pre_m_mag[0, c])
    loss_smooth_mag /= NUM_CLASSES_MAG

    z_depths = torch.arange(start=1, end=nz + 1, dtype=torch.float32)
    z_depths = z_depths.view(1, 1, nz)

    W_grav = 1 / ((z_depths) ** (2 / 2))
    W_mag = 1 / ((z_depths) ** (3 / 2))
    W_grav = W_grav.expand(nx, ny, -1)
    W_mag = W_mag.expand(nx, ny, -1)

    wm_grav_list = []
    for c in range(NUM_CLASSES_GRAV):

        single_channel_grav = pre_m_grav[0, c]

        wm_single_grav = single_channel_grav * W_grav.cuda()
        wm_grav_list.append(wm_single_grav)

    wm_grav = torch.stack(wm_grav_list, dim=0).sum(dim=0)

    wm_mag_list = []
    for c in range(NUM_CLASSES_MAG):
        single_channel_mag = pre_m_mag[0, c]
        wm_single_mag = single_channel_mag * W_mag.cuda()
        wm_mag_list.append(wm_single_mag)
    wm_mag = torch.stack(wm_mag_list, dim=0).sum(dim=0)

    loss_depth_grav = torch.sum(torch.pow(wm_grav, 2))
    loss_depth_mag = torch.sum(torch.pow(wm_mag, 2))

    pre_m_grav = preds_to_property_max_prob(pre_m_grav, density_list1,prob_threshold=0) * 1000
    pre_m_mag = preds_to_property_max_prob(pre_m_mag, magnetization_list1,prob_threshold=0)

    total_voxels = 56 * 64 * 24

    def fortran_reshape(x):

        x = x.permute(2, 1, 0)
        x = x.reshape(total_voxels, 1)
        return x
    pre_m_grav_flat = fortran_reshape(pre_m_grav)
    pre_m_mag_flat = fortran_reshape(pre_m_mag)

    pre_d_grav_flat = torch.matmul(G_grav_tensor, pre_m_grav_flat.double())
    pre_d_mag_flat = torch.matmul(G_mag_tensor, -pre_m_mag_flat.double())

    pre_d_grav = pre_d_grav_flat.reshape(1, 1, yobs, xobs)
    pre_d_mag = pre_d_mag_flat.reshape(1, 1, yobs, xobs)

    pre_d_grav_n = (pre_d_grav - tra_d_grav_mean.cuda()) / tra_d_grav_std.cuda()
    pre_d_mag_n = (pre_d_mag - tra_d_mag_mean.cuda()) / tra_d_mag_std.cuda()

    d_grav_n = d_grav_n.cuda().float()
    d_mag_n = d_mag_n.cuda().float()
    d_grav = d_grav.cuda().float()
    d_mag = d_mag.cuda().float()

    loss_data_grav = RMSE_train(pre_d_grav[0,0], d_grav[0,0])
    loss_data_mag = RMSE_train(pre_d_mag[0,0], d_mag[0,0])

    T_grav = 10
    T_mag = T_grav * (pre_m_grav.max() - pre_m_grav.min()) / (pre_m_mag.max() - pre_m_mag.min())

    pre_m_grav_soft_mask = torch.sigmoid((pre_m_grav - w_grav) * T_grav-5)
    pre_m_mag_soft_mask = torch.sigmoid((pre_m_mag - w_mag) * T_mag-5)

    pre_m_grav_th = pre_m_grav * pre_m_grav_soft_mask
    pre_m_mag_th = pre_m_mag * pre_m_mag_soft_mask

    pred1_flat = pre_m_grav_soft_mask.flatten()
    pred2_flat = pre_m_mag_soft_mask.flatten()
    intersection = torch.sum(pred1_flat * pred2_flat)
    union = torch.sum(pred1_flat) + torch.sum(pred2_flat)
    pre_struct_consistency = (2.0 * intersection + 1e-6) / (union + 1e-6)
    loss_structural = 1.0 - pre_struct_consistency

    decay_factor = (epoch / epochs) ** 1

    w2g = w2g - (w2g - model_weight_final) * decay_factor

    w2m = w2m - (w2m - model_weight_final) * decay_factor

    loss_grav = w1g * loss_data_grav + w2g * loss_structural + w3g * loss_smooth_grav + w4g * loss_depth_grav

    loss_mag = w1m * loss_data_mag + w2m * loss_structural + w3m * loss_smooth_mag + w4m * loss_depth_mag

    loss_share = 0.5 * (loss_grav + loss_mag)

    loss_grav.backward(retain_graph=True)
    for param in model.parameters():
        if param.grad is not None:
            grad_grav[param] += param.grad.detach().clone()

    grav_grad_norm = 0.0
    for param in model.task1decoder.parameters():
        if param.grad is not None:
            grav_grad_norm += param.grad.norm().item() ** 2
    grav_grad_norm = np.sqrt(grav_grad_norm)
    model.zero_grad()

    loss_mag.backward(retain_graph=True)
    for param in model.parameters():
        if param.grad is not None:
            grad_task2[param] += param.grad.detach().clone()
    mag_grad_norm = 0.0
    for param in model.task2decoder.parameters():
        if param.grad is not None:
            mag_grad_norm += param.grad.norm().item() ** 2
    mag_grad_norm = np.sqrt(mag_grad_norm)

    model.zero_grad()

    loss_share.backward(retain_graph=True)
    for param in model.parameters():
        if param.grad is not None:
            grad_share[param] += param.grad.detach().clone()
    model.zero_grad()

    for param in model.parameters():
        param.grad = grad_grav[param]
    optimizer_t1.step()
    model.zero_grad()

    for param in model.parameters():
        param.grad = grad_task2[param]
    optimizer_t2.step()
    model.zero_grad()

    for param in model.parameters():
        param.grad = grad_share[param]
    optimizer_share.step()
    model.zero_grad()

    scheduler_t1.step()
    scheduler_t2.step()
    scheduler_shared.step()

    if epoch % 10 == 0:
        print(
            f"Epoch {epoch}, structural-consistency loss: {loss_structural.item():.4f},\n"
            f"  Gravity Ed: {loss_data_grav.item():.4f}, Magnetic Ed: {loss_data_mag.item():.4f},\n"
            f"  Gravity smooth: {loss_smooth_grav.item():.4f}, Magnetic smooth: {loss_smooth_mag.item():.4f},\n"
            f"  Gravity depth weight: {loss_depth_grav.item():.4f}, Magnetic depth weight: {loss_depth_mag.item():.4f},\n"
            f"  gravity decoder grad norm: {grav_grad_norm:.4f}, magnetic decoder grad norm: {mag_grad_norm:.4f}")

    torch.save(model.state_dict(), filepath_nn_params_save)

edt = time.time()
print('Training time {} s'.format(edt - stt))
