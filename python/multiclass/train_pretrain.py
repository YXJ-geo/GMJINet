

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

from MBIOVnet import *

from MakeDataset import MakeDataset
from Methods import *

import torch

if __name__ == '__main__':
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

    cuda = True if torch.cuda.is_available() else False
    print(torch.cuda.is_available())

    tra_num_cuboid = 40 * 16 * 7
    val_num_cuboid = 40 * 16 * 3
    tra_num_random = 160 * 16 * 7
    val_num_random = 160 * 16 * 3

    batch_size_tra = 16
    batch_size_val = 16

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

    NUM_CLASSES_GRAV = len(density_list)
    NUM_CLASSES_MAG = len(magnetization_list)

    enabled = True

    filepath_tra_grav_cuboid = _DATA_ROOT + r'/Generate_data/data56x64_Jining_multibodyCB/tra_part_grav/data{}.mat'
    filepath_tra_mag_cuboid = _DATA_ROOT + r'/Generate_data/data56x64_Jining_multibodyCB/tra_part_mag/data{}.mat'
    filepath_val_grav_cuboid = _DATA_ROOT + r'/Generate_data/data56x64_Jining_multibodyCB/val_part_grav/data{}.mat'
    filepath_val_mag_cuboid = _DATA_ROOT + r'/Generate_data/data56x64_Jining_multibodyCB/val_part_mag/data{}.mat'

    filepath_tra_grav_RW = _DATA_ROOT + r'/Generate_data/data56x64_Jining_singlebodyRW160/tra_part_grav/data{}.mat'
    filepath_tra_mag_RW = _DATA_ROOT + r'/Generate_data/data56x64_Jining_singlebodyRW160/tra_part_mag/data{}.mat'
    filepath_val_grav_RW = _DATA_ROOT + r'/Generate_data/data56x64_Jining_singlebodyRW160/val_part_grav/data{}.mat'
    filepath_val_mag_RW = _DATA_ROOT + r'/Generate_data/data56x64_Jining_singlebodyRW160/val_part_mag/data{}.mat'

    filepath_nn_params = r'pretrained_mbiovnet_ep'
    filepath_nn_model = r'model_mbiovnet_jining.pth'
    filepath_loss = './mbiovnet_pretrain_nonoise.csv'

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

    print('__Loading Training Data__')
    stt = time.time()
    tra_d_grav = []
    tra_m_grav = []
    tra_d_mag = []
    tra_m_mag = []

    for i in range(tra_num_cuboid):
        data = scio.loadmat(filepath_tra_grav_cuboid.format(i))
        m = data['m']
        d = data['d']
        d = np.nan_to_num(d)
        d = np.reshape(d, (1, xobs, yobs), order='F')
        d = d.T.transpose(2, 0, 1)
        m = np.reshape(m, (nx, ny, nz), order='F')

        m_multiprop_masks = density_value_to_binary_masks(m, NUM_CLASSES_GRAV, density_list)

        tra_d_grav.append(d)

        tra_m_grav.append(m_multiprop_masks)

    for i in range(tra_num_random):
        data = scio.loadmat(filepath_tra_grav_RW.format(i))
        m = data['m']
        d = data['d']
        d = np.nan_to_num(d)
        d = np.reshape(d, (1, xobs, yobs), order='F')
        d = d.T.transpose(2, 0, 1)
        m = np.reshape(m, (nx, ny, nz), order='F')

        m_multiprop_masks = density_value_to_binary_masks(m, NUM_CLASSES_GRAV, density_list)

        tra_d_grav.append(d)

        tra_m_grav.append(m_multiprop_masks)

    for i in range(tra_num_cuboid):
        data = scio.loadmat(filepath_tra_mag_cuboid.format(i))
        m = data['m']
        d = data['d']
        d = np.nan_to_num(d)
        d = np.reshape(d, (1, xobs, yobs), order='F')
        d = d.T.transpose(2, 0, 1)
        m = np.reshape(m, (nx, ny, nz), order='F')

        m_multiprop_masks = mag_value_to_binary_masks(m, NUM_CLASSES_MAG, magnetization_list)

        tra_d_mag.append(d)

        tra_m_mag.append(m_multiprop_masks)

    for i in range(tra_num_random):
        data = scio.loadmat(filepath_tra_mag_RW.format(i))
        m = data['m']
        d = data['d']
        d = np.nan_to_num(d)
        d = np.reshape(d, (1, xobs, yobs), order='F')
        d = d.T.transpose(2, 0, 1)
        m = np.reshape(m, (nx, ny, nz), order='F')

        m_onehot = mag_value_to_binary_masks(m, NUM_CLASSES_MAG, magnetization_list)

        tra_d_mag.append(d)

        tra_m_mag.append(m_onehot)

    edt = time.time()
    print('__Done__{}s'.format(edt - stt))

    print('__Loading Validating Data__')
    stt = time.time()
    val_d_grav = []
    val_m_grav = []
    val_d_mag = []
    val_m_mag = []

    for i in range(val_num_cuboid):
        data = scio.loadmat(filepath_val_grav_cuboid.format(i))
        m = data['m']
        d = data['d']
        d = np.nan_to_num(d)
        d = np.reshape(d, (1, xobs, yobs), order='F')
        d = d.T.transpose(2, 0, 1)
        m = np.reshape(m, (nx, ny, nz), order='F')

        m_multiprop_masks = density_value_to_binary_masks(m, NUM_CLASSES_GRAV, density_list)

        val_d_grav.append(d)

        val_m_grav.append(m_multiprop_masks)

    for i in range(val_num_random):
        data = scio.loadmat(filepath_val_grav_RW.format(i))
        m = data['m']
        d = data['d']
        d = np.nan_to_num(d)
        d = np.reshape(d, (1, xobs, yobs), order='F')
        d = d.T.transpose(2, 0, 1)
        m = np.reshape(m, (nx, ny, nz), order='F')

        m_multiprop_masks = density_value_to_binary_masks(m, NUM_CLASSES_GRAV, density_list)

        val_d_grav.append(d)

        val_m_grav.append(m_multiprop_masks)

    for i in range(val_num_cuboid):
        data = scio.loadmat(filepath_val_mag_cuboid.format(i))
        m = data['m']
        d = data['d']
        d = np.nan_to_num(d)
        d = np.reshape(d, (1, xobs, yobs), order='F')
        d = d.T.transpose(2, 0, 1)
        m = np.reshape(m, (nx, ny, nz), order='F')

        m_multiprop_masks = mag_value_to_binary_masks(m, NUM_CLASSES_MAG, magnetization_list)

        val_d_mag.append(d)

        val_m_mag.append(m_multiprop_masks)

    for i in range(val_num_random):
        data = scio.loadmat(filepath_val_mag_RW.format(i))
        m = data['m']
        d = data['d']
        d = np.nan_to_num(d)
        d = np.reshape(d, (1, xobs, yobs), order='F')
        d = d.T.transpose(2, 0, 1)
        m = np.reshape(m, (nx, ny, nz), order='F')

        m_multiprop_masks = mag_value_to_binary_masks(m, NUM_CLASSES_MAG, magnetization_list)

        val_d_mag.append(d)

        val_m_mag.append(m_multiprop_masks)

    edt = time.time()
    print('__Done__{}s'.format(edt - stt))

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

    print('__Adding Noise__')

    print('__Done__{}s'.format(edt - stt))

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

    print('__Proceeding Data Normalization__')
    stt = time.time()

    tra_d_grav, tra_d_grav_mean, tra_d_grav_std = Zscore_Normalization_Tra_t(tra_d_grav)
    tra_d_mag, tra_d_mag_mean, tra_d_mag_std = Zscore_Normalization_Tra_t(tra_d_mag)

    val_d_grav = Zscore_Normalization_Val_t(val_d_grav, tra_d_grav_mean, tra_d_grav_std)
    val_d_mag = Zscore_Normalization_Val_t(val_d_mag, tra_d_mag_mean, tra_d_mag_std)

    print('tra_d_grav_mean={}, tra_d_grav_std={}'.format(tra_d_grav_mean, tra_d_grav_std))
    print('tra_d_mag_mean={}, tra_d_mag_std={}'.format(tra_d_mag_mean, tra_d_mag_std))

    edt = time.time()
    print('__Done__{}s'.format(edt - stt))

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

    model = MBIOVnet(nla="none", num_classes_grav=NUM_CLASSES_GRAV, num_classes_mag=NUM_CLASSES_MAG)
    model.cuda()

    lossfn = stable_dice_bce_loss

    scaler = GradScaler(enabled=enabled)
    summary(model, input_size=[(1, ny, nx), (1, ny, nx)])
    optimizer_t1 = torch.optim.Adam([{'params': model.task1encoder.parameters(), 'lr': learning_rate, 'eps': lr_weight_eps, 'weight_decay':weight_decay},
                                     {'params': model.task1decoder.parameters(), 'lr': learning_rate, 'eps': lr_weight_eps, 'weight_decay':weight_decay}])
    optimizer_t2 = torch.optim.Adam([{'params': model.task2encoder.parameters(), 'lr': learning_rate, 'eps': lr_weight_eps, 'weight_decay':weight_decay},
                                     {'params': model.task2decoder.parameters(), 'lr': learning_rate, 'eps': lr_weight_eps, 'weight_decay':weight_decay}])
    optimizer_share = torch.optim.Adam([{'params': model.shared_encoder.parameters(), 'lr': learning_rate, 'eps': lr_weight_eps, 'weight_decay':weight_decay}])

    scheduler_t1 = torch.optim.lr_scheduler.StepLR(optimizer_t1, step_size=lr_weight_decay_step, gamma=lr_weight_decay)
    scheduler_t2 = torch.optim.lr_scheduler.StepLR(optimizer_t2, step_size=lr_weight_decay_step, gamma=lr_weight_decay)
    scheduler_shared = torch.optim.lr_scheduler.StepLR(optimizer_share, step_size=lr_weight_decay_step, gamma=lr_weight_decay)

    tra_losses_joint = []
    val_losses_joint = []
    tra_losses_grav = []
    tra_losses_mag = []
    val_losses_grav = []
    val_losses_mag = []

    grad_task1 = {}
    for param in model.parameters():
        grad_task1[param] = torch.zeros_like(param, device='cuda')

    grad_task2 = {}
    for param in model.parameters():
        grad_task2[param] = torch.zeros_like(param, device='cuda')

    grad_share = {}
    for param in model.parameters():
        grad_share[param] = torch.zeros_like(param, device='cuda')

    early_stop = EarlyStop(patience=patience, threshold=earlystop_threshold)

    loss_file = pd.DataFrame(
        columns=['epoch', 'time(s)', 'tra_loss_joint', 'val_loss_joint', 'tra_loss_grav',
                 'tra_loss_mag', 'val_loss_grav', 'val_loss_mag', 'Ed_grav', 'Ed_mag'])
    loss_file.to_csv(filepath_loss, index=False)

    start_time = time.time()
    epoch = 0

    for epoch in range(epochs):
        tra_loader_joint = zip(tra_loader_grav, tra_loader_mag)
        val_loader_joint = zip(val_loader_grav, val_loader_mag)
        iters = 0

        batch_tra_loss_grav = []
        batch_tra_loss_mag = []
        batch_val_loss_grav = []
        batch_val_loss_mag = []
        batch_tra_loss_joint = []
        batch_val_loss_joint = []

        model.train()
        for (tru_d_grav, tru_m_grav), (tru_d_mag, tru_m_mag) in tqdm(tra_loader_joint, desc=f"Tra Epoch {epoch}/{epochs}", total=len(tra_loader_grav)):
            tru_m_grav = tru_m_grav.cuda()
            tru_m_mag = tru_m_mag.cuda()
            tru_d_grav = tru_d_grav.cuda()
            tru_d_mag = tru_d_mag.cuda()

            with torch.amp.autocast(device_type='cuda', enabled=enabled):
                pre_m_grav, pre_m_mag = model(tru_d_grav, tru_d_mag)

                tra_loss_grav = lossfn(pre_m_grav, tru_m_grav)
                tra_loss_mag = lossfn(pre_m_mag, tru_m_mag)

                total_loss_grav = tra_loss_grav
                total_loss_mag = tra_loss_mag
                total_loss_joint = 0.5 * (total_loss_grav + total_loss_mag)

                batch_tra_loss_grav.append(total_loss_grav.data)
                batch_tra_loss_mag.append(total_loss_mag.data)
                batch_tra_loss_joint.append(total_loss_joint.data)

            scaler.scale(total_loss_grav).backward(retain_graph=True)
            for param in model.parameters():
                if param.grad is not None:
                    grad_task1[param] += param.grad.detach().clone()
            model.zero_grad()

            scaler.scale(total_loss_mag).backward(retain_graph=True)
            for param in model.parameters():
                if param.grad is not None:
                    grad_task2[param] += param.grad.detach().clone()
            model.zero_grad()

            scaler.scale(total_loss_joint).backward(retain_graph=True)
            for param in model.parameters():
                if param.grad is not None:
                    grad_share[param] += param.grad.detach().clone()
            model.zero_grad()

            iters += 1
            if iters % accum_iters == 0:

                for param in model.parameters():
                    param.grad = grad_task1[param]
                scaler.step(optimizer_t1)
                scaler.update()
                model.zero_grad()

                for param in model.parameters():
                    param.grad = grad_task2[param]
                scaler.step(optimizer_t2)
                scaler.update()
                model.zero_grad()

                for param in model.parameters():
                    param.grad = grad_share[param]
                scaler.step(optimizer_share)
                scaler.update()
                model.zero_grad()

                for param in model.parameters():
                    grad_task1[param].zero_()
                for param in model.parameters():
                    grad_task2[param].zero_()
                for param in model.parameters():
                    grad_share[param].zero_()

                iters = 0

        model.eval()

        for (tru_d_grav, tru_m_grav), (tru_d_mag, tru_m_mag) in tqdm(val_loader_joint, desc=f"Val Epoch {epoch}/{epochs}", total=len(val_loader_grav)):
            with torch.no_grad() and torch.amp.autocast(device_type='cuda', enabled=enabled):
                pre_m_grav, pre_m_mag = model(tru_d_grav.cuda(), tru_d_mag.cuda())

                val_loss_grav = lossfn(pre_m_grav, tru_m_grav.cuda())
                val_loss_mag = lossfn(pre_m_mag, tru_m_mag.cuda())
                val_loss_joint = 0.5 * (val_loss_grav + val_loss_mag)

                batch_val_loss_grav.append(val_loss_grav.data)
                batch_val_loss_mag.append(val_loss_mag.data)
                batch_val_loss_joint.append(val_loss_joint.data)

        scheduler_t1.step()
        scheduler_t2.step()
        scheduler_shared.step()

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

        def to_scalar(x):
            if isinstance(x, torch.Tensor):
                return x.detach().cpu().item()
            return float(x)

        epoch_num = epoch + 1

        if (epoch + 1) % 1 == 0:
            torch.save(model.state_dict(), filepath_nn_params + '{}.pth'.format(epoch + 1))
        else:
            torch.save(model.state_dict(), filepath_nn_params)

release_gpu_memory()
