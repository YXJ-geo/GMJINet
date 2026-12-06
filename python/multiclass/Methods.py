import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gc
import random
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.pyplot import xticks, tick_params
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.colors as colors
from matplotlib.colors import Normalize
from matplotlib.colors import ListedColormap

mpl.use(os.environ.get('MPLBACKEND', 'Agg'))


l = 300
nx = 56
ny = 64
nz = 24
pad = 3


# Synthesize cuboid (CB) models
def synthesize_gm_model_CB(
        density_list,
        magnetization_list,
        block_size=(7,7,7),
        random_seed=42,
        Xbound=None,
        Ybound=None,
        Zbound=None,
        gap = 1
):

    Xbound = Xbound if Xbound is not None else [5, 51]
    Ybound = Ybound if Ybound is not None else [5, 59]
    Zbound = Zbound if Zbound is not None else [0, 24]


    random.seed(random_seed)
    np.random.seed(random_seed)


    x_size, y_size, z_size = 56, 64, 24
    density_model = np.zeros((x_size, y_size, z_size), dtype=np.float32)
    magnetization_model = np.zeros((x_size, y_size, z_size), dtype=np.float32)


    nx, ny, nz = block_size

    x_start, x_end = Xbound
    y_start, y_end = Ybound
    z_start, z_end = Zbound


    assert len(density_list) >= 5, "density_list needs at least 5 values to give 5 distinct classes"
    assert len(magnetization_list) >= 5, "magnetization_list needs at least 5 values to give 5 distinct classes"


    z_upper_s = z_start
    z_upper_e = z_start + nz

    z_lower_s = z_end - nz
    z_lower_e = z_end

    min_z_gap = z_lower_s - z_upper_e
    assert min_z_gap >= gap, f"Z spacing too small: require >= {gap}, got {min_z_gap}; bodies may overlap"

    assert z_upper_e <= z_size, f"Upper bound out of range: {z_upper_e} exceeds Z size {z_size}"
    assert z_lower_s >= 0, f"Lower bound out of range: start {z_lower_s} < 0"

    assert (x_end - x_start) >= nx, f"X bounds too small: need >= {nx} cells for the smallest body"
    assert (y_end - y_start) >= ny, f"Y bounds too small: need >= {ny} cells for the smallest body"


    density_5 = sorted(random.sample(density_list, 5))
    magnetization_5 = sorted(random.sample(magnetization_list, 5))

    density_mid = density_5[2]
    magnetization_mid = magnetization_5[2]


    block_list = []

    corner_xy_starts = [
        (x_start, y_start),
        (x_start, y_end - ny),
        (x_end - nx, y_start),
        (x_end - nx, y_end - ny)
    ]

    for idx in range(4):
        x_s, y_s = corner_xy_starts[idx]
        x_e = x_s + nx
        y_e = y_s + ny

        block_list.append({
            "id": idx,
            "type": "corner",
            "x_range": (x_s, x_e),
            "y_range": (y_s, y_e),
            "z_upper": (z_upper_s, z_upper_e),
            "z_lower": (z_lower_s, z_lower_e),
            "is_density_upper": random.choice([True, False])
        })


    center_z_s = (z_upper_e + gap + z_lower_s - gap) // 2 - nz // 2
    center_z_e = center_z_s + nz

    center_z_s = max(0, center_z_s)
    center_z_e = min(z_size, center_z_e)
    center_x_s = (x_start + x_end - nx) // 2
    center_y_s = (y_start + y_end - ny) // 2
    center_x_e = center_x_s + nx
    center_y_e = center_y_s + ny
    block_list.append({
        "id": 4,
        "type": "center",
        "x_range": (center_x_s, center_x_e),
        "y_range": (center_y_s, center_y_e),
        "z_range": (center_z_s, center_z_e),
        "is_homologous": True
    })


    shallow_vals_dens = [density_5[0], density_5[1]]
    deep_vals_dens = [density_5[3], density_5[4]]
    shallow_vals_mag = [magnetization_5[0], magnetization_5[1]]
    deep_vals_mag = [magnetization_5[3], magnetization_5[4]]

    random.shuffle(shallow_vals_dens)
    random.shuffle(deep_vals_dens)
    random.shuffle(shallow_vals_mag)
    random.shuffle(deep_vals_mag)

    for i, block in enumerate(block_list[:4]):
        x_s, x_e = block["x_range"]
        y_s, y_e = block["y_range"]
        z_s_upper, z_e_upper = block["z_upper"]
        z_s_lower, z_e_lower = block["z_lower"]

        if block["is_density_upper"]:

            dens_upper = shallow_vals_dens[i % 2]
            mag_lower = deep_vals_mag[i % 2]
            density_model[x_s:x_e, y_s:y_e, z_s_upper:z_e_upper] = dens_upper
            magnetization_model[x_s:x_e, y_s:y_e, z_s_lower:z_e_lower] = mag_lower
        else:

            mag_upper = shallow_vals_mag[i % 2]
            dens_lower = deep_vals_dens[i % 2]
            magnetization_model[x_s:x_e, y_s:y_e, z_s_upper:z_e_upper] = mag_upper
            density_model[x_s:x_e, y_s:y_e, z_s_lower:z_e_lower] = dens_lower


    center_block = block_list[4]
    x_s, x_e = center_block["x_range"]
    y_s, y_e = center_block["y_range"]
    z_s, z_e = center_block["z_range"]
    density_model[x_s:x_e, y_s:y_e, z_s:z_e] = density_mid
    magnetization_model[x_s:x_e, y_s:y_e, z_s:z_e] = magnetization_mid


    used_dens = np.unique(density_model[density_model != 0])
    used_mag = np.unique(magnetization_model[magnetization_model != 0])
    assert len(used_dens) == 5, f"Density values not fully used: {len(used_dens)} of 5"
    assert len(used_mag) == 5, f"Magnetization values not fully used: {len(used_mag)} of 5"

    return density_model, magnetization_model

import random
import numpy as np


# Synthesize random-walk (RW) models
def synthesize_gm_model_RW(
        density_list,
        magnetization_list,
        block_size=(7, 7, 7),
        random_seed=42,
        Xbound=None,
        Ybound=None,
        Zbound=None,
        gap=1,
        walk_step_length=1,
        walk_steps=0,
        pad=5,
):

    Xbound = Xbound if Xbound is not None else [pad, 56 - pad]
    Ybound = Ybound if Ybound is not None else [pad, 64 - pad]
    Zbound = Zbound if Zbound is not None else [pad, 24 - pad]


    random.seed(random_seed)
    np.random.seed(random_seed)


    x_size, y_size, z_size = 56, 64, 24
    density_model = np.zeros((x_size, y_size, z_size), dtype=np.float32)
    magnetization_model = np.zeros((x_size, y_size, z_size), dtype=np.float32)


    nx, ny, nz_block = block_size
    x_bound_start, x_bound_end = Xbound
    y_bound_start, y_bound_end = Ybound
    z_bound_start, z_bound_end = Zbound


    split_z = z_size // 2

    upper_z_max = split_z

    lower_z_min = split_z + 1


    z_upper_s = z_bound_start
    z_upper_e = z_bound_start + nz_block
    z_lower_s = z_bound_end - nz_block
    z_lower_e = z_bound_end


    density_5 = sorted(random.sample(density_list, 5))
    magnetization_5 = sorted(random.sample(magnetization_list, 5))
    density_mid = density_5[4]
    magnetization_mid = magnetization_5[0]


    dens_corner_vals = density_5[:4]
    dens_corner_vals = sorted(dens_corner_vals, reverse=True)


    mag_corner_vals = magnetization_5[1:]
    mag_corner_vals = sorted(mag_corner_vals, reverse=True)


    block_list = []
    corner_xy_starts = [
        (x_bound_start, y_bound_start),
        (x_bound_start, y_bound_end - ny),
        (x_bound_end - nx, y_bound_start),
        (x_bound_end - nx, y_bound_end - ny)
    ]

    for idx in range(4):
        x_s, y_s = corner_xy_starts[idx]
        x_e = x_s + nx
        y_e = y_s + ny

        block_list.append({
            "id": idx,
            "type": "corner",
            "x_range": (x_s, x_e),
            "y_range": (y_s, y_e),
            "z_upper": (z_upper_s, z_upper_e),
            "z_lower": (z_lower_s, z_lower_e),
            "is_density_upper": random.choice([True, False])
        })


    center_z_s = (z_upper_e + gap + z_lower_s - gap) // 2 - nz_block // 2
    center_z_s = max(z_bound_start, min(center_z_s, z_bound_end - nz_block))
    center_z_e = center_z_s + nz_block
    center_x_s = (x_bound_start + x_bound_end - nx) // 2
    center_x_e = center_x_s + nx
    center_y_s = (y_bound_start + y_bound_end - ny) // 2
    center_y_e = center_y_s + ny
    block_list.append({
        "id": 4,
        "type": "center",
        "x_range": (center_x_s, center_x_e),
        "y_range": (center_y_s, center_y_e),
        "z_range": (center_z_s, center_z_e),
        "is_homologous": True
    })


    block_properties = []
    for i, block in enumerate(block_list[:4]):
        x_s, x_e = block["x_range"]
        y_s, y_e = block["y_range"]
        z_s_upper, z_e_upper = block["z_upper"]
        z_s_lower, z_e_lower = block["z_lower"]

        if block["is_density_upper"]:

            dens_upper = dens_corner_vals.pop()
            mag_lower = mag_corner_vals.pop(0)
            density_model[x_s:x_e, y_s:y_e, z_s_upper:z_e_upper] = dens_upper
            magnetization_model[x_s:x_e, y_s:y_e, z_s_lower:z_e_lower] = mag_lower
            block_properties.append({
                "type": "corner",
                "is_density_upper": True,
                "upper_pos": (x_s, y_s, z_s_upper, x_e, y_e, z_e_upper),
                "lower_pos": (x_s, y_s, z_s_lower, x_e, y_e, z_e_lower),
                "upper_val": dens_upper,
                "lower_val": mag_lower
            })
        else:

            mag_upper = mag_corner_vals.pop()
            dens_lower = dens_corner_vals.pop(0)
            magnetization_model[x_s:x_e, y_s:y_e, z_s_upper:z_e_upper] = mag_upper
            density_model[x_s:x_e, y_s:y_e, z_s_lower:z_e_lower] = dens_lower
            block_properties.append({
                "type": "corner",
                "is_density_upper": False,
                "upper_pos": (x_s, y_s, z_s_upper, x_e, y_e, z_e_upper),
                "lower_pos": (x_s, y_s, z_s_lower, x_e, y_e, z_e_lower),
                "upper_val": mag_upper,
                "lower_val": dens_lower
            })


    center_block = block_list[4]
    x_s, x_e = center_block["x_range"]
    y_s, y_e = center_block["y_range"]
    z_s, z_e = center_block["z_range"]
    density_model[x_s:x_e, y_s:y_e, z_s:z_e] = density_mid
    magnetization_model[x_s:x_e, y_s:y_e, z_s:z_e] = magnetization_mid
    block_properties.append({
        "type": "center",
        "init_pos": (x_s, y_s, z_s, x_e, y_e, z_e),
        "dens_val": density_mid,
        "mag_val": magnetization_mid
    })


    if walk_steps > 0:
        move_directions = [(-1, 0, 0), (1, 0, 0),
                           (0, -1, 0), (0, 1, 0),
                           (0, 0, -1), (0, 0, 1)]

        for prop in block_properties:
            if prop["type"] == "corner":

                x_s, y_s, z_s, x_e, y_e, z_e = prop["upper_pos"]
                current_x, current_y, current_z = x_s, y_s, z_s
                upper_val = prop["upper_val"]
                model_upper = density_model if prop["is_density_upper"] else magnetization_model

                for _ in range(walk_steps):
                    dx, dy, dz = random.choice(move_directions)
                    new_x = current_x + dx * walk_step_length
                    new_y = current_y + dy * walk_step_length
                    new_z = current_z + dz * walk_step_length


                    new_x = max(x_bound_start, min(new_x, x_bound_end - nx))
                    new_y = max(y_bound_start, min(new_y, y_bound_end - ny))

                    new_z = max(z_bound_start, min(new_z, upper_z_max - nz_block))

                    new_x_e = new_x + nx
                    new_y_e = new_y + ny
                    new_z_e = new_z + nz_block

                    model_upper[new_x:new_x_e, new_y:new_y_e, new_z_e - nz_block:new_z_e] = upper_val
                    current_x, current_y, current_z = new_x, new_y, new_z


                x_s, y_s, z_s, x_e, y_e, z_e = prop["lower_pos"]
                current_x, current_y, current_z = x_s, y_s, z_s
                lower_val = prop["lower_val"]
                model_lower = magnetization_model if prop["is_density_upper"] else density_model

                for _ in range(walk_steps):
                    dx, dy, dz = random.choice(move_directions)
                    new_x = current_x + dx * walk_step_length
                    new_y = current_y + dy * walk_step_length
                    new_z = current_z + dz * walk_step_length


                    new_x = max(x_bound_start, min(new_x, x_bound_end - nx))
                    new_y = max(y_bound_start, min(new_y, y_bound_end - ny))

                    new_z = max(lower_z_min, min(new_z, z_bound_end - nz_block))

                    new_x_e = new_x + nx
                    new_y_e = new_y + ny
                    new_z_e = new_z + nz_block

                    model_lower[new_x:new_x_e, new_y:new_y_e, new_z_e - nz_block:new_z_e] = lower_val
                    current_x, current_y, current_z = new_x, new_y, new_z

            else:
                x_s, y_s, z_s, x_e, y_e, z_e = prop["init_pos"]
                current_x, current_y, current_z = x_s, y_s, z_s
                dens_val = prop["dens_val"]
                mag_val = prop["mag_val"]

                for _ in range(walk_steps):
                    dx, dy, dz = random.choice(move_directions)
                    new_x = current_x + dx * walk_step_length
                    new_y = current_y + dy * walk_step_length
                    new_z = current_z + dz * walk_step_length

                    new_x = max(x_bound_start, min(new_x, x_bound_end - nx))
                    new_y = max(y_bound_start, min(new_y, y_bound_end - ny))
                    new_z = max(z_bound_start, min(new_z, z_bound_end - nz_block))
                    new_x_e = new_x + nx
                    new_y_e = new_y + ny
                    new_z_e = new_z + nz_block

                    density_model[new_x:new_x_e, new_y:new_y_e, new_z:new_z_e] = dens_val
                    magnetization_model[new_x:new_x_e, new_y:new_y_e, new_z:new_z_e] = mag_val
                    current_x, current_y, current_z = new_x, new_y, new_z

    return density_model, magnetization_model

import random
import numpy as np


# Class probabilities -> property values (argmax)
def preds_to_property_max_prob(preds, prop_list, prob_threshold=0.5):

    max_probs, max_indices = torch.max(preds, dim=1)


    prop_mat = torch.zeros_like(max_probs, dtype=preds.dtype, device=preds.device)
    prop_list_tensor = torch.tensor(prop_list, dtype=preds.dtype, device=preds.device)


    for i in range(len(prop_list)):
        mask = (max_indices == i) & (max_probs > prob_threshold)
        prop_mat[mask] = prop_list_tensor[i] * max_probs[mask]
    prop_mat = prop_mat.squeeze(0)
    return prop_mat


# Batch-mean Dice loss
def DiceLoss(pre, tru):
    smooth = 1e-6
    num = pre.size(0)
    m_pre = pre.view(num, -1)
    m_tru = tru.view(num, -1)
    intersection = (m_pre * m_tru).sum() + smooth
    union = m_pre.sum() + m_tru.sum() + smooth
    loss = 1 - 2 * intersection / union
    return loss


# Per-sample Dice loss
def DiceLoss_per_sample(pre, tru):
    smooth = 1e-6

    m_pre = pre.view(pre.size(0), -1)
    m_tru = tru.view(tru.size(0), -1)


    intersection = (m_pre * m_tru).sum(dim=1) + smooth
    union = m_pre.sum(dim=1) + m_tru.sum(dim=1) + smooth


    loss_per_sample = 1 - 2 * intersection / union
    return loss_per_sample


# Multi-label Dice loss
def Multi_binary_dice_loss(pre, tru):
    loss_list = []

    for c in range(pre.shape[1]):

        loss_per_sample_channel = DiceLoss_per_sample(pre[:, c], tru[:, c])

        loss_channel = loss_per_sample_channel.mean()
        loss_list.append(loss_channel)

    return torch.mean(torch.stack(loss_list))


# Dice + BCE loss (AMP-safe)
def stable_dice_bce_loss(pre_logits, tru, smooth=1e-6, dice_weight=0.5):

    p = torch.sigmoid(pre_logits)


    intersection = (p * tru).sum(dim=[2, 3, 4])
    union = p.sum(dim=[2, 3, 4]) + tru.sum(dim=[2, 3, 4])


    dice = (2. * intersection + smooth) / (union + smooth).clamp_min(smooth)


    dice_loss = 1. - dice.mean()


    bce_loss = F.binary_cross_entropy_with_logits(pre_logits, tru, reduction='mean')


    total_loss = dice_weight * dice_loss + (1 - dice_weight) * bce_loss

    return total_loss


# Dice coefficient
def Dice(pre, tru):


    smooth = 1e-6
    num = pre.size(0)

    m_pre = pre.view(num, -1)

    m_tru = tru.view(num, -1)

    intersection = (m_pre * m_tru).sum() + smooth

    union = m_pre.sum() + m_tru.sum() + smooth

    dice = 2 * intersection / union
    return dice


# Dice coefficient for masks (evaluation)
def Dice_re(pre, tru):


    smooth = 1e-6
    num = pre.shape[0]

    m_pre = pre.reshape(num, -1)

    m_tru = tru.reshape(num, -1)

    intersection = (m_pre * m_tru).sum() + smooth

    union = m_pre.sum() + m_tru.sum() + smooth

    dice = 2 * intersection / union
    return dice


# Body-smoothness constraint
def body_smooth_loss(current_model):

    if current_model.dim() != 3:
        raise ValueError(f"Model must be 3-D (D,H,W); got {current_model.dim()}D with shape {current_model.shape}")


    pad_d = (0, 0, 0, 0, 1, 1)
    padded_d = F.pad(current_model, pad_d, mode='constant', value=0)

    grad_d_forward = torch.abs(padded_d[1:-1, :, :] - current_model)
    grad_d_backward = torch.abs(current_model - padded_d[:-2, :, :])
    grad_d = grad_d_forward + grad_d_backward


    pad_h = (0, 0, 1, 1, 0, 0)
    padded_h = F.pad(current_model, pad_h, mode='constant', value=0)
    grad_h_forward = torch.abs(padded_h[:, 1:-1, :] - current_model)
    grad_h_backward = torch.abs(current_model - padded_h[:, :-2, :])
    grad_h = grad_h_forward + grad_h_backward


    pad_w = (1, 1, 0, 0, 0, 0)
    padded_w = F.pad(current_model, pad_w, mode='constant', value=0)
    grad_w_forward = torch.abs(padded_w[:, :, 1:-1] - current_model)
    grad_w_backward = torch.abs(current_model - padded_w[:, :, :-2])
    grad_w = grad_w_forward + grad_w_backward


    total_grad = grad_d + grad_h + grad_w
    smooth_loss = torch.mean(total_grad) * 100

    return smooth_loss


# Sum of squared errors
def SSE(m_pre, m_tru):
    return torch.sum(torch.pow(m_pre - m_tru, 2))


# Root-mean-square error
def RMSE(m_pre, m_tru):
    m_pre = torch.tensor(m_pre)
    m_tru = torch.tensor(m_tru)
    return torch.sqrt(torch.mean(torch.pow(m_pre - m_tru, 2)))


# RMSE for torch tensors
def RMSE_train(m_pre, m_tru):
    return torch.sqrt(torch.mean(torch.pow(m_pre - m_tru, 2)))


# Z-score validation data (numpy)
def Zscore_Normalization_Val(input, mean, std):
    output = np.zeros_like(input)
    for i in range(len(input)):
        output[i] = (input[i] - mean) / std
    return output


# Z-score training data, returns mean/std
def Zscore_Normalization_Tra_t(input):
    output = torch.zeros_like(input)
    mean = torch.mean(input)
    std = torch.std(input)
    for i in range(len(input)):
        output[i] = (input[i] - mean) / std
    return output, mean, std


# Z-score validation data (tensor)
def Zscore_Normalization_Val_t(input, mean, std):
    output = torch.zeros_like(input)
    for i in range(len(input)):
        output[i] = (input[i] - mean) / std
    return output


# Z-score training labels
def Zscore_Normalization_label_Tra_t(input):
    output = torch.zeros_like(input)
    mean = torch.mean(input)
    std = torch.std(input)
    for i in range(len(input)):
        output[i] = (input[i] - mean) / std
    return output, mean, std


# Z-score validation labels
def Zscore_Normalization_label_Val_t(input, mean, std):
    output = torch.zeros_like(input)
    for i in range(len(input)):
        output[i] = (input[i] - mean) / std
    return output


# Early-stopping counter
class EarlyStop:
    def __init__(self, patience, threshold):
        self.patience = patience
        self.threshold = threshold
        self.counter = 0
        self.stop = False
        self.best_loss = None
        self.best_model = None

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_model = model.state_dict()
        elif val_loss > self.best_loss + self.threshold:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
                model.load_state_dict(self.best_model)
                print(self.counter)
        else:
            self.best_loss = val_loss
            self.best_model = model.state_dict()
            self.counter = 0


magnetization = 39
density = 0.9*1000
toleft, tobottom, width, height = 0.80, 0.35, 0.02, 0.4
azim1 = -150
elev1 = 45


diag = [1.406, 1.606, 1, 1.5]
rect = [0.05, 0.05, 0.85, 0.85]
linewidth = 2.0
fontsize = '15'
grid = None


# 3-D property model view
def Model_field_Jining(m, w, type, name, rect=None, azim=azim1, elev=elev1, pltcb=True):
    if rect is None:
        rect = [0.05, 0.05, 0.85, 0.85]
    easting, northing, depth = m.shape
    x, y, z = np.indices((easting, northing, depth))
    model = (x < 0) & (y < 0) & (z < 0)
    colorvalues = np.empty(m.shape, dtype=object)
    mycolormap_grav = plt.get_cmap('Reds')
    mycolormap_mag = plt.get_cmap('Blues')
    for i in range(easting):
        for j in range(northing):
            for k in range(depth):
                if m[i][j][k] >= w:
                    cube = (x > i - 1) & (x <= i) & (y > j - 1) & (y <= j) & (z > k - 1) & (z <= k)
                    if type == 'grav':
                        tempcolor = mycolormap_grav(m[i][j][k] / density)


                        colorreal = (tempcolor[0], tempcolor[1], tempcolor[2], 1)
                        colorvalues[i][j][k] = colorreal
                        model = model | cube
                    if type == 'mag':
                        tempcolor = mycolormap_mag(m[i][j][k] / magnetization)


                        colorreal = (tempcolor[0], tempcolor[1], tempcolor[2], 1)
                        colorvalues[i][j][k] = colorreal
                        model = model | cube

    fig = plt.figure(figsize=(8,7))
    ax = fig.add_axes(Axes3D(fig, rect=rect, azim=azim, elev=elev))
    ax.grid(grid)
    ax.voxels(model, facecolors=colorvalues, shade=True)

    ax.set_xlim(0, 56)
    ax.set_ylim(0, 64)
    ax.set_zlim(0, 24)
    ax.autoscale(enable=False)

    xticks = [0, 10, 20, 30, 40, 50]
    yticks = [0, 10, 20, 30, 40, 50, 60]
    zticks = [0,5,10,15,20]

    xticklabels = ['0', '3000', '6000', '9000', '12000', '15000']
    yticklabels = ['0', '3000', '6000', '9000', '12000', '15000', '18000']
    zticklabels = ['0', '1500', '3000', '4500', '6000']

    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_zticks(zticks)

    ax.set_xticklabels(xticklabels, fontsize=fontsize)
    ax.set_yticklabels(yticklabels, fontsize=fontsize)
    ax.set_zticklabels(zticklabels, fontsize=fontsize)

    ax.tick_params(axis='x', pad=5)
    ax.tick_params(axis='y', pad=5)
    ax.tick_params(axis='z', pad=5)

    ax.set_xlabel('Easting (m)', labelpad=15, fontsize=fontsize)
    ax.set_ylabel('Northing (m)', labelpad=18, fontsize=fontsize)
    ax.set_zlabel('Depth (m)', labelpad=12, fontsize=fontsize)

    ax.invert_zaxis()
    ax.get_proj = lambda: np.dot(Axes3D.get_proj(ax), np.diag(diag))
    if pltcb:
        ax1 = fig.add_axes((toleft+0.05, tobottom, width, height))
        if type == 'grav':
            cmap = mycolormap_grav
            norm = mpl.colors.Normalize(vmin=0, vmax=density / 1000)
            cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax1, orientation='vertical')
            cb1.set_ticks(np.arange(0, density / 1000 + 0.1, density / 1000 / 3))
            cb1.ax.tick_params(labelsize=fontsize)
            ax1.set_title('g/cm³', fontsize=fontsize, rotation=0, y=1.05)
            ax1.title.set_horizontalalignment('center')
            plt.savefig('{}.png'.format(name), dpi=600)
        if type == 'mag':
            cmap = mycolormap_mag
            norm = mpl.colors.Normalize(vmin=0, vmax=magnetization)
            cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax1, orientation='vertical')
            cb1.set_ticks(np.arange(0, magnetization + 1, magnetization / 3))
            cb1.ax.tick_params(labelsize=fontsize)
            ax1.set_title('A/m', fontsize=fontsize, rotation=0, y=1.05)
            ax1.title.set_horizontalalignment('center')
            plt.savefig('{}.png'.format(name), dpi=600)
    else:
        if type == 'grav':
            plt.savefig('{}.png'.format(name), dpi=600)
        if type == 'mag':
            plt.savefig('{}.png'.format(name), dpi=600)
    plt.show(block=True)


# 3-D common-source view
def Model_homo(m, rect=None, azim=azim1, elev=elev1, fname=None):
    if rect is None:
        rect = [0.05, 0.05, 0.85, 0.85]
    color = np.zeros(m.shape + (4,))
    color[m] = [0,1,0,1]
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_axes(Axes3D(fig, rect=rect, azim=azim, elev=elev))
    ax.grid(grid)
    ax.voxels(m, facecolors=color)

    ax.set_xlim(0, 56)
    ax.set_ylim(0, 64)
    ax.set_zlim(0, 24)
    ax.autoscale(enable=False)

    xticks = [0, 10, 20, 30, 40, 50]
    yticks = [0, 10, 20, 30, 40, 50, 60]
    zticks = [0, 5, 10, 15, 20]

    xticklabels = ['0', '3000', '6000', '9000', '12000', '15000']
    yticklabels = ['0', '3000', '6000', '9000', '12000', '15000', '18000']
    zticklabels = ['0', '1500', '3000', '4500', '6000']

    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_zticks(zticks)

    ax.set_xticklabels(xticklabels, fontsize=fontsize)
    ax.set_yticklabels(yticklabels, fontsize=fontsize)
    ax.set_zticklabels(zticklabels, fontsize=fontsize)

    ax.tick_params(axis='x', pad=5)
    ax.tick_params(axis='y', pad=5)
    ax.tick_params(axis='z', pad=5)

    ax.set_xlabel('Easting (m)', labelpad=15, fontsize=fontsize)
    ax.set_ylabel('Northing (m)', labelpad=18, fontsize=fontsize)
    ax.set_zlabel('Depth (m)', labelpad=12, fontsize=fontsize)

    ax.invert_zaxis()
    ax.get_proj = lambda: np.dot(Axes3D.get_proj(ax), np.diag(diag))
    plt.savefig('pre_m_homo'+fname+'.png', dpi=600)
    plt.show(block=True)


# 3-D combined view
def Model_together(m_grav_only, m_mag_only, m_homo, rect=None, azim=azim1, elev=elev1):
    if rect is None:
        rect = [0.05, 0.05, 0.85, 0.85]
    voxels = m_mag_only | m_grav_only | m_homo
    color = np.zeros(voxels.shape + (4,))
    if np.any(m_homo):
        color[m_homo] = [0,1,0,1]
    if np.any(m_grav_only):
        color[m_grav_only] = [1,0,0,0.05]
    if np.any(m_mag_only):
        color[m_mag_only] = [0,0,1,0.05]
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_axes(Axes3D(fig, rect=[0.075, 0.05, 0.85, 0.85], azim=azim, elev=elev))
    ax.grid(grid)
    ax.voxels(voxels, facecolors=color, edgecolors='k', linewidth=0.01, shade=True)


    xticks = [0, 10, 20, 30, 40, 50]
    yticks = [0, 10, 20, 30, 40, 50, 60]
    zticks = [0, 5, 10, 15, 20]

    xticklabels = ['0', '3000', '6000', '9000', '12000', '15000']
    yticklabels = ['0', '3000', '6000', '9000', '12000', '15000', '18000']
    zticklabels = ['0', '1500', '3000', '4500', '6000']

    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_zticks(zticks)

    ax.set_xticklabels(xticklabels, fontsize=fontsize)
    ax.set_yticklabels(yticklabels, fontsize=fontsize)
    ax.set_zticklabels(zticklabels, fontsize=fontsize)

    ax.tick_params(axis='x', pad=5)
    ax.tick_params(axis='y', pad=5)
    ax.tick_params(axis='z', pad=5)

    ax.set_xlabel('Easting (m)', labelpad=15, fontsize=fontsize)
    ax.set_ylabel('Northing (m)', labelpad=18, fontsize=fontsize)
    ax.set_zlabel('Depth (m)', labelpad=12, fontsize=fontsize)

    ax.invert_zaxis()
    ax.get_proj = lambda: np.dot(Axes3D.get_proj(ax), np.diag(diag))
    plt.savefig('pre_m_together.png', dpi=600)
    plt.show(block=True)


rat=1.6


# y-z section at fixed x
def plot_xoz_border(model_grav, model_mag, xline_grav, xline_mag, zend, dtype, name):
    wid = 0.6 *rat
    hei = 0.2 *rat
    lef = (1 - wid) / 2
    bot = (1 - hei) / 2

    labelfont = '15'


    mask1 = model_grav[xline_grav, :, 0:zend].T
    mask2 = model_mag[xline_mag, :, 0:zend].T
    w_grav = 0.15e3
    w_mag = 5
    mask1_th = mask1 > w_grav
    mask2_th = mask2 > w_mag

    homo_mask = np.logical_and(mask1_th, mask2_th)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_axes((lef, bot, wid, hei))
    if dtype == 'grav':
        cmap = plt.get_cmap('Reds')

        ax.imshow(mask1, cmap=cmap, vmin=0, vmax=density)


    if dtype == 'mag':
        cmap = plt.get_cmap('Blues')
        ax.imshow(mask2, cmap=cmap, vmin=0, vmax=magnetization)


    xticks = [0, 10, 20, 30, 40, 50, 60]
    yticks = [0, 5, 10, 15, 20]

    xticklabels = ['0', '3000', '6000', '9000', '12000', '15000', '18000']
    yticklabels = ['0', '1500', '3000', '4500', '6000']

    ax.set_xticks(xticks)
    ax.set_yticks(yticks)

    ax.set_xticklabels(xticklabels, fontsize=labelfont)
    ax.set_yticklabels(yticklabels, fontsize=labelfont)
    ax.set_xlabel('Distance (m)', fontsize=labelfont)
    ax.set_ylabel('Depth (m)', fontsize=labelfont)

    plt.tight_layout()
    plt.savefig('{}.png'.format(name), dpi=600)
    plt.show(block=True)


# Combined y-z section at fixed x
def plot_xoz_border_combined(model_grav, model_mag, xline_grav, xline_mag, zend, name):
    wid = 0.6 *rat
    hei = 0.2 *rat
    lef = (1 - wid) / 2
    bot = (1 - hei) / 2

    labelfont = '15'
    linewid = 1.5


    mask1 = model_grav[xline_grav, :, 0:zend].T
    mask2 = model_mag[xline_mag, :, 0:zend].T
    w_grav = 0.15e3
    w_mag = 5
    mask1_th = mask1 >= w_grav
    mask2_th = mask2 >= w_mag


    homo_mask1 = np.logical_and(mask1_th, mask2_th)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_axes((lef, bot, wid, hei))
    mask_color = (50/255, 255/255, 50/255)
    cmap = colors.ListedColormap(['none', mask_color])


    ax.imshow(homo_mask1, cmap=cmap)

    for i in range(mask1_th.shape[0]):
        for j in range(mask1_th.shape[1]):

            if j < mask1_th.shape[1] - 1 and mask1_th[i, j] != mask1_th[i, j + 1]:

                top = i

                while top > 0 and mask1_th[top - 1, j] != mask1_th[top - 1, j + 1]:
                    top -= 1
                bottom = i

                while bottom < mask1_th.shape[0] - 1 and mask1_th[bottom + 1, j] != mask1_th[bottom + 1, j + 1]:
                    bottom += 1

                ax.axvline(x=j + 0.5,
                           ymin=1 - (bottom + 1) / mask1_th.shape[0],
                           ymax=1 - top / mask1_th.shape[0],
                           color=(255 / 255, 0 / 255, 0 / 255),
                           linewidth=linewid)


            if i < mask1_th.shape[0] - 1 and mask1_th[i, j] != mask1_th[i + 1, j]:

                left = j
                while left > 0 and mask1_th[i, left - 1] != mask1_th[i + 1, left - 1]:
                    left -= 1
                right = j
                while right < mask1_th.shape[1] - 1 and mask1_th[i, right + 1] != mask1_th[i + 1, right + 1]:
                    right += 1

                ax.axhline(y=i + 0.5, xmin=left / mask1_th.shape[1], xmax=(right + 1) / mask1_th.shape[1], color=(255/255, 0/255, 0/255),
                           linewidth=linewid)

    for i in range(mask2_th.shape[0]):
        for j in range(mask2_th.shape[1]):

            if j < mask2_th.shape[1] - 1 and mask2_th[i, j] != mask2_th[i, j + 1]:

                top = i

                while top > 0 and mask2_th[top - 1, j] != mask2_th[top - 1, j + 1]:
                    top -= 1
                bottom = i

                while bottom < mask2_th.shape[0] - 1 and mask2_th[bottom + 1, j] != mask2_th[bottom + 1, j + 1]:
                    bottom += 1

                ax.axvline(x=j + 0.5,
                           ymin=1 - (bottom + 1) / mask2_th.shape[0],
                           ymax=1 - top / mask2_th.shape[0],
                           color=(0 / 255, 0 / 255, 255 / 255),
                           linewidth=linewid)


            if i < mask2_th.shape[0] - 1 and mask2_th[i, j] != mask2_th[i + 1, j]:

                left = j
                while left > 0 and mask2_th[i, left - 1] != mask2_th[i + 1, left - 1]:
                    left -= 1
                right = j
                while right < mask2_th.shape[1] - 1 and mask2_th[i, right + 1] != mask2_th[i + 1, right + 1]:
                    right += 1

                ax.axhline(y=i + 0.5, xmin=left / mask2_th.shape[1], xmax=(right + 1) / mask2_th.shape[1], color=(0/255, 0/255, 255/255),
                           linewidth=linewid)

    xticks = [0, 10, 20, 30, 40, 50, 60]
    yticks = [0, 5, 10, 15, 20]

    xticklabels = ['0', '3000', '6000', '9000', '12000', '15000', '18000']
    yticklabels = ['0', '1500', '3000', '4500', '6000']

    ax.set_xticks(xticks)
    ax.set_yticks(yticks)

    ax.set_xticklabels(xticklabels, fontsize=labelfont)
    ax.set_yticklabels(yticklabels, fontsize=labelfont)
    ax.set_xlabel('Distance (m)', fontsize=labelfont)
    ax.set_ylabel('Depth (m)', fontsize=labelfont)

    plt.tight_layout()
    plt.savefig('{}.png'.format(name), dpi=600)
    plt.show(block=True)


# x-z section at fixed y
def plot_yoz_border(model_grav, model_mag, yline_grav, yline_mag, zend, dtype, name):
    wid = 0.6 * rat
    hei = 0.2 * rat
    lef = (1 - wid) / 2
    bot = (1 - hei) / 2

    labelfont = '15'
    mask1 = model_grav[:, yline_grav, 0:zend].T
    mask2 = model_mag[:, yline_mag, 0:zend].T

    w_grav = 0.15e3
    w_mag = 5
    mask1_th = mask1 > w_grav
    mask2_th = mask2 > w_mag

    homo_mask = np.logical_and(mask1_th, mask2_th)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_axes((lef, bot, wid, hei))
    if dtype == 'grav':
        cmap = plt.get_cmap('Reds')

        ax.imshow(mask1, cmap=cmap, vmin=0, vmax=density)


        cax = fig.add_axes((0.35, 0.20, 0.30, 0.02))
        norm = mpl.colors.Normalize(vmin=0, vmax=density / 1000)
        cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal')
        cb1.set_ticks(np.arange(0, density/1000+0.1, density/1000/3))
        cb1.ax.tick_params(labelsize=labelfont)
        cb1.set_label('g/cm³', fontsize=labelfont, loc='center')
        cb1.update_ticks()

    if dtype == 'mag':
        cmap = plt.get_cmap('Blues')
        ax.imshow(mask2, cmap=cmap, vmin=0, vmax=magnetization)


        cax = fig.add_axes((0.35, 0.20, 0.30, 0.02))
        norm = mpl.colors.Normalize(vmin=0, vmax=magnetization)
        cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal')
        cb1.set_ticks(np.arange(0, magnetization+1, magnetization/3))
        cb1.ax.tick_params(labelsize=labelfont)
        cb1.set_label('A/m', fontsize=labelfont, loc='center')
        cb1.update_ticks()

    xticks = [0, 10, 20, 30, 40, 50]
    yticks = [0, 5, 10, 15, 20]

    xticklabels = ['0', '3000', '6000', '9000', '12000', '15000']
    yticklabels = ['0', '1500', '3000', '4500', '6000']

    ax.set_xticks(xticks)
    ax.set_yticks(yticks)

    ax.set_xticklabels(xticklabels, fontsize=labelfont)
    ax.set_yticklabels(yticklabels, fontsize=labelfont)
    ax.set_xlabel('Distance (m)', fontsize=labelfont)
    ax.set_ylabel('Depth (m)', fontsize=labelfont)

    plt.tight_layout()
    plt.savefig('{}.png'.format(name), dpi=600)
    plt.show(block=True)


# Combined x-z section at fixed y
def plot_yoz_border_combined(model_grav, model_mag, yline_grav, yline_mag, zend, name):
    wid = 0.6 * rat
    hei = 0.2 * rat
    lef = (1 - wid) / 2
    bot = (1 - hei) / 2

    labelfont = '15'
    linewid = 1.5
    mask1 = model_grav[:, yline_grav, 0:zend].T
    mask2 = model_mag[:, yline_mag, 0:zend].T

    mask1_th = mask1 >= 0.3 * 1000
    mask2_th = mask2 >= 14


    homo_mask = np.logical_and(mask1_th, mask2_th)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_axes((lef, bot, wid, hei))
    mask_color = (50 / 255, 255 / 255, 50 / 255)
    cmap = colors.ListedColormap(['none', mask_color])


    ax.imshow(homo_mask, cmap=cmap)

    for i in range(mask1_th.shape[0]):
        for j in range(mask1_th.shape[1]):

            if j < mask1_th.shape[1] - 1 and mask1_th[i, j] != mask1_th[i, j + 1]:

                top = i

                while top > 0 and mask1_th[top - 1, j] != mask1_th[top - 1, j + 1]:
                    top -= 1
                bottom = i

                while bottom < mask1_th.shape[0] - 1 and mask1_th[bottom + 1, j] != mask1_th[bottom + 1, j + 1]:
                    bottom += 1

                ax.axvline(x=j + 0.5,
                           ymin=1 - (bottom + 1) / mask1_th.shape[0],
                           ymax=1 - top / mask1_th.shape[0],
                           color=(255 / 255, 0 / 255, 0 / 255),
                           linewidth=linewid)


            if i < mask1_th.shape[0] - 1 and mask1_th[i, j] != mask1_th[i + 1, j]:

                left = j
                while left > 0 and mask1_th[i, left - 1] != mask1_th[i + 1, left - 1]:
                    left -= 1
                right = j
                while right < mask1_th.shape[1] - 1 and mask1_th[i, right + 1] != mask1_th[i + 1, right + 1]:
                    right += 1

                ax.axhline(y=i + 0.5, xmin=left / mask1_th.shape[1], xmax=(right + 1) / mask1_th.shape[1],
                           color=(255 / 255, 0 / 255, 0 / 255),
                           linewidth=linewid)

    for i in range(mask2_th.shape[0]):
        for j in range(mask2_th.shape[1]):

            if j < mask2_th.shape[1] - 1 and mask2_th[i, j] != mask2_th[i, j + 1]:

                top = i

                while top > 0 and mask2_th[top - 1, j] != mask2_th[top - 1, j + 1]:
                    top -= 1
                bottom = i

                while bottom < mask2_th.shape[0] - 1 and mask2_th[bottom + 1, j] != mask2_th[bottom + 1, j + 1]:
                    bottom += 1

                ax.axvline(x=j + 0.5,
                           ymin=1 - (bottom + 1) / mask2_th.shape[0],
                           ymax=1 - top / mask2_th.shape[0],
                           color=(0 / 255, 0 / 255, 255 / 255),
                           linewidth=linewid)


            if i < mask2_th.shape[0] - 1 and mask2_th[i, j] != mask2_th[i + 1, j]:

                left = j
                while left > 0 and mask2_th[i, left - 1] != mask2_th[i + 1, left - 1]:
                    left -= 1
                right = j
                while right < mask2_th.shape[1] - 1 and mask2_th[i, right + 1] != mask2_th[i + 1, right + 1]:
                    right += 1

                ax.axhline(y=i + 0.5, xmin=left / mask2_th.shape[1], xmax=(right + 1) / mask2_th.shape[1],
                           color=(0 / 255, 0 / 255, 255 / 255),
                           linewidth=linewid)


    xticks = [0, 10, 20, 30, 40, 50]
    yticks = [0, 5, 10, 15, 20]

    xticklabels = ['0', '3000', '6000', '9000', '12000', '15000']
    yticklabels = ['0', '1500', '3000', '4500', '6000']

    ax.set_xticks(xticks)
    ax.set_yticks(yticks)

    ax.set_xticklabels(xticklabels, fontsize=labelfont)
    ax.set_yticklabels(yticklabels, fontsize=labelfont)
    ax.set_xlabel('Distance (m)', fontsize=labelfont)
    ax.set_ylabel('Depth (m)', fontsize=labelfont)

    plt.tight_layout()
    plt.savefig('{}.png'.format(name), dpi=600)
    plt.show(block=True)


# Anomaly/residual contour map
def plot_contour_d_Jining_res_auto(d, dtype, name, low, high, ncolor, tick_interval):

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_axes((0.13, 0.13, 0.7, 0.8))
    max_val = d.max()
    min_val = d.min()
    print(min_val)
    print(max_val)

    if dtype == 'grav':
        d = np.clip(d, a_min=low, a_max=high)
        cb_levels = np.linspace(low, high, ncolor + 1)
        cmap = plt.cm.rainbow
        cb_colors = cmap(np.linspace(0, 1, ncolor))
        custom_cmap = ListedColormap(cb_colors)
        contourf = plt.contourf(d, levels=cb_levels, cmap=custom_cmap)
        contour = plt.contour(contourf, levels=cb_levels, colors='k', linewidths=0.5)
        ax1 = fig.add_axes((0.87, tobottom, width, height))
        tick_indices = slice(0, len(cb_levels), tick_interval)
        cbar = plt.colorbar(contourf, cax=ax1, ticks=cb_levels[tick_indices])
        ax1.set_title('mGal', fontsize=fontsize, rotation=0, y=1.05)
        ax1.title.set_horizontalalignment('center')
        cbar.ax.tick_params(labelsize=fontsize)
        cbar.update_ticks()
    if dtype == 'mag':
        d = np.clip(d, a_min=low, a_max=high)
        cb_levels = np.linspace(low, high, ncolor + 1)
        cmap = plt.cm.rainbow
        cb_colors = cmap(np.linspace(0, 1, ncolor))
        custom_cmap = ListedColormap(cb_colors)
        contourf = plt.contourf(d, levels=cb_levels, cmap=custom_cmap)
        contour = plt.contour(contourf, levels=cb_levels, colors='k', linewidths=0.5)
        ax1 = fig.add_axes((0.87, tobottom, width, height))
        tick_indices = slice(0, len(cb_levels), tick_interval)
        cbar = plt.colorbar(contourf, cax=ax1, ticks=cb_levels[tick_indices])
        ax1.set_title('nT', fontsize=fontsize, rotation=0, y=1.05)
        ax1.title.set_horizontalalignment('center')
        cbar.ax.tick_params(labelsize=fontsize)
        cbar.update_ticks()

    xticks = [0, 10, 20, 30, 40, 50]
    yticks = [0, 10, 20, 30, 40, 50, 60]

    xticklabels = ['0', '3000', '6000', '9000', '12000', '15000']
    yticklabels = ['0', '3000', '6000', '9000', '12000', '15000', '18000']

    ax.set_xticks(xticks)
    ax.set_yticks(yticks)

    ax.set_xticklabels(xticklabels, fontsize=fontsize)
    ax.set_yticklabels(yticklabels, fontsize=fontsize)

    ax.set_xlabel('Easting (m)', fontsize=fontsize)
    ax.set_ylabel('Northing (m)', fontsize=fontsize)

    plt.tight_layout()
    plt.savefig('{}.png'.format(name), dpi=600)
    plt.show(block=True)


# Density-magnetization cross-plot
def plot_property_crossplot(gravity_tensor, magnetic_tensor,name,
                            density_unit='g/cm³', magnetization_unit='A/m',
                            color='blue', alpha=0.3, figsize=(8, 6)):


    if not isinstance(gravity_tensor, np.ndarray) or not isinstance(magnetic_tensor, np.ndarray):
        raise TypeError("Inputs must be numpy arrays")

    if gravity_tensor.ndim != 3 or magnetic_tensor.ndim != 3:
        raise ValueError("Input tensors must be 3D arrays")

    if gravity_tensor.shape != magnetic_tensor.shape:
        raise ValueError("Input tensors must have the same dimensions")

    w_grav = 0
    w_mag = 0

    densities = gravity_tensor.ravel()
    magnetizations = magnetic_tensor.ravel()


    densities_th = np.where(densities >= w_grav, densities, 0)
    magnetizations_th = np.where(magnetizations >= w_mag, magnetizations, 0)


    plt.figure(figsize=figsize)
    scatter = plt.scatter(densities,
                          magnetizations,
                          c=color,
                          alpha=alpha,
                          edgecolors='none',
                          s=10)


    plt.xlabel(f'Density ({density_unit})', fontsize=15)
    plt.ylabel(f'Magnetization ({magnetization_unit})', fontsize=15)
    plt.tick_params(axis='both', labelsize=15)


    plt.xticks(np.arange(0, 0.81, 0.1))

    plt.yticks(np.arange(0, 39.1, 3))

    plt.xlim(-0.033, 0.833)
    plt.ylim(-1, 40)


    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()


    plt.savefig('{}.png'.format(name), dpi=600)
    plt.show()


# Free GPU memory
def release_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
