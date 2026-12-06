import os
import math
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
from matplotlib.colors import BoundaryNorm, ListedColormap

from matplotlib.colors import LightSource
from skimage.segmentation import find_boundaries


mpl.use(os.environ.get('MPLBACKEND', 'Agg'))  # 无图形界面时用 Agg；设为 Qt5Agg 可弹窗

# 网格边长
l = 300
nx = 56
ny = 64
nz = 24
pad = 3


def synthesize_gm_model_CB(
        density_list,
        magnetization_list,
        block_size=(7,7,7),
        random_seed=42,
        Xbound=None,  # [x_start, x_end]：X方向起始角点和内部边界
        Ybound=None,  # [y_start, y_end]：Y方向起始角点和内部边界
        Zbound=None,  # [z_start, z_end]：Z方向起始角点和内部边界
        gap = 1
):
    # 默认边界（适配Z轴双向生成规则）
    Xbound = Xbound if Xbound is not None else [5, 51]
    Ybound = Ybound if Ybound is not None else [5, 59]
    Zbound = Zbound if Zbound is not None else [0, 24]  # 适配用户指定的[0, nz]格式

    # 固定随机种子
    random.seed(random_seed)
    np.random.seed(random_seed)

    # 初始化模型
    x_size, y_size, z_size = 56, 64, 24
    density_model = np.zeros((x_size, y_size, z_size), dtype=np.float32)
    magnetization_model = np.zeros((x_size, y_size, z_size), dtype=np.float32)

    # 拆分块体尺寸（nx:X方向，ny:Y方向，nz:Z方向）
    nx, ny, nz = block_size
    # 提取边界参数
    x_start, x_end = Xbound
    y_start, y_end = Ybound
    z_start, z_end = Zbound  # z_start=上方块体外边界，z_end=下方块体外边界

    # 关键断言：确保物性列表能提供5个唯一值（无放回抽取）
    assert len(density_list) >= 5, "密度列表长度需≥5，保证5个块体各取不同值"
    assert len(magnetization_list) >= 5, "磁化列表长度需≥5，保证5个块体各取不同值"

    # ========== Z轴边界核心验证（适配双向生成规则） ==========
    # 上方块体范围：z_start → z_start + nz（向下生成）
    z_upper_s = z_start
    z_upper_e = z_start + nz
    # 下方块体范围：z_end - nz → z_end（向上生成）
    z_lower_s = z_end - nz
    z_lower_e = z_end
    # 验证1：上下块体不重叠，且间隔≥gap
    min_z_gap = z_lower_s - z_upper_e
    assert min_z_gap >= gap, f"Z轴块体间隔不足！需至少{gap}，当前仅{min_z_gap}（上下块体重叠/无间隔）"
    # 验证2：块体不越界（Z轴整体范围0~24）
    assert z_upper_e <= z_size, f"上方块体越界！结束位置{z_upper_e}超过Z轴最大尺寸{z_size}"
    assert z_lower_s >= 0, f"下方块体越界！起始位置{z_lower_s}小于Z轴最小尺寸0"
    # 验证3：XY方向容纳块体
    assert (x_end - x_start) >= nx, f"X边界不足，需至少容纳{nx}大小块体（X方向）"
    assert (y_end - y_start) >= ny, f"Y边界不足，需至少容纳{ny}大小块体（Y方向）"

    # 1. 物性处理：无放回抽取5个唯一值 + 升序排序（小→大，浅→深赋值）
    density_5 = sorted(random.sample(density_list, 5))  # [最小, 次小, 中值, 次大, 最大]
    magnetization_5 = sorted(random.sample(magnetization_list, 5))
    # 提取中心块体的中值（固定为排序后索引2）
    density_mid = density_5[2]
    magnetization_mid = magnetization_5[2]

    # 2. 定义5个独立块体（4四角+1中心）
    block_list = []
    # 四角块体XY起始点
    corner_xy_starts = [
        (x_start, y_start),  # 四角1
        (x_start, y_end - ny),  # 四角2
        (x_end - nx, y_start),  # 四角3
        (x_end - nx, y_end - ny)  # 四角4
    ]

    for idx in range(4):
        x_s, y_s = corner_xy_starts[idx]
        x_e = x_s + nx
        y_e = y_s + ny
        # 四角块体：上方（浅部）=z_start向下生成，下方（深部）=z_end向上生成
        block_list.append({
            "id": idx,
            "type": "corner",
            "x_range": (x_s, x_e),
            "y_range": (y_s, y_e),
            "z_upper": (z_upper_s, z_upper_e),  # 上方块体：z_start → z_start+nz（向下）
            "z_lower": (z_lower_s, z_lower_e),  # 下方块体：z_end-nz → z_end（向上）
            "is_density_upper": random.choice([True, False])  # 随机确定上方赋密度/磁化
        })

    # 中心同源块体（位于上下块体之间的中间深度，赋值中值）
    # 中心块体Z范围：上下块体间隔的中间位置
    center_z_s = (z_upper_e + gap + z_lower_s - gap) // 2 - nz // 2
    center_z_e = center_z_s + nz
    # 确保中心块体不越界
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

    # 3. 物性赋值（严格遵循：上方=小值、下方=大值，5个值无放回用完）
    ## 3.1 四角块体赋值（使用最小/次小/次大/最大，无重复）
    shallow_vals_dens = [density_5[0], density_5[1]]  # 上方（浅）=小值
    deep_vals_dens = [density_5[3], density_5[4]]  # 下方（深）=大值
    shallow_vals_mag = [magnetization_5[0], magnetization_5[1]]
    deep_vals_mag = [magnetization_5[3], magnetization_5[4]]
    # 打乱顺序（随机分配但值不重复）
    random.shuffle(shallow_vals_dens)
    random.shuffle(deep_vals_dens)
    random.shuffle(shallow_vals_mag)
    random.shuffle(deep_vals_mag)

    for i, block in enumerate(block_list[:4]):  # 处理4个四角块体
        x_s, x_e = block["x_range"]
        y_s, y_e = block["y_range"]
        z_s_upper, z_e_upper = block["z_upper"]
        z_s_lower, z_e_lower = block["z_lower"]

        if block["is_density_upper"]:
            # 上方块体=密度（小值），下方块体=磁化（大值）
            dens_upper = shallow_vals_dens[i % 2]
            mag_lower = deep_vals_mag[i % 2]
            density_model[x_s:x_e, y_s:y_e, z_s_upper:z_e_upper] = dens_upper
            magnetization_model[x_s:x_e, y_s:y_e, z_s_lower:z_e_lower] = mag_lower
        else:
            # 上方块体=磁化（小值），下方块体=密度（大值）
            mag_upper = shallow_vals_mag[i % 2]
            dens_lower = deep_vals_dens[i % 2]
            magnetization_model[x_s:x_e, y_s:y_e, z_s_upper:z_e_upper] = mag_upper
            density_model[x_s:x_e, y_s:y_e, z_s_lower:z_e_lower] = dens_lower

    ## 3.2 中心块体赋值（固定中值，用完最后一个值）
    center_block = block_list[4]
    x_s, x_e = center_block["x_range"]
    y_s, y_e = center_block["y_range"]
    z_s, z_e = center_block["z_range"]
    density_model[x_s:x_e, y_s:y_e, z_s:z_e] = density_mid
    magnetization_model[x_s:x_e, y_s:y_e, z_s:z_e] = magnetization_mid

    # 验证：确保5个物性值全被使用
    used_dens = np.unique(density_model[density_model != 0])
    used_mag = np.unique(magnetization_model[magnetization_model != 0])
    assert len(used_dens) == 5, f"密度值未用完！仅使用了{len(used_dens)}个，需使用5个"
    assert len(used_mag) == 5, f"磁化值未用完！仅使用了{len(used_mag)}个，需使用5个"

    return density_model, magnetization_model


import random
import numpy as np

def synthesize_gm_model_RW(
        density_list,
        magnetization_list,
        block_size=(7, 7, 7),
        random_seed=42,
        Xbound=None,  # [x_start, x_end]：X方向有效边界（块体不能超出此范围）
        Ybound=None,  # [y_start, y_end]：Y方向有效边界
        Zbound=None,  # [z_start, z_end]：Z方向有效边界（块体不能超出此范围）
        gap=1,
        walk_step_length=1,  # 随机游走每步移动步长
        walk_steps=0,  # 每个初始块体的游走步数（0=不游走）
        pad=5,  # 新增：默认边界的填充值，用于计算[pad, 总尺寸-pad]的默认边界
):
    # ========== 完全保留原代码：边界初始化逻辑 ==========
    Xbound = Xbound if Xbound is not None else [pad, 56 - pad]
    Ybound = Ybound if Ybound is not None else [pad, 64 - pad]
    Zbound = Zbound if Zbound is not None else [pad, 24 - pad]

    # 固定随机种子（核心：保证形态完全复现，和原代码一致）
    random.seed(random_seed)
    np.random.seed(random_seed)

    # 初始化模型（原代码参数不变）
    x_size, y_size, z_size = 56, 64, 24
    density_model = np.zeros((x_size, y_size, z_size), dtype=np.float32)
    magnetization_model = np.zeros((x_size, y_size, z_size), dtype=np.float32)

    # 拆分块体尺寸+提取边界（原代码逻辑不变）
    nx, ny, nz_block = block_size
    x_bound_start, x_bound_end = Xbound
    y_bound_start, y_bound_end = Ybound
    z_bound_start, z_bound_end = Zbound

    # ========== 新增：定义Z方向分割线，确保upper/lower完全不重合 ==========
    split_z = z_size // 2  # Z方向分割点：24//2=12
    # upper模型最大Z边界（块体结束位置≤12）
    upper_z_max = split_z
    # lower模型最小Z边界（块体起始位置≥13）
    lower_z_min = split_z + 1

    # ========== 完全保留原代码：Z轴块体范围+边界验证 ==========
    z_upper_s = z_bound_start
    z_upper_e = z_bound_start + nz_block
    z_lower_s = z_bound_end - nz_block
    z_lower_e = z_bound_end

    # 1. 物性处理：保留原代码采样+排序逻辑（保证中心值不变，形态相关随机逻辑不变）
    density_5 = sorted(random.sample(density_list, 5))  # [最小, 次小, 中值, 次大, 最大] 原逻辑不变
    magnetization_5 = sorted(random.sample(magnetization_list, 5))
    density_mid = density_5[4]  # 中心值不变
    magnetization_mid = magnetization_5[0]

    # ========== 仅修改此处：取值规则（不影响形态） ==========
    # 四角物性：提取非中心值 + 倒序（大值在前），不额外打乱
    # 密度：非中心值倒序 → [最大, 次大, 次小, 最小]，下方块体优先取大值
    # dens_corner_vals = density_5[:2] + density_5[3:]
    dens_corner_vals = density_5[:4]
    dens_corner_vals = sorted(dens_corner_vals, reverse=True)
    # print(dens_corner_vals)

    # 磁化：非中心值倒序 → [最大, 次大, 次小, 最小]，下方块体优先取大值
    # mag_corner_vals = magnetization_5[:2] + magnetization_5[3:]
    mag_corner_vals = magnetization_5[1:]
    mag_corner_vals = sorted(mag_corner_vals, reverse=True)
    # print(mag_corner_vals)


    # 2. 定义块体（完全保留原代码逻辑：四角XY位置+is_density_upper随机选择 → 形态不变）
    block_list = []
    corner_xy_starts = [  # 原代码四角位置不变
        (x_bound_start, y_bound_start),
        (x_bound_start, y_bound_end - ny),
        (x_bound_end - nx, y_bound_start),
        (x_bound_end - nx, y_bound_end - ny)
    ]

    for idx in range(4):
        x_s, y_s = corner_xy_starts[idx]
        x_e = x_s + nx
        y_e = y_s + ny
        # 完全保留原代码：is_density_upper随机逻辑（种子固定，结果和原代码完全一致）
        block_list.append({
            "id": idx,
            "type": "corner",
            "x_range": (x_s, x_e),
            "y_range": (y_s, y_e),
            "z_upper": (z_upper_s, z_upper_e),
            "z_lower": (z_lower_s, z_lower_e),
            "is_density_upper": random.choice([True, False])  # 原逻辑不变，形态不变
        })

    # 中心块体（完全保留原代码位置计算逻辑 → 位置和原代码一致）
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

    # 3. 物性赋值（核心：仅改取值方式，保留原代码块体关联逻辑 → 形态不变）
    block_properties = []
    for i, block in enumerate(block_list[:4]):
        x_s, x_e = block["x_range"]
        y_s, y_e = block["y_range"]
        z_s_upper, z_e_upper = block["z_upper"]
        z_s_lower, z_e_lower = block["z_lower"]

        if block["is_density_upper"]:
            # 原逻辑不变，仅改取值：下方磁化取大值（pop(0)），上方密度取小值（pop()）
            dens_upper = dens_corner_vals.pop()  # 弹出末尾小值 → 上方密度
            mag_lower = mag_corner_vals.pop(0)   # 弹出开头大值 → 下方磁化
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
            # 原逻辑不变，仅改取值：下方密度取大值（pop(0)），上方磁化取小值（pop()）
            mag_upper = mag_corner_vals.pop()    # 弹出末尾小值 → 上方磁化
            dens_lower = dens_corner_vals.pop(0) # 弹出开头大值 → 下方密度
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

    # 中心块体赋值（完全保留原代码 → 位置+物性都不变）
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

    # ========== 核心修改：限制upper/lower的Z游走范围，确保完全不重合 ==========
    if walk_steps > 0:
        move_directions = [(-1, 0, 0), (1, 0, 0),
                           (0, -1, 0), (0, 1, 0),
                           (0, 0, -1), (0, 0, 1)]

        for prop in block_properties:
            if prop["type"] == "corner":
                # 1. Upper块体游走：仅在Z∈[0, split_z]（0-12）内，且满足原边界限制
                x_s, y_s, z_s, x_e, y_e, z_e = prop["upper_pos"]
                current_x, current_y, current_z = x_s, y_s, z_s
                upper_val = prop["upper_val"]
                model_upper = density_model if prop["is_density_upper"] else magnetization_model

                for _ in range(walk_steps):
                    dx, dy, dz = random.choice(move_directions)  # 种子固定，方向和原代码一致
                    new_x = current_x + dx * walk_step_length
                    new_y = current_y + dy * walk_step_length
                    new_z = current_z + dz * walk_step_length

                    # ========== 修改1：限制upper的Z游走范围 ==========
                    # X/Y边界：保留原限制
                    new_x = max(x_bound_start, min(new_x, x_bound_end - nx))
                    new_y = max(y_bound_start, min(new_y, y_bound_end - ny))
                    # Z边界：仅在[z_bound_start, upper_z_max - nz_block]（块体结束≤12）
                    new_z = max(z_bound_start, min(new_z, upper_z_max - nz_block))
                    # 计算块体结束位置，确保≤12
                    new_x_e = new_x + nx
                    new_y_e = new_y + ny
                    new_z_e = new_z + nz_block

                    model_upper[new_x:new_x_e, new_y:new_y_e, new_z_e - nz_block:new_z_e] = upper_val
                    current_x, current_y, current_z = new_x, new_y, new_z

                # 2. Lower块体游走：仅在Z∈[lower_z_min, z_size]（13-24）内，且满足原边界限制
                x_s, y_s, z_s, x_e, y_e, z_e = prop["lower_pos"]
                current_x, current_y, current_z = x_s, y_s, z_s
                lower_val = prop["lower_val"]
                model_lower = magnetization_model if prop["is_density_upper"] else density_model

                for _ in range(walk_steps):
                    dx, dy, dz = random.choice(move_directions)  # 种子固定，方向和原代码一致
                    new_x = current_x + dx * walk_step_length
                    new_y = current_y + dy * walk_step_length
                    new_z = current_z + dz * walk_step_length

                    # ========== 修改2：限制lower的Z游走范围 ==========
                    # X/Y边界：保留原限制
                    new_x = max(x_bound_start, min(new_x, x_bound_end - nx))
                    new_y = max(y_bound_start, min(new_y, y_bound_end - ny))
                    # Z边界：仅在[lower_z_min, z_bound_end - nz_block]（块体起始≥13）
                    new_z = max(lower_z_min, min(new_z, z_bound_end - nz_block))
                    # 计算块体结束位置，确保≥13
                    new_x_e = new_x + nx
                    new_y_e = new_y + ny
                    new_z_e = new_z + nz_block

                    model_lower[new_x:new_x_e, new_y:new_y_e, new_z_e - nz_block:new_z_e] = lower_val
                    current_x, current_y, current_z = new_x, new_y, new_z

            else:  # 中心块体游走（原代码逻辑完全不变）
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

def synthesize_gm_model_RW_centre(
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
        shared_walk_steps=0,  # 新增：共享前x步游走形态
):
    # 边界初始化逻辑
    Xbound = Xbound if Xbound is not None else [pad, 56 - pad]
    Ybound = Ybound if Ybound is not None else [pad, 64 - pad]
    Zbound = Zbound if Zbound is not None else [pad, 24 - pad]

    # 固定随机种子
    random.seed(random_seed)
    np.random.seed(random_seed)

    # 初始化模型
    x_size, y_size, z_size = 56, 64, 24
    density_model = np.zeros((x_size, y_size, z_size), dtype=np.float32)
    magnetization_model = np.zeros((x_size, y_size, z_size), dtype=np.float32)

    # 拆分块体尺寸+提取边界
    nx, ny, nz_block = block_size
    x_bound_start, x_bound_end = Xbound
    y_bound_start, y_bound_end = Ybound
    z_bound_start, z_bound_end = Zbound

    # 物性处理：保留原采样逻辑
    density_5 = sorted(random.sample(density_list, 5))
    magnetization_5 = sorted(random.sample(magnetization_list, 5))
    density_mid = density_5[4]
    magnetization_mid = magnetization_5[0]

    # 仅保留中心块体定义
    block_list = []
    center_z_s = (z_bound_start + z_bound_end - nz_block) // 2
    center_z_s = max(z_bound_start, min(center_z_s, z_bound_end - nz_block))
    center_z_e = center_z_s + nz_block
    center_x_s = (x_bound_start + x_bound_end - nx) // 2
    center_x_e = center_x_s + nx
    center_y_s = (y_bound_start + y_bound_end - ny) // 2
    center_y_e = center_y_s + ny
    block_list.append({
        "id": 0,
        "type": "center",
        "x_range": (center_x_s, center_x_e),
        "y_range": (center_y_s, center_y_e),
        "z_range": (center_z_s, center_z_e),
        "is_homologous": True
    })

    # 仅保留中心块体物性赋值
    block_properties = []
    center_block = block_list[0]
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

    # 修改后的游走逻辑：共享前x步，之后独立游走
    if walk_steps > 0:
        move_directions = [(-1, 0, 0), (1, 0, 0),
                           (0, -1, 0), (0, 1, 0),
                           (0, 0, -1), (0, 0, 1)]

        for prop in block_properties:
            if prop["type"] == "center":
                x_s, y_s, z_s, x_e, y_e, z_e = prop["init_pos"]
                # 分别初始化密度和磁化的当前位置
                dens_current = [x_s, y_s, z_s]
                mag_current = [x_s, y_s, z_s]
                dens_val = prop["dens_val"]
                mag_val = prop["mag_val"]

                # 前shared_walk_steps步：共享游走形态
                actual_shared = min(shared_walk_steps, walk_steps)
                for _ in range(actual_shared):
                    dx, dy, dz = random.choice(move_directions)
                    # 同步更新密度和磁化的位置
                    for idx, (curr, step, bound_start, bound_end) in enumerate(zip(
                            dens_current,
                            [dx, dy, dz],
                            [x_bound_start, y_bound_start, z_bound_start],
                            [x_bound_end - nx, y_bound_end - ny, z_bound_end - nz_block]
                    )):
                        new_pos = curr + step * walk_step_length
                        new_pos = max(bound_start, min(new_pos, bound_end))
                        dens_current[idx] = new_pos
                        mag_current[idx] = new_pos

                    # 同步赋值
                    nx_curr, ny_curr, nz_curr = dens_current
                    density_model[nx_curr:nx_curr+nx, ny_curr:ny_curr+ny, nz_curr:nz_curr+nz_block] = dens_val
                    magnetization_model[nx_curr:nx_curr+nx, ny_curr:ny_curr+ny, nz_curr:nz_curr+nz_block] = mag_val

                # 剩余步数：独立游走
                remaining_steps = walk_steps - actual_shared
                for _ in range(remaining_steps):
                    # 密度块独立游走
                    dx_d, dy_d, dz_d = random.choice(move_directions)
                    for idx, (curr, step, bound_start, bound_end) in enumerate(zip(
                            dens_current,
                            [dx_d, dy_d, dz_d],
                            [x_bound_start, y_bound_start, z_bound_start],
                            [x_bound_end - nx, y_bound_end - ny, z_bound_end - nz_block]
                    )):
                        new_pos = curr + step * walk_step_length
                        new_pos = max(bound_start, min(new_pos, bound_end))
                        dens_current[idx] = new_pos
                    nx_d, ny_d, nz_d = dens_current
                    density_model[nx_d:nx_d+nx, ny_d:ny_d+ny, nz_d:nz_d+nz_block] = dens_val

                    # 磁化块独立游走
                    dx_m, dy_m, dz_m = random.choice(move_directions)
                    for idx, (curr, step, bound_start, bound_end) in enumerate(zip(
                            mag_current,
                            [dx_m, dy_m, dz_m],
                            [x_bound_start, y_bound_start, z_bound_start],
                            [x_bound_end - nx, y_bound_end - ny, z_bound_end - nz_block]
                    )):
                        new_pos = curr + step * walk_step_length
                        new_pos = max(bound_start, min(new_pos, bound_end))
                        mag_current[idx] = new_pos
                    nx_m, ny_m, nz_m = mag_current
                    magnetization_model[nx_m:nx_m+nx, ny_m:ny_m+ny, nz_m:nz_m+nz_block] = mag_val

    return density_model, magnetization_model

def preds_to_property(preds, prop_list, threshold=0.5):
    """
    多二分类sigmoid输出 → 3D物性矩阵（正确版）
    核心逻辑：每个通道对应1个类别，通道内值>阈值则为该类物性，背景=0
    :param preds: 模型输出张量，shape=(B, num_classes, nx, ny, nz)（支持任意batchsize）
    :param prop_list: 物性列表（按通道顺序，如[0.4,0.5,0.6,0.7,0.8]）
    :param threshold: 概率阈值，>0.5视为该类有效
    :return: 3D物性矩阵，shape=(nx, ny, nz)（batch=1时）；若batch>1则为(B, nx, ny, nz)
    """
    # 1. 转numpy + 兼容GPU/CPU（保留batch维度）
    preds_np = preds.cpu().numpy()  # (B, num_classes, nx, ny, nz)
    B, num_classes, nx, ny, nz = preds_np.shape

    # 2. 初始化物性矩阵（背景=0）
    prop_mat = np.zeros((B, nx, ny, nz), dtype=np.float32)

    # 3. 核心：按通道（类别）匹配物性值（每个通道独立判断）
    for b in range(B):  # 遍历batch
        for c in range(num_classes):  # 遍历每个类别通道（0=0.4,1=0.5...）
            # 找到该通道中概率>阈值的位置，赋值对应物性值
            mask = preds_np[b, c] > threshold  # (nx, ny, nz)，该类的有效位置
            prop_mat[b, mask] = prop_list[c]

    # 4. 若batchsize=1，去除batch维度（适配你的场景）
    if B == 1:
        prop_mat = prop_mat.squeeze(0)  # (nx, ny, nz)

    return prop_mat
# 值替换，不累加
def preds_to_property_tensor(preds, prop_list, threshold=0.5):
    """
    多二分类sigmoid输出 → 3D物性矩阵（CUDA Tensor版，修复zeros参数错误）
    :param preds: 模型输出张量，shape=(B, num_classes, nx, ny, nz)（CUDA Tensor）
    :param prop_list: 物性列表（如[0.4,0.5,0.6,0.7,0.8]）
    :param threshold: 概率阈值，>0.5视为该类有效
    :return: 物性矩阵Tensor，shape=(nx, ny, nz)（B=1时）或(B, nx, ny, nz)（CUDA Tensor）
    """
    # 1. 严格校验输入（确保是Tensor且在CUDA上）
    assert isinstance(preds, torch.Tensor), "preds必须是PyTorch Tensor类型"
    device = preds.device  # 获取preds的设备（如cuda:0，torch.device类型）

    # 2. 获取维度信息（拆分为明确的size参数）
    B, num_classes, nx, ny, nz = preds.shape
    prop_mat_size = (B, nx, ny, nz)  # 明确size元组

    # 3. 初始化物性矩阵（严格按PyTorch规范传参）
    prop_mat = torch.zeros(
        size=prop_mat_size,  # size为关键字参数，传元组
        dtype=torch.float32,  # dtype关键字参数
        device=device  # device关键字参数（torch.device类型）
    )

    # 4. 转换物性列表为CUDA Tensor（避免循环内重复创建）
    prop_tensor = torch.tensor(prop_list, dtype=torch.float32, device=device)

    # 5. 核心：按通道匹配物性值（全程Tensor操作）
    for b in range(B):
        for c in range(num_classes):
            # 生成布尔掩码（CUDA Tensor）
            mask = preds[b, c] > threshold  # shape=(nx, ny, nz)
            # 赋值对应物性值（仅mask为True的位置）
            prop_mat[b, mask] = prop_tensor[c]

    # 6. 去除batch维度（B=1时）
    if B == 1:
        prop_mat = prop_mat.squeeze(0)

    return prop_mat
# 值累加
def preds_to_property_tensor_normalizedsum(preds, prop_list, background_val=0.0, prob_threshold=0.1):
    """
    多二分类sigmoid输出 → 3D物性矩阵（修复梯度版本）
    :param preds: 模型输出张量，shape=(B, num_classes, nx, ny, nz)（已做Sigmoid，0-1概率）
    :param prop_list: 物性列表（如[0.4,0.5,0.6,0.7,0.8]）
    :param background_val: 背景物性值，默认0.0
    :param prob_threshold: 极小概率过滤阈值，默认1e-3
    :return: 物性矩阵Tensor，shape=(nx, ny, nz)（B=1时）或(B, nx, ny, nz)
    """
    assert isinstance(preds, torch.Tensor), "preds必须是PyTorch Tensor类型"
    device = preds.device
    B = preds.shape[0]

    # 物性张量扩展（适配广播）
    prop_tensor = torch.tensor(prop_list, dtype=torch.float32, device=device)
    prop_tensor = prop_tensor.unsqueeze(0).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

    # --- 关键修正：将 background_val 转换为张量 ---
    background_tensor = torch.tensor(background_val, dtype=torch.float32, device=device)

    # 核心流程
    preds_filtered = torch.where(preds > prob_threshold, preds, 0.0)
    pred_sum = preds_filtered.sum(dim=1, keepdim=True)
    valid_mask = pred_sum > 0

    preds_norm = preds_filtered / torch.where(valid_mask, pred_sum, 1.0)

    prop_mat = (preds_norm * prop_tensor).sum(dim=1)

    # --- 使用张量版本的 background_val ---
    prop_mat = torch.where(valid_mask.squeeze(1), prop_mat, background_tensor)

    if B == 1:
        prop_mat = prop_mat.squeeze(0)

    return prop_mat

# 概率最大的物性为格子物性
def preds_to_property_max_prob(preds, prop_list, prob_threshold=0.5):
    """
    通过选择概率最高的类别来转换为物性值。
    """
    # 1. 找到每个体素概率最高的那个通道的索引
    max_probs, max_indices = torch.max(preds, dim=1)

    # 2. 创建一个和输入形状相同的物性张量
    # prop_list_tensor = torch.tensor(prop_list, dtype=preds.dtype, device=preds.device)
    # prop_mat = prop_list_tensor[max_indices] # 直接用索引获取物性值

    # 更灵活的方式，允许处理背景
    prop_mat = torch.zeros_like(max_probs, dtype=preds.dtype, device=preds.device)
    prop_list_tensor = torch.tensor(prop_list, dtype=preds.dtype, device=preds.device)

    # 3. 只对概率超过阈值的体素，赋予其最高概率对应的物性值
    for i in range(len(prop_list)):
        mask = (max_indices == i) & (max_probs > prob_threshold)
        prop_mat[mask] = prop_list_tensor[i] * max_probs[mask]
    prop_mat = prop_mat.squeeze(0)
    return prop_mat

# pre (16*32*32)错误，应为(1*16*32*32)
# tru (16*32*32)
# pre (1,64,48,32) tru (1,64,48,32)
# 损失函数思路，使用diceloss的语义分割能力划定前景区域，为前景区域内回归任务的MSELoss值进行加权
# .view(1, -1)：.view() 操作将张量重新塑造为一个行数为 1，列数自动推断的二维张量。
# ！！！注意：diceloss只适用于二分类，即当tru模型为0，1时，当tru模型不为0，1时，.sum()计算会出错！！！
# ！！！需要对模型m进行归一化！！！
def DiceLoss(pre, tru):
    smooth = 1e-6
    num = pre.size(0) # num = batch_size # num = pre.size(0)
    m_pre = pre.view(num, -1)  # flatten整形 # m_pre = pre.view(num, -1)
    m_tru = tru.view(num, -1)  # flatten整形 # m_tru = tru.view(num, -1)
    intersection = (m_pre * m_tru).sum() + smooth
    union = m_pre.sum() + m_tru.sum() + smooth
    loss = 1 - 2 * intersection / union
    return loss


def DiceLoss_per_sample(pre, tru):
    """单通道、单样本的DiceLoss（每个样本单独计算）"""
    smooth = 1e-6
    # 这里不再用batch_size展平，而是保留样本维度：(batch_size, 像素数)
    m_pre = pre.view(pre.size(0), -1)  # 形状：(batch_size, 像素数)
    m_tru = tru.view(tru.size(0), -1)

    # 对每个样本单独计算intersection和union（dim=1是像素维度）
    intersection = (m_pre * m_tru).sum(dim=1) + smooth
    union = m_pre.sum(dim=1) + m_tru.sum(dim=1) + smooth

    # 每个样本的DiceLoss，返回形状：(batch_size,)
    loss_per_sample = 1 - 2 * intersection / union
    return loss_per_sample


def Multi_binary_dice_loss(pre, tru):
    """多通道二分类损失：先按【样本+通道】算Dice，再样本平均→通道平均"""
    loss_list = []
    # 遍历每个通道
    for c in range(pre.shape[1]):
        # 每个通道下，计算每个样本的DiceLoss
        loss_per_sample_channel = DiceLoss_per_sample(pre[:, c], tru[:, c])
        # 该通道的损失 = 所有样本的DiceLoss平均值
        loss_channel = loss_per_sample_channel.mean()
        loss_list.append(loss_channel)
    # 总损失 = 所有通道的损失平均值
    return torch.mean(torch.stack(loss_list))

def stable_dice_bce_loss(pre_logits, tru, smooth=1e-6, dice_weight=0.5):
    """
    一个稳定的、结合了Dice Loss和BCE Loss的组合损失函数（函数形式）。

    它期望模型的输出是未经激活的原始值（logits），而不是概率。
    这使得它在数值上非常稳定，并且可以安全地与自动混合精度训练（AMP）一起使用。

    Args:
        pre_logits (torch.Tensor): 模型的原始输出，形状为 (B, C, D, H, W)。
        tru (torch.Tensor): 真实的one-hot标签，形状为 (B, C, D, H, W)。
        smooth (float, optional): 用于Dice Loss计算的平滑项，防止除以零。默认为 1e-6。
        dice_weight (float, optional): Dice Loss在总损失中的权重。BCE Loss的权重将是 (1 - dice_weight)。默认为 0.5。

    Returns:
        torch.Tensor: 计算出的标量总损失。
    """
    # 1. 将模型的logits输出通过Sigmoid转换为概率
    p = torch.sigmoid(pre_logits)

    # 2. 计算Dice Loss部分
    # 先在空间维度(D, H, W)上求和，这是最稳定的计算方式
    intersection = (p * tru).sum(dim=[2, 3, 4])
    union = p.sum(dim=[2, 3, 4]) + tru.sum(dim=[2, 3, 4])

    # 计算每个样本、每个通道的Dice系数
    dice = (2. * intersection + smooth) / (union + smooth).clamp_min(smooth)

    # 计算Dice Loss并在所有样本和通道上取平均
    dice_loss = 1. - dice.mean()

    # 3. 计算BCE Loss部分
    # 使用 F.binary_cross_entropy_with_logits，它直接接收logits，数值最稳定
    bce_loss = F.binary_cross_entropy_with_logits(pre_logits, tru, reduction='mean')

    # 4. 组合两个损失
    total_loss = dice_weight * dice_loss + (1 - dice_weight) * bce_loss

    return total_loss

def MultiDiceloss(pre, tru):
    """
    多分类DiceLoss：pred为模型输出（B, C, D, H, W），target为one-hot标签（B, C, D, H, W）
    """
    smooth = 1e-6
    # pred = torch.exp(pre)  # 若模型输出是log_softmax，先转成概率
    pred = pre
    intersection = torch.sum(pred * tru, dim=(2, 3, 4))  # 按通道计算交并集
    union = torch.sum(pred + tru, dim=(2, 3, 4))
    dice = (2 * intersection + smooth) / (union + smooth)
    return 1 - torch.mean(dice)  # 平均所有通道的Dice系数

def DiceLoss_re(pre, tru):
    # print('pre形状', pre.shape)
    # print('tru形状', tru.shape)
    smooth = 1e-6
    num = pre.size(0) # num = batch_size # num = pre.size(0)
    # print('num',num)
    m_pre = pre.reshape(num, -1)  # flatten整形，为(512,98304) # m_pre = pre.view(num, -1)
    # print('m_pre形状', m_pre.shape)
    m_tru = tru.reshape(num, -1)  # flatten整形，为(512,98304) # m_tru = tru.view(num, -1)
    # print('m_tru形状', m_tru.shape)
    intersection = (m_pre * m_tru).sum() + smooth
    # print(intersection)
    union = m_pre.sum() + m_tru.sum() + smooth
    # print(union)
    loss = 1 - 2 * intersection / union
    return loss

def Dice(pre, tru):
    # print('pre形状', pre.shape)
    # print('tru形状', tru.shape)
    smooth = 1e-6
    num = pre.size(0) # num = batch_size # num = pre.size(0)
    # print('num',num)
    m_pre = pre.view(num, -1)  # flatten整形，为(512,98304) # m_pre = pre.view(num, -1)
    # print('m_pre形状', m_pre.shape)
    m_tru = tru.view(num, -1)  # flatten整形，为(512,98304) # m_tru = tru.view(num, -1)
    # print('m_tru形状', m_tru.shape)
    intersection = (m_pre * m_tru).sum() + smooth
    # print(intersection)
    union = m_pre.sum() + m_tru.sum() + smooth
    # print(union)
    dice = 2 * intersection / union
    return dice

def Dice_re(pre, tru):
    # print('pre形状', pre.shape)
    # print('tru形状', tru.shape)
    smooth = 1e-6
    num = pre.shape[0] # num = batch_size # num = pre.size(0)
    # print('num',num)
    m_pre = pre.reshape(num, -1)  # flatten整形，为(512,98304) # m_pre = pre.view(num, -1)
    # print('m_pre形状', m_pre.shape)
    m_tru = tru.reshape(num, -1)  # flatten整形，为(512,98304) # m_tru = tru.view(num, -1)
    # print('m_tru形状', m_tru.shape)
    intersection = (m_pre * m_tru).sum() + smooth
    # print(intersection)
    union = m_pre.sum() + m_tru.sum() + smooth
    # print(union)
    dice = 2 * intersection / union
    return dice


def body_smooth_loss(current_model):
    """
    形态一致性约束：惩罚离群体素，保证地质体空间连续性
    参数:
        current_model: 从5维输出中切片的单通道3维张量（形状=[D, H, W] → [56, 64, 24]）
                       其中D=深度(56)、H=高度(64)、W=宽度(24)
    返回:
        smooth_loss: 空间连续性惩罚损失（标量）
    """
    # 严格校验输入维度：必须是3维（D,H,W），匹配pre_m_grav[0,c]的形状
    if current_model.dim() != 3:
        raise ValueError(f"输入需为3维张量（D,H,W），当前维度：{current_model.dim()}，形状：{current_model.shape}")

    # 定义Pad参数：3维张量pad顺序=(W左, W右, H上, H下, D前, D后)，各方向双侧补0，保证梯度计算完整
    # 深度方向（D）：前后各补1层0，覆盖边界体素
    pad_d = (0, 0, 0, 0, 1, 1)  # W/H不补，D前+后各补1
    padded_d = F.pad(current_model, pad_d, mode='constant', value=0)
    # 深度方向双向梯度（前向+后向）：惩罚所有方向的梯度突变
    grad_d_forward = torch.abs(padded_d[1:-1, :, :] - current_model)  # D+1 - D
    grad_d_backward = torch.abs(current_model - padded_d[:-2, :, :])  # D - D-1
    grad_d = grad_d_forward + grad_d_backward  # 双向梯度求和，惩罚更全面

    # 高度方向（H）：上下各补1行0
    pad_h = (0, 0, 1, 1, 0, 0)  # W/D不补，H上+下各补1
    padded_h = F.pad(current_model, pad_h, mode='constant', value=0)
    grad_h_forward = torch.abs(padded_h[:, 1:-1, :] - current_model)  # H+1 - H
    grad_h_backward = torch.abs(current_model - padded_h[:, :-2, :])  # H - H-1
    grad_h = grad_h_forward + grad_h_backward

    # 宽度方向（W）：左右各补1列0
    pad_w = (1, 1, 0, 0, 0, 0)  # H/D不补，W左+右各补1
    padded_w = F.pad(current_model, pad_w, mode='constant', value=0)
    grad_w_forward = torch.abs(padded_w[:, :, 1:-1] - current_model)  # W+1 - W
    grad_w_backward = torch.abs(current_model - padded_w[:, :, :-2])  # W - W-1
    grad_w = grad_w_forward + grad_w_backward

    # 总梯度：三个方向梯度求和，均值放大100倍（保持你原有的惩罚权重）
    total_grad = grad_d + grad_h + grad_w
    smooth_loss = torch.mean(total_grad) * 100

    return smooth_loss

def expand_model_6dir(inversion_result, pad_counts, fixed_value, body_threshold=0.5):
    """
    修复padding参数错误，在原始尺寸（56×64×24）内独立控制六个方向的膨胀

    参数:
        inversion_result: 输入反演结果，形状必须为[56, 64, 24]
        pad_counts: 六方向膨胀体素数，元组格式：(左, 右, 上, 下, 前, 后)
        fixed_value: 膨胀区域的固定填充值
        body_threshold: 主体区域阈值
    """
    # 验证输入尺寸
    if inversion_result.shape != (56, 64, 24):
        raise ValueError(f"输入必须为(56, 64, 24)，当前形状: {inversion_result.shape}")
    if len(pad_counts) != 6:
        raise ValueError(f"pad_counts必须包含6个值，当前数量: {len(pad_counts)}")

    left, right, up, down, front, back = pad_counts
    D, H, W = inversion_result.shape  # D=56, H=64, W=24
    expanded_mask = (inversion_result > body_threshold).float().clone()

    # 辅助函数：沿指定轴进行单侧膨胀
    def expand_single_side(mask, axis, num_voxels, value=1.0):
        """沿指定轴的单侧膨胀（0=深度, 1=高度, 2=宽度）"""
        if num_voxels <= 0:
            return mask

        # 复制需要膨胀的边界层并堆叠
        boundary = torch.index_select(mask, axis, torch.tensor([0], device=mask.device))
        expanded_layers = [mask]
        for _ in range(num_voxels):
            # 每次膨胀都基于上一次的结果边界
            new_boundary = torch.index_select(expanded_layers[-1], axis, torch.tensor([0], device=mask.device))
            expanded_layers.insert(0, new_boundary * value)

        return torch.cat(expanded_layers, dim=axis)

    # 1. 深度方向膨胀（D轴）：前(front)和后(back)
    # 前向膨胀（沿深度轴起始方向）
    if front > 0:
        expanded_mask = expand_single_side(expanded_mask, axis=0, num_voxels=front)
        # 裁剪到原始尺寸（移除超出部分）
        expanded_mask = expanded_mask[:D, :, :]

    # 后向膨胀（沿深度轴结束方向）
    if back > 0:
        # 反转轴方向以复用单侧膨胀函数
        reversed_mask = torch.flip(expanded_mask, [0])
        expanded_reversed = expand_single_side(reversed_mask, axis=0, num_voxels=back)
        expanded_mask = torch.flip(expanded_reversed, [0])[-D:, :, :]

    # 2. 高度方向膨胀（H轴）：上(up)和下(down)
    if up > 0:
        expanded_mask = expand_single_side(expanded_mask, axis=1, num_voxels=up)
        expanded_mask = expanded_mask[:, :H, :]

    if down > 0:
        reversed_mask = torch.flip(expanded_mask, [1])
        expanded_reversed = expand_single_side(reversed_mask, axis=1, num_voxels=down)
        expanded_mask = torch.flip(expanded_reversed, [1])[:, -H:, :]

    # 3. 宽度方向膨胀（W轴）：左(left)和右(right)
    if left > 0:
        expanded_mask = expand_single_side(expanded_mask, axis=2, num_voxels=left)
        expanded_mask = expanded_mask[:, :, :W]

    if right > 0:
        reversed_mask = torch.flip(expanded_mask, [2])
        expanded_reversed = expand_single_side(reversed_mask, axis=2, num_voxels=right)
        expanded_mask = torch.flip(expanded_reversed, [2])[:, :, -W:]

    # 计算纯膨胀区域并填充固定值
    original_body = (inversion_result > body_threshold).float()
    pure_expand_region = (expanded_mask - original_body) > 0.5
    expanded_result = inversion_result.clone()
    expanded_result[pure_expand_region] = fixed_value

    return expanded_result

    # 1. 深度方向膨胀（D轴）：前(front)和后(back)
    # 前向膨胀（沿深度轴起始方向）
    if front > 0:
        expanded_mask = expand_single_side(expanded_mask, axis=0, num_voxels=front)
        # 裁剪到原始尺寸（移除超出部分）
        expanded_mask = expanded_mask[:D, :, :]

    # 后向膨胀（沿深度轴结束方向）
    if back > 0:
        # 反转轴方向以复用单侧膨胀函数
        reversed_mask = torch.flip(expanded_mask, [0])
        expanded_reversed = expand_single_side(reversed_mask, axis=0, num_voxels=back)
        expanded_mask = torch.flip(expanded_reversed, [0])[-D:, :, :]

    # 2. 高度方向膨胀（H轴）：上(up)和下(down)
    if up > 0:
        expanded_mask = expand_single_side(expanded_mask, axis=1, num_voxels=up)
        expanded_mask = expanded_mask[:, :H, :]

    if down > 0:
        reversed_mask = torch.flip(expanded_mask, [1])
        expanded_reversed = expand_single_side(reversed_mask, axis=1, num_voxels=down)
        expanded_mask = torch.flip(expanded_reversed, [1])[:, -H:, :]

    # 3. 宽度方向膨胀（W轴）：左(left)和右(right)
    if left > 0:
        expanded_mask = expand_single_side(expanded_mask, axis=2, num_voxels=left)
        expanded_mask = expanded_mask[:, :, :W]

    if right > 0:
        reversed_mask = torch.flip(expanded_mask, [2])
        expanded_reversed = expand_single_side(reversed_mask, axis=2, num_voxels=right)
        expanded_mask = torch.flip(expanded_reversed, [2])[:, :, -W:]

    # 计算纯膨胀区域并填充固定值
    original_body = (inversion_result > body_threshold).float()
    pure_expand_region = (expanded_mask - original_body) > 0.5
    expanded_result = inversion_result.clone()
    expanded_result[pure_expand_region] = fixed_value

    return expanded_result

def NSSE(m_pre, m_tru):
    sum1 = torch.sum(torch.pow(m_pre - m_tru, 2))
    sum2 = torch.sum(torch.pow(m_tru, 2))
    return sum1 / sum2

def MSE(m_pre, m_tru):
    return torch.mean(torch.pow(m_pre - m_tru, 2))

def SSE(m_pre, m_tru):
    return torch.sum(torch.pow(m_pre - m_tru, 2))

def RMSE(m_pre, m_tru):
    m_pre = torch.tensor(m_pre)
    m_tru = torch.tensor(m_tru)
    return torch.sqrt(torch.mean(torch.pow(m_pre - m_tru, 2)))

def RMSE_train(m_pre, m_tru):
    return torch.sqrt(torch.mean(torch.pow(m_pre - m_tru, 2)))

def HuberLoss(pred, true, delta=1.0):
    residual = torch.abs(pred - true)
    # 误差小：L2损失；误差大：L1损失
    loss = torch.where(residual < delta, 0.5 * residual **2, delta * (residual - 0.5 * delta))
    return loss.mean()


def MAE(m_pre, m_tru):
    m_pre = torch.tensor(m_pre)
    m_tru = torch.tensor(m_tru)
    # num = pre.size(0) # num = batch_size # num = pre.size(0)
    # m_pre = pre.view(num, -1)  # flatten整形，为(512,98304) # m_pre = pre.view(num, -1)
    # # print(m_pre.shape)
    # m_tru = tru.view(num, -1)  # flatten整形，为(512,98304) # m_tru = tru.view(num, -1)
    return torch.mean(torch.abs(m_pre - m_tru))


def MaxMin_Normalization(input):
    output = np.zeros_like(input)
    for i in range(len(input)):
        max = np.max(input[i])
        min = np.min(input[i])
        output[i] = (input[i] - min) / (max - min)
    return output


def Zscore_Normalization(input):
    output = np.zeros_like(input)
    for i in range(len(input)):
        mean = np.mean(input[i])
        std = np.std(input[i])
        output[i] = (input[i] - mean) / std
    return output


def Zscore_Normalization_Tra(input):
    output = np.zeros_like(input)
    mean = np.mean(input)
    std = np.std(input)
    for i in range(len(input)):
        output[i] = (input[i] - mean) / std
    return output, mean, std


def Zscore_Normalization_Val(input, mean, std):
    output = np.zeros_like(input)
    for i in range(len(input)):
        output[i] = (input[i] - mean) / std
    return output


def Zscore_Normalization_Tra_t(input):
    output = torch.zeros_like(input)
    mean = torch.mean(input)
    std = torch.std(input)
    for i in range(len(input)):
        output[i] = (input[i] - mean) / std
    return output, mean, std


def Zscore_Normalization_Val_t(input, mean, std):
    output = torch.zeros_like(input)
    for i in range(len(input)):
        output[i] = (input[i] - mean) / std
    return output

def Zscore_Normalization_label_Tra_t(input):
    output = torch.zeros_like(input)
    mean = torch.mean(input)
    std = torch.std(input)
    for i in range(len(input)):
        output[i] = (input[i] - mean) / std
    return output, mean, std

def Zscore_Normalization_label_Val_t(input, mean, std):
    output = torch.zeros_like(input)
    for i in range(len(input)):
        output[i] = (input[i] - mean) / std
    return output

def Zscore_label_Denormalization_t(input, mean, std):
    output = torch.zeros_like(input)
    for i in range(len(input)):
        output[i] = input[i] * std + mean  # 全空间反算，不截断任何值
    return output

class EarlyStop:
    def __init__(self, patience, threshold):
        self.patience = patience  # 设置耐心值，表示验证损失可以不改善的最大次数
        self.threshold = threshold  # 设置阈值，如果损失改善小于该值则认为没有改善
        self.counter = 0  # 初始化计数器为0
        self.stop = False  # 初始化早停标志为False
        self.best_loss = None  # 初始化最佳损失为None
        self.best_model = None  # 初始化最佳模型状态为None

    def __call__(self, val_loss, model):
        if self.best_loss is None:  # 如果最佳损失为None，说明是第一次调用
            self.best_loss = val_loss  # 将当前验证损失设为最佳损失
            self.best_model = model.state_dict()  # 保存模型的当前状态
        elif val_loss > self.best_loss + self.threshold:  # 如果当前验证损失误差增加超过阈值
            self.counter += 1  # 计数器加1
            if self.counter >= self.patience:  # 如果计数器达到耐心值
                self.stop = True  # 设置早停标志为True
                model.load_state_dict(self.best_model)  # 恢复模型到最佳状态
                print(self.counter)
        else:  # 如果验证损失改善了
            self.best_loss = val_loss  # 更新最佳损失
            self.best_model = model.state_dict()  # 保存模型的当前状态
            self.counter = 0  # 重置计数器

# 画密度三维图当输入异常为实测数据67*86的情况(尺寸不规则模型的情况)
magnetization = 39 # 27
density = 0.9*1000 # 0.6*1000
toleft, tobottom, width, height = 0.80, 0.35, 0.02, 0.4
azim1 = -150 # -225看后面，-135看前面
elev1 = 45
# azim = -135
# elev = 30
diag = [1.406, 1.606, 1, 1.5]
rect = [0.05, 0.05, 0.85, 0.85]
linewidth = 2.0
fontsize = '15'
grid = None
def Model_field_Jining_syn(m, w, type):
    magnetization = 27
    density = 0.6 * 1000
    easting, northing, depth = m.shape
    x, y, z = np.indices((easting, northing, depth))
    model = (x < 0) & (y < 0) & (z < 0)
    colorvalues = np.empty(m.shape, dtype=object)
    if type == 'grav':
        mycolormap = plt.get_cmap('Reds')
        for i in range(easting):
            for j in range(northing):
                for k in range(depth):
                    if m[i][j][k] >= w:
                        cube = (x > i - 1) & (x <= i) & (y > j - 1) & (y <= j) & (z > k - 1) & (z <= k)
                        # print(m[i][j][k]/1)
                        tempcolor = mycolormap(m[i][j][k] / density)
                        colorreal = (tempcolor[0], tempcolor[1], tempcolor[2], 1)
                        colorvalues[i][j][k] = colorreal
                        model = model | cube

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_axes(Axes3D(fig, rect=[0, 0, 1, 1], azim=-120, elev=40))
        ax.voxels(model, facecolors=colorvalues, edgecolors='k', linewidth=0.5)
        plt.xticks(np.arange(0, nx, 1),
                   ['0'] + [" "] * int((nx - 3) // 2) + ['8400'] + [" "] * int((nx - 3) // 2 + 1) + ['16800'],
                   fontsize='13')
        ax.set_xlabel('Easting (m)', labelpad=8, fontsize='13')
        plt.yticks(np.arange(0, ny, 1),
                   ['0'] + [" "] * int((ny - 3) // 2) + ['9600'] + [" "] * int((ny - 3) // 2 + 1) + ['19200'],
                   fontsize='13')
        ax.set_ylabel('Northing (m)', labelpad=8, fontsize='13')
        ax.set_zticks(np.arange(0, nz, 1),
                      ['0'] + [" "] * int((nz - 3) // 2) + ['3600'] + [" "] * int((nz - 3) // 2 + 1) + ['7200'],
                      fontsize='13')
        ax.set_zlabel('Depth (m)', labelpad=8, fontsize='13')
        ax.invert_zaxis()
        ax.get_proj = lambda: np.dot(Axes3D.get_proj(ax), np.diag([1.406, 1.606, 1, 1.5]))

        left, bottom, width, height = 0.85, 0.35, 0.02, 0.4
        ax1 = fig.add_axes((left, bottom, width, height))
        cmap = mycolormap
        norm = mpl.colors.Normalize(vmin=0, vmax=density / 1000)
        cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax1, orientation='vertical')
        cb1.set_ticks([0, density / 1000])
        cb1.ax.tick_params(labelsize='15')
        cb1.set_label('g/cm³', fontsize='15', loc='center')
    if type == 'mag':
        mycolormap = plt.get_cmap('Blues')
        for i in range(easting):
            for j in range(northing):
                for k in range(depth):
                    if m[i][j][k] >= w:
                        cube = (x > i - 1) & (x <= i) & (y > j - 1) & (y <= j) & (z > k - 1) & (z <= k)
                        # print(m[i][j][k]/1)
                        tempcolor = mycolormap(m[i][j][k] / magnetization)
                        colorreal = (tempcolor[0], tempcolor[1], tempcolor[2], 1)
                        colorvalues[i][j][k] = colorreal
                        model = model | cube

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_axes(Axes3D(fig, rect=[0, 0, 1, 1], azim=-120, elev=40))
        ax.voxels(model, facecolors=colorvalues, edgecolors='k', linewidth=0.5)
        plt.xticks(np.arange(0, nx, 1),
                   ['0'] + [" "] * int((nx - 3) // 2) + ['8400'] + [" "] * int((nx - 3) // 2 + 1) + ['16800'],
                   fontsize='13')
        ax.set_xlabel('Easting (m)', labelpad=8, fontsize='13')
        plt.yticks(np.arange(0, ny, 1),
                   ['0'] + [" "] * int((ny - 3) // 2) + ['9600'] + [" "] * int((ny - 3) // 2 + 1) + ['19200'],
                   fontsize='13')
        ax.set_ylabel('Northing (m)', labelpad=8, fontsize='13')
        ax.set_zticks(np.arange(0, nz, 1),
                      ['0'] + [" "] * int((nz - 3) // 2) + ['3600'] + [" "] * int((nz - 3) // 2 + 1) + ['7200'],
                      fontsize='13')
        ax.set_zlabel('Depth (m)', labelpad=8, fontsize='13')
        ax.invert_zaxis()
        ax.get_proj = lambda: np.dot(Axes3D.get_proj(ax), np.diag([1.406, 1.606, 1, 1.5]))

        left, bottom, width, height = 0.85, 0.35, 0.02, 0.4
        ax1 = fig.add_axes((left, bottom, width, height))
        cmap = mycolormap
        norm = mpl.colors.Normalize(vmin=0, vmax=magnetization)
        cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax1, orientation='vertical')
        cb1.set_ticks([0, magnetization])
        cb1.ax.tick_params(labelsize='15')
        cb1.set_label('A/m', fontsize='15')
    plt.show(block=True)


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
                        # tempcolor = mycolormap_grav(m[i][j][k] / density)

                        colorreal = (tempcolor[0], tempcolor[1], tempcolor[2], 1)
                        colorvalues[i][j][k] = colorreal
                        model = model | cube
                    if type == 'mag':
                        tempcolor = mycolormap_mag(m[i][j][k] / magnetization)
                        # tempcolor = mycolormap_mag(m[i][j][k] / magnetization)

                        colorreal = (tempcolor[0], tempcolor[1], tempcolor[2], 1)
                        colorvalues[i][j][k] = colorreal
                        model = model | cube

    fig = plt.figure(figsize=(8,7))
    ax = fig.add_axes(Axes3D(fig, rect=rect, azim=azim, elev=elev))
    ax.grid(grid)
    ax.voxels(model, facecolors=colorvalues, shade=True)
    # 在ax.voxels()之后添加以下代码
    ax.set_xlim(0, 56)  # 东向范围
    ax.set_ylim(0, 64)  # 北向范围
    ax.set_zlim(0, 24)  # 深度范围
    ax.autoscale(enable=False)  # 关闭自动调整
    # 实测模型参数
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


def Model_field_Jining_adjust(m, w, type, name, rect=None, azim=azim1, elev=elev1):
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

    fig = plt.figure(figsize=(8,6))
    ax = fig.add_axes(Axes3D(fig, rect=rect, azim=azim, elev=elev))
    ax.grid(grid)
    ax.voxels(model, facecolors=colorvalues, shade=True)
    # 在ax.voxels()之后添加以下代码
    ax.set_xlim(0, 56)  # 东向范围
    ax.set_ylim(0, 64)  # 北向范围
    ax.set_zlim(0, 24)  # 深度范围
    ax.autoscale(enable=False)  # 关闭自动调整
    # 实测模型参数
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

    ax1 = fig.add_axes((toleft, tobottom, width, height))
    if type == 'grav':
        cmap = mycolormap_grav
        norm = mpl.colors.Normalize(vmin=0, vmax=density / 1000)
        cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax1, orientation='vertical')
        cb1.ax.tick_params(labelsize=fontsize)
        ax1.set_title('g/cm³', fontsize=fontsize, rotation=0, y=1.05)
        ax1.title.set_horizontalalignment('center')
        plt.savefig('{}.png'.format(name), dpi=600)
    if type == 'mag':
        cmap = mycolormap_mag
        norm = mpl.colors.Normalize(vmin=0, vmax=magnetization)
        cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax1, orientation='vertical')
        cb1.ax.tick_params(labelsize=fontsize)
        ax1.set_title('A/m', fontsize=fontsize, rotation=0, y=1.05)
        ax1.title.set_horizontalalignment('center')
        plt.savefig('{}.png'.format(name), dpi=600)
    plt.show(block=True)



def Model_homo(m, rect=None, azim=azim1, elev=elev1, fname=None):
    if rect is None:
        rect = [0.05, 0.05, 0.85, 0.85]
    color = np.zeros(m.shape + (4,))
    color[m] = [0,1,0,1]
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_axes(Axes3D(fig, rect=rect, azim=azim, elev=elev))
    ax.grid(grid)
    ax.voxels(m, facecolors=color)
    # 在ax.voxels()之后添加以下代码
    ax.set_xlim(0, 56)  # 东向范围
    ax.set_ylim(0, 64)  # 北向范围
    ax.set_zlim(0, 24)  # 深度范围
    ax.autoscale(enable=False)  # 关闭自动调整
    # 实测模型参数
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


def Model_binary(m, type, rect=None, azim=azim1, elev=elev1):
    if rect is None:
        rect = [0.05, 0.05, 0.85, 0.85]
    color = np.zeros(m.shape + (4,))
    if type == "grav":
        color[m] = [1, 0, 0, 1]
    elif type == "mag":
        color[m] = [0, 0, 1, 1]
    elif type == "homo":
        color[m] = [0, 1, 0, 1]
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_axes(Axes3D(fig, rect=rect, azim=azim, elev=elev))
    ax.grid(grid)
    ax.voxels(m, facecolors=color)
    # 在ax.voxels()之后添加以下代码
    ax.set_xlim(0, 56)  # 东向范围
    ax.set_ylim(0, 64)  # 北向范围
    ax.set_zlim(0, 24)  # 深度范围
    ax.autoscale(enable=False)  # 关闭自动调整
    # 实测模型参数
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
    plt.savefig('pre_m_{}_mask.png'.format(type), dpi=600)
    plt.show(block=True)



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
    # ax.voxels(voxels, facecolors=color, shade=True)

    # 实测模型参数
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


def colormap():
    cdict = ["#F2F2F2", "#D1FEFE", "#00FEF9", "#00FDFE", "#50FB7F", "#D3F821", "#FFDE00", "#FF9D00", "#F03A00",
             "#E10000"]
    return colors.ListedColormap(cdict, 'indexed')


# #画xoz剖面密度图
# 参数
rat=1.6
# 直线
def plot_xoz(model, xline, zend, dtype, name):
    wid = 0.6 *rat
    hei = 0.2 *rat
    lef = (1 - wid) / 2
    bot = (1 - hei) / 2
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_axes((lef, bot, wid, hei))
    if dtype == 'grav':
        cmap = plt.get_cmap('Reds')
        plt.imshow(model[xline, :, 0:zend].T, cmap=cmap)
        # ax1 = fig.add_axes((0.85, 0.375, 0.02, 0.35))
        # norm = mpl.colors.Normalize(vmin=0, vmax=density / 1000)
        # cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax1, orientation='vertical')
        # cb1.set_ticks([0, density / 1000])
        # cb1.ax.tick_params(labelsize='12')
        # cb1.set_label('g/cm³', fontsize='12', loc='center')
        # cb1.update_ticks()
    if dtype == 'mag':
        cmap = plt.get_cmap('Blues')
        plt.imshow(model[xline, :, 0:zend].T, cmap=cmap)
        # ax1 = fig.add_axes((0.85, 0.375, 0.02, 0.35))
        # norm = mpl.colors.Normalize(vmin=0, vmax=magnetization)
        # cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax1, orientation='vertical')
        # cb1.set_ticks([0, magnetization])
        # cb1.ax.tick_params(labelsize='12')
        # cb1.set_label('A/m', fontsize='12', loc='center')
        # cb1.update_ticks()

    xticks = [0, 10, 20, 30, 40, 50, 60]
    yticks = [0, 5, 10, 15, 20]

    xticklabels = ['0', '3000', '6000', '9000', '12000', '15000', '18000']
    yticklabels = ['0', '1500', '3000', '4500', '6000']

    ax.set_xticks(xticks)
    ax.set_yticks(yticks)

    ax.set_xticklabels(xticklabels, fontsize='12')
    ax.set_yticklabels(yticklabels, fontsize='12')
    ax.set_xlabel('Distance (m)', fontsize='12')
    ax.set_ylabel('Depth (m)', fontsize='12')

    plt.tight_layout()
    plt.savefig('{}.png'.format(name), dpi=600)
    plt.show(block=True)
# 斜线
def plot_xoz_oblique(model, xstart, xend, ystart, yend, zend, dtype, name):
    cross_line = []
    for i in range(yend-ystart):  # 改变测线长度
        cross_line.append(model[xstart - i//((abs(yend-ystart))//(abs(xend-xstart))), ystart + i , 0:zend])
    wid = 0.6 *rat
    hei = 0.2 *rat
    lef = (1 - wid) / 2
    bot = (1 - hei) / 2
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_axes((lef, bot, wid, hei))
    if dtype == 'grav':
        cmap = plt.get_cmap('Reds')
        plt.imshow(np.array(cross_line).T, cmap=cmap)
        # cax = fig.add_axes((0.85, 0.375, 0.02, 0.35))
        # norm = mpl.colors.Normalize(vmin=0, vmax=density / 1000)
        # cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='vertical')
        # cb1.set_ticks([0, density//2 / 1000, density / 1000])
        # cb1.ax.tick_params(labelsize='12')
        # cb1.set_label('g/cm³', fontsize='12', loc='center')
        # cb1.update_ticks()
    if dtype == 'mag':
        cmap = plt.get_cmap('Blues')
        plt.imshow(np.array(cross_line).T, cmap=cmap)
        # cax = fig.add_axes((0.85, 0.375, 0.02, 0.35))
        # norm = mpl.colors.Normalize(vmin=0, vmax=magnetization)
        # cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='vertical')
        # cb1.set_ticks([0, magnetization//2, magnetization])
        # cb1.ax.tick_params(labelsize='12')
        # cb1.set_label('A/m', fontsize='12', loc='center')
        # cb1.update_ticks()

    xticks = [0, (yend-ystart-1) // 2, yend-ystart - 1]
    yticks = [0, (zend - 1) // 2, zend - 1]

    xticklabels = ['0', '{}'.format(l * (yend-ystart) // 2), '{}'.format(l * (yend-ystart))]
    yticklabels = ['0', '{}'.format(l * zend // 2), '{}'.format(l * zend)]

    ax.set_xticks(xticks)
    ax.set_yticks(yticks)

    ax.set_xticklabels(xticklabels, fontsize='12')
    ax.set_yticklabels(yticklabels, fontsize='12')
    ax.set_xlabel('Distance (m)', fontsize='12')
    ax.set_ylabel('Depth (m)', fontsize='12')

    plt.tight_layout()
    plt.savefig('{}.png'.format(name), dpi=600)
    plt.show(block=True)
# 斜线带边框-只画边框
def plot_xoz_oblique_border_combined(model_grav, model_mag, xstart, xend, ystart, yend, zend, name):
    cross_line_grav = []
    cross_line_mag = []
    y_length = yend - ystart  # 32（y从0到32的总步长）
    x_length = xend - xstart  # 28（x从0到28的总步长）
    for i in range(y_length):  # i=0到31（覆盖y的所有步长）
        # 计算当前y索引（从0到31，下一步i=32到达32，但循环到31）
        y_idx = ystart + i
        # 计算当前x索引：按比例分配x的增长，确保i=31时x接近28
        # 公式：x = 起点x + (当前y步长 / 总y步长) * 总x步长（四舍五入避免小数索引）
        x_idx = round(xstart + (i / y_length) * x_length)
        # 确保x不超过终点28（避免超界）
        x_idx = min(x_idx, xend)
        # 提取深度0到21的切片
        cross_line_grav.append(model_grav[x_idx, y_idx, 0:zend])
        cross_line_mag.append(model_mag[x_idx, y_idx, 0:zend])
    wid = 0.6 * rat
    hei = 0.2 * rat
    lef = (1 - wid) / 2
    bot = (1 - hei) / 2

    labelfont = '15'
    linewid = 1.5
    mask1 = np.array(cross_line_grav).T
    mask2 = np.array(cross_line_mag).T

    mask1_th = mask1 > 0.2 * 1000
    mask2_th = mask2 > 9

    homo_mask = np.logical_and(mask1_th, mask2_th)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_axes((lef, bot, wid, hei))
    mask_color = (50 / 255, 255 / 255, 50 / 255)
    cmap = colors.ListedColormap(['none', mask_color])  # 'none' 表示透明背景
    # 强制使用 origin='lower'，使y轴方向与数据一致
    ax.imshow(homo_mask, cmap=cmap)
    # ax.imshow(mask1, cmap='Reds')
    # ax.imshow(mask2, cmap='Blues')
    # 画重力模型边框
    for i in range(mask1_th.shape[0]):
        for j in range(mask1_th.shape[1]):
            # 检查右侧元素
            if j < mask1_th.shape[1] - 1 and mask1_th[i, j] != mask1_th[i, j + 1]:
                # 确定垂直边界线的上下端点
                top = i
                # 修改：确保 top 不越界，并且在布尔值变化时继续查找
                while top > 0 and mask1_th[top - 1, j] != mask1_th[top - 1, j + 1]:
                    top -= 1
                bottom = i
                # 修改：确保 bottom 不越界，并且在布尔值变化时继续查找
                while bottom < mask1_th.shape[0] - 1 and mask1_th[bottom + 1, j] != mask1_th[bottom + 1, j + 1]:
                    bottom += 1
                # 绘制垂直边界线
                ax.axvline(x=j + 0.5,
                           ymin=1 - (bottom + 1) / mask1_th.shape[0],
                           ymax=1 - top / mask1_th.shape[0],
                           color=(255 / 255, 0 / 255, 0 / 255),
                           linewidth=linewid)

            # 检查下侧元素
            if i < mask1_th.shape[0] - 1 and mask1_th[i, j] != mask1_th[i + 1, j]:
                # 确定水平边界线的左右端点
                left = j
                while left > 0 and mask1_th[i, left - 1] != mask1_th[i + 1, left - 1]:
                    left -= 1
                right = j
                while right < mask1_th.shape[1] - 1 and mask1_th[i, right + 1] != mask1_th[i + 1, right + 1]:
                    right += 1
                # 绘制水平边界线
                ax.axhline(y=i + 0.5, xmin=left / mask1_th.shape[1], xmax=(right + 1) / mask1_th.shape[1],
                           color=(255 / 255, 0 / 255, 0 / 255),
                           linewidth=linewid)
    # 画磁力模型边框
    for i in range(mask2_th.shape[0]):
        for j in range(mask2_th.shape[1]):
            # 检查右侧元素
            if j < mask2_th.shape[1] - 1 and mask2_th[i, j] != mask2_th[i, j + 1]:
                # 确定垂直边界线的上下端点
                top = i
                # 修改：确保 top 不越界，并且在布尔值变化时继续查找
                while top > 0 and mask2_th[top - 1, j] != mask2_th[top - 1, j + 1]:
                    top -= 1
                bottom = i
                # 修改：确保 bottom 不越界，并且在布尔值变化时继续查找
                while bottom < mask2_th.shape[0] - 1 and mask2_th[bottom + 1, j] != mask2_th[bottom + 1, j + 1]:
                    bottom += 1
                # 绘制垂直边界线
                ax.axvline(x=j + 0.5,
                           ymin=1 - (bottom + 1) / mask2_th.shape[0],
                           ymax=1 - top / mask2_th.shape[0],
                           color=(0 / 255, 0 / 255, 255 / 255),
                           linewidth=linewid)

            # 检查下侧元素
            if i < mask2_th.shape[0] - 1 and mask2_th[i, j] != mask2_th[i + 1, j]:
                # 确定水平边界线的左右端点
                left = j
                while left > 0 and mask2_th[i, left - 1] != mask2_th[i + 1, left - 1]:
                    left -= 1
                right = j
                while right < mask2_th.shape[1] - 1 and mask2_th[i, right + 1] != mask2_th[i + 1, right + 1]:
                    right += 1
                # 绘制水平边界线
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
# 直线带边框（多张投影到平面）-只画边框
# def plot_xoz_proj_border_combined(model_grav, model_mag, xstart, xend, zend, name):
#     cross_line_grav = []
#     cross_line_mag = []
#     x_length = xend - xstart  # 28（x从0到28的总步长）
#     for i in range(x_length):  # i=0到31（覆盖y的所有步长）
#         # 计算当前y索引（从0到31，下一步i=32到达32，但循环到31）
#         y_idx = ystart + i
#         # 计算当前x索引：按比例分配x的增长，确保i=31时x接近28
#         # 公式：x = 起点x + (当前y步长 / 总y步长) * 总x步长（四舍五入避免小数索引）
#         x_idx = round(xstart + (i / y_length) * x_length)
#         # 确保x不超过终点28（避免超界）
#         x_idx = min(x_idx, xend)
#         # 提取深度0到21的切片
#         cross_line_grav.append(model_grav[x_idx, y_idx, 0:zend])
#         cross_line_mag.append(model_mag[x_idx, y_idx, 0:zend])
#     wid = 0.6 * rat
#     hei = 0.2 * rat
#     lef = (1 - wid) / 2
#     bot = (1 - hei) / 2
#
#     labelfont = '15'
#     linewid = 1.5
#     mask1 = np.array(cross_line_grav).T
#     mask2 = np.array(cross_line_mag).T
#
#     mask1_th = mask1 > 0.2 * 1000
#     mask2_th = mask2 > 9
#
#     homo_mask = np.logical_and(mask1_th, mask2_th)
#     fig = plt.figure(figsize=(8, 6))
#     ax = fig.add_axes((lef, bot, wid, hei))
#     mask_color = (50 / 255, 255 / 255, 50 / 255)
#     cmap = colors.ListedColormap(['none', mask_color])  # 'none' 表示透明背景
#     # 强制使用 origin='lower'，使y轴方向与数据一致
#     ax.imshow(homo_mask, cmap=cmap)
#     # ax.imshow(mask1, cmap='Reds')
#     # ax.imshow(mask2, cmap='Blues')
#     # 画重力模型边框
#     for i in range(mask1_th.shape[0]):
#         for j in range(mask1_th.shape[1]):
#             # 检查右侧元素
#             if j < mask1_th.shape[1] - 1 and mask1_th[i, j] != mask1_th[i, j + 1]:
#                 # 确定垂直边界线的上下端点
#                 top = i
#                 # 修改：确保 top 不越界，并且在布尔值变化时继续查找
#                 while top > 0 and mask1_th[top - 1, j] != mask1_th[top - 1, j + 1]:
#                     top -= 1
#                 bottom = i
#                 # 修改：确保 bottom 不越界，并且在布尔值变化时继续查找
#                 while bottom < mask1_th.shape[0] - 1 and mask1_th[bottom + 1, j] != mask1_th[bottom + 1, j + 1]:
#                     bottom += 1
#                 # 绘制垂直边界线
#                 ax.axvline(x=j + 0.5,
#                            ymin=1 - (bottom + 1) / mask1_th.shape[0],
#                            ymax=1 - top / mask1_th.shape[0],
#                            color=(255 / 255, 0 / 255, 0 / 255),
#                            linewidth=linewid)
#
#             # 检查下侧元素
#             if i < mask1_th.shape[0] - 1 and mask1_th[i, j] != mask1_th[i + 1, j]:
#                 # 确定水平边界线的左右端点
#                 left = j
#                 while left > 0 and mask1_th[i, left - 1] != mask1_th[i + 1, left - 1]:
#                     left -= 1
#                 right = j
#                 while right < mask1_th.shape[1] - 1 and mask1_th[i, right + 1] != mask1_th[i + 1, right + 1]:
#                     right += 1
#                 # 绘制水平边界线
#                 ax.axhline(y=i + 0.5, xmin=left / mask1_th.shape[1], xmax=(right + 1) / mask1_th.shape[1],
#                            color=(255 / 255, 0 / 255, 0 / 255),
#                            linewidth=linewid)
#     # 画磁力模型边框
#     for i in range(mask2_th.shape[0]):
#         for j in range(mask2_th.shape[1]):
#             # 检查右侧元素
#             if j < mask2_th.shape[1] - 1 and mask2_th[i, j] != mask2_th[i, j + 1]:
#                 # 确定垂直边界线的上下端点
#                 top = i
#                 # 修改：确保 top 不越界，并且在布尔值变化时继续查找
#                 while top > 0 and mask2_th[top - 1, j] != mask2_th[top - 1, j + 1]:
#                     top -= 1
#                 bottom = i
#                 # 修改：确保 bottom 不越界，并且在布尔值变化时继续查找
#                 while bottom < mask2_th.shape[0] - 1 and mask2_th[bottom + 1, j] != mask2_th[bottom + 1, j + 1]:
#                     bottom += 1
#                 # 绘制垂直边界线
#                 ax.axvline(x=j + 0.5,
#                            ymin=1 - (bottom + 1) / mask2_th.shape[0],
#                            ymax=1 - top / mask2_th.shape[0],
#                            color=(0 / 255, 0 / 255, 255 / 255),
#                            linewidth=linewid)
#
#             # 检查下侧元素
#             if i < mask2_th.shape[0] - 1 and mask2_th[i, j] != mask2_th[i + 1, j]:
#                 # 确定水平边界线的左右端点
#                 left = j
#                 while left > 0 and mask2_th[i, left - 1] != mask2_th[i + 1, left - 1]:
#                     left -= 1
#                 right = j
#                 while right < mask2_th.shape[1] - 1 and mask2_th[i, right + 1] != mask2_th[i + 1, right + 1]:
#                     right += 1
#                 # 绘制水平边界线
#                 ax.axhline(y=i + 0.5, xmin=left / mask2_th.shape[1], xmax=(right + 1) / mask2_th.shape[1],
#                            color=(0 / 255, 0 / 255, 255 / 255),
#                            linewidth=linewid)
#
#     xticks = [0, 10, 20, 30, 40, 50]
#     yticks = [0, 5, 10, 15, 20]
#
#     xticklabels = ['0', '3000', '6000', '9000', '12000', '15000']
#     yticklabels = ['0', '1500', '3000', '4500', '6000']
#
#     ax.set_xticks(xticks)
#     ax.set_yticks(yticks)
#
#     ax.set_xticklabels(xticklabels, fontsize=labelfont)
#     ax.set_yticklabels(yticklabels, fontsize=labelfont)
#     ax.set_xlabel('Distance (m)', fontsize=labelfont)
#     ax.set_ylabel('Depth (m)', fontsize=labelfont)
#
#     plt.tight_layout()
#     plt.savefig('{}.png'.format(name), dpi=600)
#     plt.show(block=True)
# 直线带边框
def plot_xoz_border(model_grav, model_mag, xline_grav, xline_mag, zend, dtype, name):
    wid = 0.6 *rat
    hei = 0.2 *rat
    lef = (1 - wid) / 2
    bot = (1 - hei) / 2

    labelfont = '15'
    # mask1 = model_grav[xline_grav, :, 0:zend].T
    # mask2 = model_mag[xline_mag, :, 0:zend].T

    mask1 = np.concatenate([model_grav[xline_grav, :44, 0:zend].T, model_grav[xline_grav-2, 44:50, 0:zend].T], axis=1)
    mask2 = np.concatenate([model_mag[xline_mag, :44, 0:zend].T, model_mag[xline_mag-2, 44:50, 0:zend].T], axis=1)
    mask1 = np.concatenate([mask1, model_grav[xline_grav-3, 50:, 0:zend].T], axis=1)
    mask2 = np.concatenate([mask2, model_mag[xline_mag-3, 50:, 0:zend].T], axis=1)
    w_grav = 0.15e3
    w_mag = 5
    mask1_th = mask1 > w_grav
    mask2_th = mask2 > w_mag

    homo_mask = np.logical_and(mask1_th, mask2_th)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_axes((lef, bot, wid, hei))
    if dtype == 'grav':
        cmap = plt.get_cmap('Reds')
        # 强制使用 origin='lower'，使y轴方向与数据一致
        ax.imshow(mask1, cmap=cmap, vmin=0, vmax=density)
        # for i in range(homo_mask.shape[0]):
        #     for j in range(homo_mask.shape[1]):
        #         # 检查右侧元素
        #         if j < homo_mask.shape[1] - 1 and homo_mask[i, j] != homo_mask[i, j + 1]:
        #             # 确定垂直边界线的上下端点
        #             top = i
        #             while top > 0 and homo_mask[top - 1, j] != homo_mask[top - 1, j + 1]:
        #                 top -= 1
        #             bottom = i
        #             while bottom < homo_mask.shape[0] - 1 and homo_mask[bottom + 1, j] != homo_mask[bottom + 1, j + 1]:
        #                 bottom += 1
        #             # 绘制垂直边界线 - 关键修正：反转y坐标
        #             ax.axvline(x=j + 0.5,
        #                        ymin=1 - (bottom + 1) / homo_mask.shape[0],
        #                        ymax=1 - top / homo_mask.shape[0],
        #                        color=(50 / 255, 255 / 255, 50 / 255),
        #                        linewidth=linewidth)
        #
        #         # 检查下侧元素
        #         if i < homo_mask.shape[0] - 1 and homo_mask[i, j] != homo_mask[i + 1, j]:
        #             # 确定水平边界线的左右端点
        #             left = j
        #             while left > 0 and homo_mask[i, left - 1] != homo_mask[i + 1, left - 1]:
        #                 left -= 1
        #             right = j
        #             while right < homo_mask.shape[1] - 1 and homo_mask[i, right + 1] != homo_mask[i + 1, right + 1]:
        #                 right += 1
        #             # 绘制水平边界线
        #             ax.axhline(y=i + 0.5, xmin=left / homo_mask.shape[1], xmax=(right + 1) / homo_mask.shape[1], color=(50/255, 255/255, 50/255),
        #                        linewidth=linewidth)

    if dtype == 'mag':
        cmap = plt.get_cmap('Blues')
        ax.imshow(mask2, cmap=cmap, vmin=0, vmax=magnetization)
        # for i in range(homo_mask.shape[0]):
        #     for j in range(homo_mask.shape[1]):
        #         # 检查右侧元素
        #         if j < homo_mask.shape[1] - 1 and homo_mask[i, j] != homo_mask[i, j + 1]:
        #             # 确定垂直边界线的上下端点
        #             top = i
        #             # 修改：确保 top 不越界，并且在布尔值变化时继续查找
        #             while top > 0 and homo_mask[top - 1, j] != homo_mask[top - 1, j + 1]:
        #                 top -= 1
        #             bottom = i
        #             # 修改：确保 bottom 不越界，并且在布尔值变化时继续查找
        #             while bottom < homo_mask.shape[0] - 1 and homo_mask[bottom + 1, j] != homo_mask[bottom + 1, j + 1]:
        #                 bottom += 1
        #             # 绘制垂直边界线
        #             ax.axvline(x=j + 0.5,
        #                        ymin=1 - (bottom + 1) / homo_mask.shape[0],
        #                        ymax=1 - top / homo_mask.shape[0],
        #                        color=(50 / 255, 255 / 255, 50 / 255),
        #                        linewidth=linewidth)
        #
        #         # 检查下侧元素
        #         if i < homo_mask.shape[0] - 1 and homo_mask[i, j] != homo_mask[i + 1, j]:
        #             # 确定水平边界线的左右端点
        #             left = j
        #             while left > 0 and homo_mask[i, left - 1] != homo_mask[i + 1, left - 1]:
        #                 left -= 1
        #             right = j
        #             while right < homo_mask.shape[1] - 1 and homo_mask[i, right + 1] != homo_mask[i + 1, right + 1]:
        #                 right += 1
        #             # 绘制水平边界线
        #             ax.axhline(y=i + 0.5, xmin=left / homo_mask.shape[1], xmax=(right + 1) / homo_mask.shape[1], color=(50/255, 255/255, 50/255),
        #                        linewidth=linewidth)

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
# 直线带边框-只画边框
def plot_xoz_border_combined(model_grav, model_mag, xline_grav, xline_mag, zend, name):
    wid = 0.6 *rat
    hei = 0.2 *rat
    lef = (1 - wid) / 2
    bot = (1 - hei) / 2

    labelfont = '15'
    linewid = 1.5

    # mask1 = model_grav[xline_grav, :, 0:zend].T
    # mask2 = model_mag[xline_mag, :, 0:zend].T

    # mask1 = np.concatenate([model_grav[xline_grav, :42, 0:zend].T, model_grav[xline_grav-1, 42:50, 0:zend].T], axis=1)
    # mask2 = np.concatenate([model_mag[xline_mag, :42, 0:zend].T, model_mag[xline_mag-1, 42:50, 0:zend].T], axis=1)
    # mask1 = np.concatenate([mask1, model_grav[xline_grav-2, 50:, 0:zend].T], axis=1)
    # mask2 = np.concatenate([mask2, model_mag[xline_mag-2, 50:, 0:zend].T], axis=1)
    mask1 = np.concatenate([model_grav[xline_grav, :44, 0:zend].T, model_grav[xline_grav-2, 44:50, 0:zend].T], axis=1)
    mask2 = np.concatenate([model_mag[xline_mag, :44, 0:zend].T, model_mag[xline_mag-2, 44:50, 0:zend].T], axis=1)
    mask1 = np.concatenate([mask1, model_grav[xline_grav-3, 50:, 0:zend].T], axis=1)
    mask2 = np.concatenate([mask2, model_mag[xline_mag-3, 50:, 0:zend].T], axis=1)
    w_grav = 0.15e3
    w_mag = 5
    mask1_th = mask1 >= w_grav
    mask2_th = mask2 >= w_mag
    # mask1_th = mask1 >= 0.11e3
    # mask2_th = mask2 >= 3.5

    homo_mask1 = np.logical_and(mask1_th, mask2_th)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_axes((lef, bot, wid, hei))
    mask_color = (50/255, 255/255, 50/255)
    cmap = colors.ListedColormap(['none', mask_color])  # 'none' 表示透明背景
    # cmap = plt.get_cmap('Greens')
    # 强制使用 origin='lower'，使y轴方向与数据一致
    ax.imshow(homo_mask1, cmap=cmap)
    # 画重力模型边框
    for i in range(mask1_th.shape[0]):
        for j in range(mask1_th.shape[1]):
            # 检查右侧元素
            if j < mask1_th.shape[1] - 1 and mask1_th[i, j] != mask1_th[i, j + 1]:
                # 确定垂直边界线的上下端点
                top = i
                # 修改：确保 top 不越界，并且在布尔值变化时继续查找
                while top > 0 and mask1_th[top - 1, j] != mask1_th[top - 1, j + 1]:
                    top -= 1
                bottom = i
                # 修改：确保 bottom 不越界，并且在布尔值变化时继续查找
                while bottom < mask1_th.shape[0] - 1 and mask1_th[bottom + 1, j] != mask1_th[bottom + 1, j + 1]:
                    bottom += 1
                # 绘制垂直边界线
                ax.axvline(x=j + 0.5,
                           ymin=1 - (bottom + 1) / mask1_th.shape[0],
                           ymax=1 - top / mask1_th.shape[0],
                           color=(255 / 255, 0 / 255, 0 / 255),
                           linewidth=linewid)

            # 检查下侧元素
            if i < mask1_th.shape[0] - 1 and mask1_th[i, j] != mask1_th[i + 1, j]:
                # 确定水平边界线的左右端点
                left = j
                while left > 0 and mask1_th[i, left - 1] != mask1_th[i + 1, left - 1]:
                    left -= 1
                right = j
                while right < mask1_th.shape[1] - 1 and mask1_th[i, right + 1] != mask1_th[i + 1, right + 1]:
                    right += 1
                # 绘制水平边界线
                ax.axhline(y=i + 0.5, xmin=left / mask1_th.shape[1], xmax=(right + 1) / mask1_th.shape[1], color=(255/255, 0/255, 0/255),
                           linewidth=linewid)
    # 画磁力模型边框
    for i in range(mask2_th.shape[0]):
        for j in range(mask2_th.shape[1]):
            # 检查右侧元素
            if j < mask2_th.shape[1] - 1 and mask2_th[i, j] != mask2_th[i, j + 1]:
                # 确定垂直边界线的上下端点
                top = i
                # 修改：确保 top 不越界，并且在布尔值变化时继续查找
                while top > 0 and mask2_th[top - 1, j] != mask2_th[top - 1, j + 1]:
                    top -= 1
                bottom = i
                # 修改：确保 bottom 不越界，并且在布尔值变化时继续查找
                while bottom < mask2_th.shape[0] - 1 and mask2_th[bottom + 1, j] != mask2_th[bottom + 1, j + 1]:
                    bottom += 1
                # 绘制垂直边界线
                ax.axvline(x=j + 0.5,
                           ymin=1 - (bottom + 1) / mask2_th.shape[0],
                           ymax=1 - top / mask2_th.shape[0],
                           color=(0 / 255, 0 / 255, 255 / 255),
                           linewidth=linewid)

            # 检查下侧元素
            if i < mask2_th.shape[0] - 1 and mask2_th[i, j] != mask2_th[i + 1, j]:
                # 确定水平边界线的左右端点
                left = j
                while left > 0 and mask2_th[i, left - 1] != mask2_th[i + 1, left - 1]:
                    left -= 1
                right = j
                while right < mask2_th.shape[1] - 1 and mask2_th[i, right + 1] != mask2_th[i + 1, right + 1]:
                    right += 1
                # 绘制水平边界线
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

# #画yoz剖面密度图
# 直线
def plot_yoz(model, yline, zend, dtype, name):
    wid = 0.6 *rat
    hei = 0.2 *rat
    lef = (1 - wid) / 2
    bot = (1 - hei) / 2
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_axes((lef, bot, wid, hei))
    if dtype == 'grav':
        cmap = plt.get_cmap('Reds')
        plt.imshow(model[:, yline, 0:zend].T, cmap=cmap)
        # ax1 = fig.add_axes((0.85, 0.375, 0.02, 0.35))
        cax = fig.add_axes((0.35, 0.20, 0.30, 0.02))
        norm = mpl.colors.Normalize(vmin=0, vmax=density / 1000)
        cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal')
        cb1.set_ticks(np.arange(0, density/1000+0.1, density/1000/3))
        cb1.ax.tick_params(labelsize='12')
        cb1.set_label('g/cm³', fontsize='12', loc='center')
        cb1.update_ticks()
    if dtype == 'mag':
        cmap = plt.get_cmap('Blues')
        plt.imshow(model[:, yline, 0:zend].T, cmap=cmap)
        # ax1 = fig.add_axes((0.85, 0.375, 0.02, 0.35))
        cax = fig.add_axes((0.35, 0.20, 0.30, 0.02))
        norm = mpl.colors.Normalize(vmin=0, vmax=magnetization)
        cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal')
        cb1.set_ticks(np.arange(0, magnetization+1, magnetization/3))
        cb1.ax.tick_params(labelsize='12')
        cb1.set_label('A/m', fontsize='12', loc='center')
        cb1.update_ticks()

    xticks = [0, 10, 20, 30, 40, 50]
    yticks = [0, 5, 10, 15, 20]

    xticklabels = ['0', '3000', '6000', '9000', '12000', '15000']
    yticklabels = ['0', '1500', '3000', '4500', '6000']

    ax.set_xticks(xticks)
    ax.set_yticks(yticks)

    ax.set_xticklabels(xticklabels, fontsize='12')
    ax.set_yticklabels(yticklabels, fontsize='12')
    ax.set_xlabel('Distance (m)', fontsize='12')
    ax.set_ylabel('Depth (m)', fontsize='12')

    plt.tight_layout()
    plt.savefig('{}.png'.format(name), dpi=600)
    plt.show(block=True)
# 斜线
def plot_yoz_oblique(model, xstart, xend, ystart, yend, zend, dtype, name):
    cross_line = []
    for i in range(xend-xstart):  # 改变测线长度
        cross_line.append(model[xstart + i , ystart + i//((abs(xend-xstart))//(abs(yend-ystart))) , 0:zend])
    wid = 0.5*rat
    hei = 0.2*rat
    lef = (1 - wid) / 2
    bot = (1 - hei) / 2
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_axes((lef, bot, wid, hei))
    if dtype == 'grav':
        cmap = plt.get_cmap('Reds')
        plt.imshow(np.array(cross_line).T, cmap=cmap)
        cax = fig.add_axes((0.35, 0.20, 0.30, 0.02))
        norm = mpl.colors.Normalize(vmin=0, vmax=density / 1000)
        cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal')
        cb1.set_ticks(np.arange(0, density/1000+0.1, density/1000/3))
        cb1.ax.tick_params(labelsize='12')
        cb1.set_label('g/cm³', fontsize='12', loc='center')
        cb1.update_ticks()
    if dtype == 'mag':
        cmap = plt.get_cmap('Blues')
        plt.imshow(np.array(cross_line).T, cmap=cmap)
        cax = fig.add_axes((0.35, 0.20, 0.30, 0.02))
        norm = mpl.colors.Normalize(vmin=0, vmax=magnetization)
        cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal')
        cb1.set_ticks(np.arange(0, magnetization+1, magnetization/3))
        cb1.ax.tick_params(labelsize='12')
        cb1.set_label('A/m', fontsize='12', loc='center')
        cb1.update_ticks()

    # xticks = [0, (xend-xstart) // 2, xend-xstart - 1]
    # yticks = [0, zend // 2, zend - 1]

    xticks = [0, (xend-xstart-1) // 2, xend-xstart - 1]
    yticks = [0, (zend - 1) // 2, zend - 1]

    xticklabels = ['0', '{}'.format(l * (xend-xstart) // 2), '{}'.format(l * (xend-xstart))]
    yticklabels = ['0', '{}'.format(l * zend // 2), '{}'.format(l * zend)]

    ax.set_xticks(xticks)
    ax.set_yticks(yticks)

    ax.set_xticklabels(xticklabels, fontsize='12')
    ax.set_yticklabels(yticklabels, fontsize='12')
    ax.set_xlabel('Distance (m)', fontsize='12')
    ax.set_ylabel('Depth (m)', fontsize='12')

    plt.tight_layout()
    plt.savefig('{}.png'.format(name), dpi=600)
    plt.show(block=True)
# 直线带边框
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
        # 强制使用 origin='lower'，使y轴方向与数据一致
        ax.imshow(mask1, cmap=cmap, vmin=0, vmax=density)
        # for i in range(homo_mask.shape[0]):
        #     for j in range(homo_mask.shape[1]):
        #         # 检查右侧元素
        #         if j < homo_mask.shape[1] - 1 and homo_mask[i, j] != homo_mask[i, j + 1]:
        #             # 确定垂直边界线的上下端点
        #             top = i
        #             while top > 0 and homo_mask[top - 1, j] != homo_mask[top - 1, j + 1]:
        #                 top -= 1
        #             bottom = i
        #             while bottom < homo_mask.shape[0] - 1 and homo_mask[bottom + 1, j] != homo_mask[bottom + 1, j + 1]:
        #                 bottom += 1
        #             # 绘制垂直边界线 - 关键修正：反转y坐标
        #             ax.axvline(x=j + 0.5,
        #                        ymin=1 - (bottom + 1) / homo_mask.shape[0],
        #                        ymax=1 - top / homo_mask.shape[0],
        #                        color=(50 / 255, 255 / 255, 50 / 255),
        #                        linewidth=linewidth)
        #
        #         # 检查下侧元素
        #         if i < homo_mask.shape[0] - 1 and homo_mask[i, j] != homo_mask[i + 1, j]:
        #             # 确定水平边界线的左右端点
        #             left = j
        #             while left > 0 and homo_mask[i, left - 1] != homo_mask[i + 1, left - 1]:
        #                 left -= 1
        #             right = j
        #             while right < homo_mask.shape[1] - 1 and homo_mask[i, right + 1] != homo_mask[i + 1, right + 1]:
        #                 right += 1
        #             # 绘制水平边界线
        #             ax.axhline(y=i + 0.5, xmin=left / homo_mask.shape[1], xmax=(right + 1) / homo_mask.shape[1],
        #                        color=(50 / 255, 255 / 255, 50 / 255),
        #                        linewidth=linewidth)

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
        # ax1 = fig.add_axes((0.85, 0.375, 0.02, 0.35))
        # for i in range(homo_mask.shape[0]):
        #     for j in range(homo_mask.shape[1]):
        #         # 检查右侧元素
        #         if j < homo_mask.shape[1] - 1 and homo_mask[i, j] != homo_mask[i, j + 1]:
        #             # 确定垂直边界线的上下端点
        #             top = i
        #             # 修改：确保 top 不越界，并且在布尔值变化时继续查找
        #             while top > 0 and homo_mask[top - 1, j] != homo_mask[top - 1, j + 1]:
        #                 top -= 1
        #             bottom = i
        #             # 修改：确保 bottom 不越界，并且在布尔值变化时继续查找
        #             while bottom < homo_mask.shape[0] - 1 and homo_mask[bottom + 1, j] != homo_mask[bottom + 1, j + 1]:
        #                 bottom += 1
        #             # 绘制垂直边界线
        #             ax.axvline(x=j + 0.5,
        #                        ymin=1 - (bottom + 1) / homo_mask.shape[0],
        #                        ymax=1 - top / homo_mask.shape[0],
        #                        color=(50 / 255, 255 / 255, 50 / 255),
        #                        linewidth=linewidth)
        #
        #         # 检查下侧元素
        #         if i < homo_mask.shape[0] - 1 and homo_mask[i, j] != homo_mask[i + 1, j]:
        #             # 确定水平边界线的左右端点
        #             left = j
        #             while left > 0 and homo_mask[i, left - 1] != homo_mask[i + 1, left - 1]:
        #                 left -= 1
        #             right = j
        #             while right < homo_mask.shape[1] - 1 and homo_mask[i, right + 1] != homo_mask[i + 1, right + 1]:
        #                 right += 1
        #             # 绘制水平边界线
        #             ax.axhline(y=i + 0.5, xmin=left / homo_mask.shape[1], xmax=(right + 1) / homo_mask.shape[1],
        #                        color=(50 / 255, 255 / 255, 50 / 255),
        #                        linewidth=linewidth)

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
# 直线带边框-只画边框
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
    # mask1_th = mask1 > 0.11e3
    # mask2_th = mask2 > 3.5

    homo_mask = np.logical_and(mask1_th, mask2_th)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_axes((lef, bot, wid, hei))
    mask_color = (50 / 255, 255 / 255, 50 / 255)
    cmap = colors.ListedColormap(['none', mask_color])  # 'none' 表示透明背景
    # cmap = plt.get_cmap('Greens')
    # 强制使用 origin='lower'，使y轴方向与数据一致
    ax.imshow(homo_mask, cmap=cmap)
    # 画重力模型边框
    for i in range(mask1_th.shape[0]):
        for j in range(mask1_th.shape[1]):
            # 检查右侧元素
            if j < mask1_th.shape[1] - 1 and mask1_th[i, j] != mask1_th[i, j + 1]:
                # 确定垂直边界线的上下端点
                top = i
                # 修改：确保 top 不越界，并且在布尔值变化时继续查找
                while top > 0 and mask1_th[top - 1, j] != mask1_th[top - 1, j + 1]:
                    top -= 1
                bottom = i
                # 修改：确保 bottom 不越界，并且在布尔值变化时继续查找
                while bottom < mask1_th.shape[0] - 1 and mask1_th[bottom + 1, j] != mask1_th[bottom + 1, j + 1]:
                    bottom += 1
                # 绘制垂直边界线
                ax.axvline(x=j + 0.5,
                           ymin=1 - (bottom + 1) / mask1_th.shape[0],
                           ymax=1 - top / mask1_th.shape[0],
                           color=(255 / 255, 0 / 255, 0 / 255),
                           linewidth=linewid)

            # 检查下侧元素
            if i < mask1_th.shape[0] - 1 and mask1_th[i, j] != mask1_th[i + 1, j]:
                # 确定水平边界线的左右端点
                left = j
                while left > 0 and mask1_th[i, left - 1] != mask1_th[i + 1, left - 1]:
                    left -= 1
                right = j
                while right < mask1_th.shape[1] - 1 and mask1_th[i, right + 1] != mask1_th[i + 1, right + 1]:
                    right += 1
                # 绘制水平边界线
                ax.axhline(y=i + 0.5, xmin=left / mask1_th.shape[1], xmax=(right + 1) / mask1_th.shape[1],
                           color=(255 / 255, 0 / 255, 0 / 255),
                           linewidth=linewid)
    # 画磁力模型边框
    for i in range(mask2_th.shape[0]):
        for j in range(mask2_th.shape[1]):
            # 检查右侧元素
            if j < mask2_th.shape[1] - 1 and mask2_th[i, j] != mask2_th[i, j + 1]:
                # 确定垂直边界线的上下端点
                top = i
                # 修改：确保 top 不越界，并且在布尔值变化时继续查找
                while top > 0 and mask2_th[top - 1, j] != mask2_th[top - 1, j + 1]:
                    top -= 1
                bottom = i
                # 修改：确保 bottom 不越界，并且在布尔值变化时继续查找
                while bottom < mask2_th.shape[0] - 1 and mask2_th[bottom + 1, j] != mask2_th[bottom + 1, j + 1]:
                    bottom += 1
                # 绘制垂直边界线
                ax.axvline(x=j + 0.5,
                           ymin=1 - (bottom + 1) / mask2_th.shape[0],
                           ymax=1 - top / mask2_th.shape[0],
                           color=(0 / 255, 0 / 255, 255 / 255),
                           linewidth=linewid)

            # 检查下侧元素
            if i < mask2_th.shape[0] - 1 and mask2_th[i, j] != mask2_th[i + 1, j]:
                # 确定水平边界线的左右端点
                left = j
                while left > 0 and mask2_th[i, left - 1] != mask2_th[i + 1, left - 1]:
                    left -= 1
                right = j
                while right < mask2_th.shape[1] - 1 and mask2_th[i, right + 1] != mask2_th[i + 1, right + 1]:
                    right += 1
                # 绘制水平边界线
                ax.axhline(y=i + 0.5, xmin=left / mask2_th.shape[1], xmax=(right + 1) / mask2_th.shape[1],
                           color=(0 / 255, 0 / 255, 255 / 255),
                           linewidth=linewid)

    # # 画同源部分边框
    # for i in range(homo_mask.shape[0]):
    #     for j in range(homo_mask.shape[1]):
    #         # 检查右侧元素
    #         if j < homo_mask.shape[1] - 1 and homo_mask[i, j] != homo_mask[i, j + 1]:
    #             # 确定垂直边界线的上下端点
    #             top = i
    #             # 修改：确保 top 不越界，并且在布尔值变化时继续查找
    #             while top > 0 and homo_mask[top - 1, j] != homo_mask[top - 1, j + 1]:
    #                 top -= 1
    #             bottom = i
    #             # 修改：确保 bottom 不越界，并且在布尔值变化时继续查找
    #             while bottom < homo_mask.shape[0] - 1 and homo_mask[bottom + 1, j] != homo_mask[bottom + 1, j + 1]:
    #                 bottom += 1
    #             # 绘制垂直边界线
    #             ax.axvline(x=j + 0.5,
    #                        ymin=1 - (bottom + 1) / homo_mask.shape[0],
    #                        ymax=1 - top / homo_mask.shape[0],
    #                        color=(50 / 255, 255 / 255, 50 / 255),
    #                        linewidth=linewid)
    #
    #         # 检查下侧元素
    #         if i < homo_mask.shape[0] - 1 and homo_mask[i, j] != homo_mask[i + 1, j]:
    #             # 确定水平边界线的左右端点
    #             left = j
    #             while left > 0 and homo_mask[i, left - 1] != homo_mask[i + 1, left - 1]:
    #                 left -= 1
    #             right = j
    #             while right < homo_mask.shape[1] - 1 and homo_mask[i, right + 1] != homo_mask[i + 1, right + 1]:
    #                 right += 1
    #             # 绘制水平边界线
    #             ax.axhline(y=i + 0.5, xmin=left / homo_mask.shape[1], xmax=(right + 1) / homo_mask.shape[1], color=(50/255, 255/255, 50/255),
    #                        linewidth=linewid)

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


# #画xoy截面密度图
# 简单
def plot_xoy(model, depth_grid, dtype, name):
    fig = plt.figure(figsize=(8, 6))
    ax = fig.gca()
    if dtype == 'grav':
        cmap = plt.get_cmap('Reds')
        plt.imshow(model[:, :, depth_grid].T, cmap=cmap)
        ax.invert_yaxis()
        ax1 = fig.add_axes((toleft, tobottom, width, height))
        norm = mpl.colors.Normalize(vmin=0, vmax=density / 1000)
        cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax1, orientation='vertical')
        cb1.set_ticks(np.arange(0, density / 1000 + 0.1, density / 1000 / 3))
        cb1.ax.tick_params(labelsize=fontsize)
        cb1.set_label('g/cm³', fontsize=fontsize, loc='center')
        cb1.update_ticks()

    if dtype == 'mag':
        cmap = plt.get_cmap('Blues')
        plt.imshow(model[:, :, depth_grid].T, cmap=cmap)
        ax.invert_yaxis()
        ax1 = fig.add_axes((toleft, tobottom, width, height))
        norm = mpl.colors.Normalize(vmin=0, vmax=magnetization)
        cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax1, orientation='vertical')
        cb1.set_ticks(np.arange(0, magnetization, magnetization/3))
        cb1.ax.tick_params(labelsize='12')
        cb1.set_label('A/m', fontsize='12', loc='center')
        cb1.update_ticks()

    xticks = [0, nx // 2, nx - 1]
    yticks = [0, ny // 2, ny - 1]

    xticklabels = ['0', '{}'.format(l * nx // 2), '{}'.format(l * nx)]
    yticklabels = ['0', '{}'.format(l * ny // 2), '{}'.format(l * ny)]

    ax.set_xticks(xticks)
    ax.set_yticks(yticks)

    ax.set_xticklabels(xticklabels, fontsize='12')
    ax.set_yticklabels(yticklabels, fontsize='12')
    ax.set_title('Depth = {}m'.format(depth_grid * l), fontsize='12')
    ax.set_xlabel('Easting (m)', fontsize='12')
    ax.set_ylabel('Northing (m)', fontsize='12')

    plt.tight_layout()
    plt.savefig('{}.png'.format(name), dpi=600)
    plt.show(block=True)
# 带边框
def plot_xoy_with_border(model_pre, model_true, depth_grid, dtype, name):
    labelfont = fontsize
    tru_mask = model_true[:, :, depth_grid].T
    threshold = 0
    tru_mask = tru_mask > threshold
    pre_mask = model_pre

    fig = plt.figure(figsize=(8, 6))
    ax = fig.gca()
    if dtype == 'grav':
        cmap = plt.get_cmap('Reds')
        ax.imshow(pre_mask[:, :, depth_grid].T, cmap=cmap)
        for i in range(tru_mask.shape[0]):
            for j in range(tru_mask.shape[1]):
                # 检查右侧元素
                if j < tru_mask.shape[1] - 1 and tru_mask[i, j] != tru_mask[i, j + 1]:
                    # 确定垂直边界线的上下端点
                    top = i
                    # 修改：确保 top 不越界，并且在布尔值变化时继续查找
                    while top > 0 and tru_mask[top - 1, j] != tru_mask[top - 1, j + 1]:
                        top -= 1
                    bottom = i
                    # 修改：确保 bottom 不越界，并且在布尔值变化时继续查找
                    while bottom < tru_mask.shape[0] - 1 and tru_mask[bottom + 1, j] != tru_mask[bottom + 1, j + 1]:
                        bottom += 1
                    # 绘制垂直边界线
                    # 修改：将 ymin 和 ymax 对应的端点修正，避免平移
                    ax.axvline(x=j + 0.5, ymin=top / tru_mask.shape[0], ymax=(bottom + 1) / tru_mask.shape[0], color=(50/255, 255/255, 50/255),
                               linewidth=linewidth)

                # 检查下侧元素
                if i < tru_mask.shape[0] - 1 and tru_mask[i, j] != tru_mask[i + 1, j]:
                    # 确定水平边界线的左右端点
                    left = j
                    while left > 0 and tru_mask[i, left - 1] != tru_mask[i + 1, left - 1]:
                        left -= 1
                    right = j
                    while right < tru_mask.shape[1] - 1 and tru_mask[i, right + 1] != tru_mask[i + 1, right + 1]:
                        right += 1
                    # 绘制水平边界线
                    ax.axhline(y=i + 0.5, xmin=left / tru_mask.shape[1], xmax=(right + 1) / tru_mask.shape[1], color=(50/255, 255/255, 50/255),
                               linewidth=linewidth)
        ax.invert_yaxis()

        ax1 = fig.add_axes((0.85, tobottom, width, height))
        norm = mpl.colors.Normalize(vmin=0, vmax=density / 1000)
        cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax1, orientation='vertical')
        cb1.set_ticks(np.arange(0, density / 1000 + 0.1, density / 1000 / 3))
        cb1.ax.tick_params(labelsize=labelfont)
        ax1.set_title('g/cm³', fontsize=fontsize, rotation=0, y=1.05)
        ax1.title.set_horizontalalignment('center')
        cb1.update_ticks()
    if dtype == 'mag':
        cmap = plt.get_cmap('Blues')
        ax.imshow(pre_mask[:, :, depth_grid].T, cmap=cmap)
        for i in range(tru_mask.shape[0]):
            for j in range(tru_mask.shape[1]):
                # 检查右侧元素
                if j < tru_mask.shape[1] - 1 and tru_mask[i, j] != tru_mask[i, j + 1]:
                    # 确定垂直边界线的上下端点
                    top = i
                    # 修改：确保 top 不越界，并且在布尔值变化时继续查找
                    while top > 0 and tru_mask[top - 1, j] != tru_mask[top - 1, j + 1]:
                        top -= 1
                    bottom = i
                    # 修改：确保 bottom 不越界，并且在布尔值变化时继续查找
                    while bottom < tru_mask.shape[0] - 1 and tru_mask[bottom + 1, j] != tru_mask[bottom + 1, j + 1]:
                        bottom += 1
                    # 绘制垂直边界线
                    # 修改：将 ymin 和 ymax 对应的端点修正，避免平移
                    ax.axvline(x=j + 0.5, ymin=top / tru_mask.shape[0], ymax=(bottom + 1) / tru_mask.shape[0], color=(50/255, 255/255, 50/255),
                               linewidth=linewidth)

                # 检查下侧元素
                if i < tru_mask.shape[0] - 1 and tru_mask[i, j] != tru_mask[i + 1, j]:
                    # 确定水平边界线的左右端点
                    left = j
                    while left > 0 and tru_mask[i, left - 1] != tru_mask[i + 1, left - 1]:
                        left -= 1
                    right = j
                    while right < tru_mask.shape[1] - 1 and tru_mask[i, right + 1] != tru_mask[i + 1, right + 1]:
                        right += 1
                    # 绘制水平边界线
                    ax.axhline(y=i + 0.5, xmin=left / tru_mask.shape[1], xmax=(right + 1) / tru_mask.shape[1], color=(50/255, 255/255, 50/255),
                               linewidth=linewidth)
        ax.invert_yaxis()

        ax1 = fig.add_axes((0.85, tobottom, width, height))
        norm = mpl.colors.Normalize(vmin=0, vmax=magnetization)
        cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax1, orientation='vertical')
        cb1.set_ticks(np.arange(0, magnetization+1, magnetization/3))
        cb1.ax.tick_params(labelsize=labelfont)
        ax1.set_title('A/m', fontsize=fontsize, rotation=0, y=1.05)
        ax1.title.set_horizontalalignment('center')
        cb1.update_ticks()

    # xticks = [0, nx // 2, nx - 1]
    # yticks = [0, ny // 2, ny - 1]
    #
    # xticklabels = ['0', '{}'.format(l * nx // 2), '{}'.format(l * nx)]
    # yticklabels = ['0', '{}'.format(l * ny // 2), '{}'.format(l * ny)]

    xticks = [0,10,20,30,40,50]
    yticks = [0,10,20,30,40,50,60]

    xticklabels = ['0', '3000', '6000', '9000', '12000', '15000']
    yticklabels = ['0', '3000', '6000', '9000', '12000', '15000', '18000']

    ax.set_xticks(xticks)
    ax.set_yticks(yticks)

    ax.set_xticklabels(xticklabels, fontsize=labelfont)
    ax.set_yticklabels(yticklabels, fontsize=labelfont)
    ax.set_title('Depth = {}m'.format(depth_grid * l), fontsize=labelfont)
    ax.set_xlabel('Easting (m)', fontsize=labelfont)
    ax.set_ylabel('Northing (m)', fontsize=labelfont)

    plt.tight_layout()
    plt.savefig('{}.png'.format(name), dpi=600)
    plt.show(block=True)
# 带边框（重磁边界整合到同一图中）
def plot_xoy_with_border_combined(model1_pre, model1_true, model2_true, homo_true, depth_grid, dtype, name):
    labelfont = fontsize
    tru_mask1 = model1_true[:, :, depth_grid].T
    tru_mask2 = model2_true[:, :, depth_grid].T
    tru_mask3 = homo_true[:, :, depth_grid].T
    threshold = 0
    tru_mask1 = tru_mask1 > threshold
    tru_mask2 = tru_mask2 > threshold
    tru_mask3 = tru_mask3 > threshold
    pre_mask = model1_pre
    fig = plt.figure(figsize=(8, 6))
    ax = fig.gca()
    ax1 = fig.add_axes((0.85, tobottom, width, height))
    if dtype == 'grav':
        model1_linecolor = 'red'
        model2_linecolor = 'blue'
        homo_linecolor = (50/255, 255/255, 50/255)
        cmap = plt.get_cmap('Reds')
        norm = mpl.colors.Normalize(vmin=0, vmax=density / 1000)
        cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax1, orientation='vertical')
        cb1.set_ticks(np.arange(0, density / 1000 + 0.1, density / 1000 / 3))
        cb1.ax.tick_params(labelsize=labelfont)
        ax1.set_title('g/cm³', fontsize=fontsize, rotation=0, y=1.05)
        ax1.title.set_horizontalalignment('center')
        cb1.update_ticks()
        ax.imshow(pre_mask[:, :, depth_grid].T, cmap=cmap, origin='lower')
    if dtype == 'mag':
        model1_linecolor = 'blue'
        model2_linecolor = 'red'
        homo_linecolor = (50/255, 255/255, 50/255)
        cmap = plt.get_cmap('Blues')
        norm = mpl.colors.Normalize(vmin=0, vmax=magnetization)
        cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax1, orientation='vertical')
        cb1.set_ticks(np.arange(0, magnetization + 1, magnetization / 3))
        cb1.ax.tick_params(labelsize=labelfont)
        ax1.set_title('A/m', fontsize=fontsize, rotation=0, y=1.05)
        ax1.title.set_horizontalalignment('center')
        cb1.update_ticks()
        ax.imshow(pre_mask[:, :, depth_grid].T, cmap=cmap, origin='lower')
    for i in range(tru_mask1.shape[0]):
        for j in range(tru_mask1.shape[1]):
            # 检查右侧元素
            if j < tru_mask1.shape[1] - 1 and tru_mask1[i, j] != tru_mask1[i, j + 1]:
                # 确定垂直边界线的上下端点
                top = i
                # 修改：确保 top 不越界，并且在布尔值变化时继续查找
                while top > 0 and tru_mask1[top - 1, j] != tru_mask1[top - 1, j + 1]:
                    top -= 1
                bottom = i
                # 修改：确保 bottom 不越界，并且在布尔值变化时继续查找
                while bottom < tru_mask1.shape[0] - 1 and tru_mask1[bottom + 1, j] != tru_mask1[bottom + 1, j + 1]:
                    bottom += 1
                # 绘制垂直边界线
                # 修改：将 ymin 和 ymax 对应的端点修正，避免平移
                ax.axvline(x=j + 0.5, ymin=top / tru_mask1.shape[0], ymax=(bottom + 1) / tru_mask1.shape[0], color=model1_linecolor,
                           linewidth=linewidth)

            # 检查下侧元素
            if i < tru_mask1.shape[0] - 1 and tru_mask1[i, j] != tru_mask1[i + 1, j]:
                # 确定水平边界线的左右端点
                left = j
                while left > 0 and tru_mask1[i, left - 1] != tru_mask1[i + 1, left - 1]:
                    left -= 1
                right = j
                while right < tru_mask1.shape[1] - 1 and tru_mask1[i, right + 1] != tru_mask1[i + 1, right + 1]:
                    right += 1
                # 绘制水平边界线
                ax.axhline(y=i + 0.5, xmin=left / tru_mask1.shape[1], xmax=(right + 1) / tru_mask1.shape[1], color=model1_linecolor,
                           linewidth=linewidth)
        ax.invert_yaxis()

    for i in range(tru_mask2.shape[0]):
        for j in range(tru_mask2.shape[1]):
            # 检查右侧元素
            if j < tru_mask2.shape[1] - 1 and tru_mask2[i, j] != tru_mask2[i, j + 1]:
                # 确定垂直边界线的上下端点
                top = i
                # 修改：确保 top 不越界，并且在布尔值变化时继续查找
                while top > 0 and tru_mask2[top - 1, j] != tru_mask2[top - 1, j + 1]:
                    top -= 1
                bottom = i
                # 修改：确保 bottom 不越界，并且在布尔值变化时继续查找
                while bottom < tru_mask2.shape[0] - 1 and tru_mask2[bottom + 1, j] != tru_mask2[bottom + 1, j + 1]:
                    bottom += 1
                # 绘制垂直边界线
                # 修改：将 ymin 和 ymax 对应的端点修正，避免平移
                ax.axvline(x=j + 0.5, ymin=top / tru_mask2.shape[0], ymax=(bottom + 1) / tru_mask2.shape[0], color=model2_linecolor,
                           linewidth=linewidth)

            # 检查下侧元素
            if i < tru_mask2.shape[0] - 1 and tru_mask2[i, j] != tru_mask2[i + 1, j]:
                # 确定水平边界线的左右端点
                left = j
                while left > 0 and tru_mask2[i, left - 1] != tru_mask2[i + 1, left - 1]:
                    left -= 1
                right = j
                while right < tru_mask2.shape[1] - 1 and tru_mask2[i, right + 1] != tru_mask2[i + 1, right + 1]:
                    right += 1
                # 绘制水平边界线
                ax.axhline(y=i + 0.5, xmin=left / tru_mask2.shape[1], xmax=(right + 1) / tru_mask2.shape[1], color=model2_linecolor,
                           linewidth=linewidth)
        ax.invert_yaxis()

    for i in range(tru_mask3.shape[0]):
        for j in range(tru_mask3.shape[1]):
            # 检查右侧元素
            if j < tru_mask3.shape[1] - 1 and tru_mask3[i, j] != tru_mask3[i, j + 1]:
                # 确定垂直边界线的上下端点
                top = i
                # 修改：确保 top 不越界，并且在布尔值变化时继续查找
                while top > 0 and tru_mask3[top - 1, j] != tru_mask3[top - 1, j + 1]:
                    top -= 1
                bottom = i
                # 修改：确保 bottom 不越界，并且在布尔值变化时继续查找
                while bottom < tru_mask3.shape[0] - 1 and tru_mask3[bottom + 1, j] != tru_mask3[bottom + 1, j + 1]:
                    bottom += 1
                # 绘制垂直边界线
                # 修改：将 ymin 和 ymax 对应的端点修正，避免平移
                ax.axvline(x=j + 0.5, ymin=top / tru_mask3.shape[0], ymax=(bottom + 1) / tru_mask3.shape[0], color=homo_linecolor,
                           linewidth=linewidth+1, linestyle='-')

            # 检查下侧元素
            if i < tru_mask3.shape[0] - 1 and tru_mask3[i, j] != tru_mask3[i + 1, j]:
                # 确定水平边界线的左右端点
                left = j
                while left > 0 and tru_mask3[i, left - 1] != tru_mask3[i + 1, left - 1]:
                    left -= 1
                right = j
                while right < tru_mask3.shape[1] - 1 and tru_mask3[i, right + 1] != tru_mask3[i + 1, right + 1]:
                    right += 1
                # 绘制水平边界线
                ax.axhline(y=i + 0.5, xmin=left / tru_mask3.shape[1], xmax=(right + 1) / tru_mask3.shape[1], color=homo_linecolor,
                           linewidth=linewidth+1, linestyle='-')
        ax.invert_yaxis()


    xticks = [0,10,20,30,40,50]
    yticks = [0,10,20,30,40,50,60]
    xticklabels = ['0', '3000', '6000', '9000', '12000', '15000']
    yticklabels = ['0', '3000', '6000', '9000', '12000', '15000', '18000']
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels(xticklabels, fontsize=labelfont)
    ax.set_yticklabels(yticklabels, fontsize=labelfont)
    ax.set_title('Depth = {}m'.format(depth_grid * l), fontsize=labelfont)
    ax.set_xlabel('Easting (m)', fontsize=labelfont)
    ax.set_ylabel('Northing (m)', fontsize=labelfont)
    plt.tight_layout()
    plt.savefig('{}.png'.format(name), dpi=600)
    plt.show(block=True)


# 画fielddata重力异常等值线图
def plot_contour_field(d):
    fig = plt.figure(figsize=(6, 3.8))
    cf = plt.contourf(d, 6, cmap='jet')
    contour1 = plt.contour(cf, levels=cf.levels, colors='k', linewidths=0.7)
    cbar = fig.colorbar(cf, label='mGal')
    cbar.update_ticks()
    plt.xticks(np.arange(0, 86, 42.5), ('0', '1290', '2580'))
    plt.xlabel('Easting (m)')
    plt.yticks(np.arange(0, 67, 33), ('0', '1005', '2010'))
    plt.ylabel('Northing (m)')
    plt.tick_params(bottom=False, top=False, left=False, right=False)
    plt.tight_layout()
# 画32*32重力异常等值线图
def plot_contour_d32(d, type):
    fig = plt.figure(figsize=(6, 3.8))
    cf = plt.contourf(d, 6, cmap='jet')
    contour1 = plt.contour(cf, levels=cf.levels, colors='k', linewidths=0.7)
    if type == 'grav':
        cbar = fig.colorbar(cf, label='mGal')
        cbar.update_ticks()
    if type == 'mag':
        cbar = fig.colorbar(cf, label='nT')
        cbar.update_ticks()
    # plt.xticks(np.arange(0, 64, 31.5), ('0', '1280', '2560'))
    plt.xticks(np.arange(0, 26, 12.5), ('0', '520', '1040'))
    plt.xlabel('Easting (m)')
    # plt.yticks(np.arange(0, 64, 31.5), ('0', '1280', '2560'))
    plt.yticks(np.arange(0, 26, 12.5), ('0', '520', '1040'))
    plt.ylabel('Northing (m)')
    plt.tick_params(bottom=False, top=False, left=False, right=False)
    plt.tight_layout()
    plt.show()
# 画syn重力异常等值线图
def plot_contour_d_syn(d, dtype):
    fig = plt.figure(figsize=(8, 4))
    ax = fig.gca()
    cf = plt.contourf(d, 6, cmap='jet')
    contour1 = plt.contour(cf, levels=cf.levels, colors='k', linewidths=0.7)
    if dtype == 'grav':
        cbar = fig.colorbar(cf, label='mGal')
        cbar.update_ticks()
    if dtype == 'mag':
        cbar = fig.colorbar(cf, label='nT')
        cbar.update_ticks()
    plt.xticks(np.arange(0, nx, 1),['0'] + [" "] * int((nx - 3) // 2) + ['960'] + [" "] * int((nx - 3) // 2 + 1) + ['1920'], fontsize='15')
    ax.set_xlabel('Easting (m)', labelpad=4, fontsize='15')
    plt.yticks(np.arange(0, ny, 1),['0'] + [" "] * int((ny - 3) // 2) + ['720'] + [" "] * int((ny - 3) // 2 + 1) + ['1440'], fontsize='15')
    ax.set_ylabel('Northing (m)', labelpad=4, fontsize='15')
    plt.tight_layout()
    plt.show(block=True)
# 画Jining—syn重力异常等值线图
def plot_contour_d_Jining(d, dtype, name):
    norm_grav = Normalize(-3, 16)
    norm_mag = Normalize(-500, 3750)
    # # 生成 x 和 y 坐标
    fig = plt.figure(figsize=(8,7))
    ax = fig.add_axes((0.13, 0.13, 0.7, 0.8))
    # cf = plt.contourf(d, levels=17, cmap='rainbow', aspect='auto')
    # level = plt.contour(cf, levels=cf.levels, colors='k', linewidths=0.5)
    if dtype == 'grav':
        # cf = plt.contourf(d, levels=17, cmap='rainbow', aspect='auto', norm= norm_grav)
        cb_levels = np.linspace(-3, 16, 20)
        cmap = plt.cm.rainbow
        cb_colors = cmap(np.linspace(0, 1, 19))  # 提取 18 个颜色
        custom_cmap = ListedColormap(cb_colors)  # 创建自定义颜色映射
        # 绘制填色等值线图，使用自定义的颜色映射和 norm
        contourf = plt.contourf(d, levels=cb_levels, cmap=custom_cmap, norm=norm_grav)
        contour = plt.contour(contourf, levels=cb_levels, colors='k', linewidths=0.5)
        ax1 = fig.add_axes((0.87, tobottom, width, height))
        # cbar = fig.colorbar(cf, cax=ax1)
        # cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm_grav, cmap='rainbow'), cax=ax1, ticks=cb_levels)
        # 添加颜色条，显示 18 个颜色段
        tick_indices = slice(0, len(cb_levels), 3)  # 步长为 3，即每 3 个点取一个
        cbar = plt.colorbar(contourf, cax=ax1, ticks=cb_levels[tick_indices])
        ax1.set_title('mGal', fontsize=fontsize, rotation=0, y=1.05)
        ax1.title.set_horizontalalignment('center')
        cbar.ax.tick_params(labelsize=fontsize)
        cbar.update_ticks()
    if dtype == 'mag':
        # cf = plt.contourf(d, levels=17, cmap='rainbow', aspect='auto', norm= norm_grav)
        cb_levels = np.linspace(-500, 3750, 18)
        cmap = plt.cm.rainbow
        cb_colors = cmap(np.linspace(0, 1, 18))  # 提取 18 个颜色
        custom_cmap = ListedColormap(cb_colors)  # 创建自定义颜色映射
        # 绘制填色等值线图，使用自定义的颜色映射和 norm
        contourf = plt.contourf(d, levels=cb_levels, cmap=custom_cmap, norm=norm_mag)
        contour = plt.contour(contourf, levels=cb_levels, colors='k', linewidths=0.5)
        ax1 = fig.add_axes((0.87, tobottom, width, height))
        # cbar = fig.colorbar(cf, cax=ax1)
        # cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm_grav, cmap='rainbow'), cax=ax1, ticks=cb_levels)
        # 添加颜色条，显示 18 个颜色段
        tick_indices = slice(0, len(cb_levels), 2)  # 步长为 3，即每 3 个点取一个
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


def plot_contour_d_Jining_auto(d, dtype, name):
    # # 生成 x 和 y 坐标
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_axes((0.13, 0.13, 0.7, 0.8))
    max_val = d.max()
    min_val = d.min()
    print(max_val)
    print(min_val)
    def nearest_num(x, target, direction):
        # 计算x除以target的商
        quotient = x / target
        if direction == 'down':
            # 向下寻找：不大于x的最大偶数（商向下取整后乘2）
            k = math.floor(quotient)
            return target * k
        if direction == 'up':
            # 向上寻找：不小于x的最小偶数（商向上取整后乘2）
            k = math.ceil(quotient)
            return target * k

    if dtype == 'grav':
        low = nearest_num(min_val, 2, 'down')
        high = nearest_num(max_val, 2, 'up')
        print('low:', low, 'high:', high)
        cb_levels = np.linspace(low, high, 1+(high-low)//2)
        cmap = plt.cm.rainbow
        cb_colors = cmap(np.linspace(0, 1, (high-low)//2))  # 提取颜色
        print('colors:', (high-low)//2)
        print('ticks:', len(cb_levels))
        custom_cmap = ListedColormap(cb_colors)  # 创建自定义颜色映射
        # 绘制填色等值线图，使用自定义的颜色映射和 norm
        contourf = plt.contourf(d, levels=cb_levels, cmap=custom_cmap)
        contour = plt.contour(contourf, levels=cb_levels, colors='k', linewidths=0.5)
        ax1 = fig.add_axes((0.87, tobottom, width, height))
        # 添加颜色条，显示 18 个颜色段
        tick_indices = slice(0, len(cb_levels), 2)  # 步长为 3，即每 3 个点取一个
        cbar = plt.colorbar(contourf, cax=ax1, ticks=cb_levels[tick_indices])
        ax1.set_title('mGal', fontsize=fontsize, rotation=0, y=1.05)
        ax1.title.set_horizontalalignment('center')
        cbar.ax.tick_params(labelsize=fontsize)
        cbar.update_ticks()
    if dtype == 'mag':
        low = nearest_num(min_val, 500, 'down')
        high = nearest_num(max_val, 500, 'up')
        print('low:', low, 'high:', high)
        cb_levels = np.linspace(low, high, 1+(high-low)//500)
        cmap = plt.cm.rainbow
        cb_colors = cmap(np.linspace(0, 1, (high-low)//500))  # 提取颜色
        print('colors:', (high-low)//500)
        print('ticks:', len(cb_levels))
        custom_cmap = ListedColormap(cb_colors)  # 创建自定义颜色映射
        # 绘制填色等值线图，使用自定义的颜色映射和 norm
        contourf = plt.contourf(d, levels=cb_levels, cmap=custom_cmap)
        contour = plt.contour(contourf, levels=cb_levels, colors='k', linewidths=0.5)
        ax1 = fig.add_axes((0.87, tobottom, width, height))

        # 添加颜色条，显示 18 个颜色段
        tick_indices = slice(0, len(cb_levels), 2)  # 步长为 3，即每 3 个点取一个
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


def plot_contour_d_Jining_res_auto(d, dtype, name, low, high, ncolor, tick_interval):
    # # 生成 x 和 y 坐标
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
        cb_colors = cmap(np.linspace(0, 1, ncolor)) # 提取颜色
        custom_cmap = ListedColormap(cb_colors)  # 创建自定义颜色映射
        contourf = plt.contourf(d, levels=cb_levels, cmap=custom_cmap)
        contour = plt.contour(contourf, levels=cb_levels, colors='k', linewidths=0.5)
        ax1 = fig.add_axes((0.87, tobottom, width, height))
        tick_indices = slice(0, len(cb_levels), tick_interval)  # 步长为 3，即每 3 个点取一个
        cbar = plt.colorbar(contourf, cax=ax1, ticks=cb_levels[tick_indices])
        ax1.set_title('mGal', fontsize=fontsize, rotation=0, y=1.05)
        ax1.title.set_horizontalalignment('center')
        cbar.ax.tick_params(labelsize=fontsize)
        cbar.update_ticks()
    if dtype == 'mag':
        d = np.clip(d, a_min=low, a_max=high)
        cb_levels = np.linspace(low, high, ncolor + 1)
        cmap = plt.cm.rainbow
        cb_colors = cmap(np.linspace(0, 1, ncolor))  # 提取颜色
        custom_cmap = ListedColormap(cb_colors)  # 创建自定义颜色映射
        contourf = plt.contourf(d, levels=cb_levels, cmap=custom_cmap)
        contour = plt.contour(contourf, levels=cb_levels, colors='k', linewidths=0.5)
        ax1 = fig.add_axes((0.87, tobottom, width, height))
        tick_indices = slice(0, len(cb_levels), tick_interval)  # 步长为 3，即每 3 个点取一个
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

def plot_contour_d_Jining_res_manual(d, dtype, name):
    # # 生成 x 和 y 坐标
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_axes((0.13, 0.13, 0.7, 0.8))
    max_val = d.max()
    min_val = d.min()
    print(min_val)
    print(max_val)

    def nearest_num(x, target, direction):
        # 计算x除以2的商
        quotient = x / target
        if direction == 'down':
            # 向下寻找：
            k = math.floor(quotient)
            return target * k
        if direction == 'up':
            # 向上寻找：
            k = math.ceil(quotient)
            return target * k

    if dtype == 'grav':
        low = -0.9
        high = 0.9
        d = np.clip(d, a_min=low, a_max=high)
        cb_levels = np.linspace(low, high, 18 + 1)
        print(high)
        print(low)
        cmap = plt.cm.rainbow
        cb_colors = cmap(np.linspace(0, 1, 18)) # 提取颜色
        custom_cmap = ListedColormap(cb_colors)  # 创建自定义颜色映射
        contourf = plt.contourf(d, levels=cb_levels, cmap=custom_cmap)
        contour = plt.contour(contourf, levels=cb_levels, colors='k', linewidths=0.5)
        ax1 = fig.add_axes((0.87, tobottom, width, height))
        tick_indices = slice(0, len(cb_levels), 3)  # 步长为 3，即每 3 个点取一个
        cbar = plt.colorbar(contourf, cax=ax1, ticks=cb_levels[tick_indices])
        ax1.set_title('mGal', fontsize=fontsize, rotation=0, y=1.05)
        ax1.title.set_horizontalalignment('center')
        cbar.ax.tick_params(labelsize=fontsize)
        cbar.update_ticks()
    if dtype == 'mag':
        low = -400
        high = 400
        print(high)
        print(low)
        d = np.clip(d, a_min=low, a_max=high)
        cb_levels = np.linspace(low, high, 16 + 1)
        cmap = plt.cm.rainbow
        cb_colors = cmap(np.linspace(0, 1, 16))  # 提取颜色
        custom_cmap = ListedColormap(cb_colors)  # 创建自定义颜色映射
        contourf = plt.contourf(d, levels=cb_levels, cmap=custom_cmap)
        contour = plt.contour(contourf, levels=cb_levels, colors='k', linewidths=0.5)
        ax1 = fig.add_axes((0.87, tobottom, width, height))
        tick_indices = slice(0, len(cb_levels), 2)  # 步长为 3，即每 3 个点取一个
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



# 画物性交会图
def plot_property_crossplot(gravity_tensor, magnetic_tensor,name,
                            density_unit='g/cm³', magnetization_unit='A/m',
                            color='blue', alpha=0.3, figsize=(8, 6)):
    """
    绘制重磁物性参数交汇图

    参数：
    gravity_tensor : 3D numpy数组
        重力反演结果（密度）三维张量
    magnetic_tensor : 3D numpy数组
        磁力反演结果（磁化强度）三维张量
    density_unit : str, 可选
        密度单位（默认：g/cm³）
    magnetization_unit : str, 可选
        磁化强度单位（默认：A/m）
    color : str, 可选
        散点颜色（默认：blue）
    alpha : float, 可选
        透明度（默认：0.3）
    figsize : tuple, 可选
        图像尺寸（默认：(8,6)）
    """

    # 数据校验
    if not isinstance(gravity_tensor, np.ndarray) or not isinstance(magnetic_tensor, np.ndarray):
        raise TypeError("Inputs must be numpy arrays")

    if gravity_tensor.ndim != 3 or magnetic_tensor.ndim != 3:
        raise ValueError("Input tensors must be 3D arrays")

    if gravity_tensor.shape != magnetic_tensor.shape:
        raise ValueError("Input tensors must have the same dimensions")

    w_grav = 0
    w_mag = 0
    # 展平三维数据
    densities = gravity_tensor.ravel()
    magnetizations = magnetic_tensor.ravel()

    # 保留大于截断值的模型区域（非掩码）
    densities_th = np.where(densities >= w_grav, densities, 0)
    magnetizations_th = np.where(magnetizations >= w_mag, magnetizations, 0)

    # 创建图形
    plt.figure(figsize=figsize)
    scatter = plt.scatter(densities,
                          magnetizations,
                          c=color,
                          alpha=alpha,
                          edgecolors='none',
                          s=10)

    # 添加标签和标题
    plt.xlabel(f'Density ({density_unit})', fontsize=15)
    plt.ylabel(f'Magnetization ({magnetization_unit})', fontsize=15)
    plt.tick_params(axis='both', labelsize=15)

    # 设置密度坐标轴刻度
    plt.xticks(np.arange(0, 0.81, 0.1))
    # 设置磁化强度坐标轴刻度
    plt.yticks(np.arange(0, 39.1, 3))
    # 设置坐标轴范围
    plt.xlim(-0.033, 0.833)
    plt.ylim(-1, 40)
    # plt.title('Density vs Magnetization Crossplot', fontsize=14)
    # 添加网格和样式调整
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()

    # 显示图形
    plt.savefig('{}.png'.format(name), dpi=600)
    plt.show()
# 画重建精度散点图
def plot_recon_acc(gravity_tensor, magnetic_tensor, homo_tensor,
                   gravity_mean, magnetic_mean, homo_mean,
                   loc, name,
                   color_gravity='red', color_magnetic='blue', color_homo='green',
                   alpha=0.3, figsize=(8, 6)):
    """
    绘制全验证集重磁模型重建精度曲线图（对比XNet、VNetMML）
    验证集：23040个数据对
    """
    # 将 list 转换为 numpy 数组
    if isinstance(gravity_tensor, list):
        gravity_tensor = np.array([gravity_tensor])
    if isinstance(magnetic_tensor, list):
        magnetic_tensor = np.array([magnetic_tensor])
    if isinstance(homo_tensor, list):
        homo_tensor = np.array([homo_tensor])
    # 数据校验
    if not isinstance(gravity_tensor, np.ndarray) or not isinstance(magnetic_tensor, np.ndarray) or not isinstance(homo_tensor, np.ndarray):
        raise TypeError("Inputs must be numpy arrays")

    if gravity_tensor.ndim != 2 or magnetic_tensor.ndim != 2 or homo_tensor.ndim != 2:
        raise ValueError("Input tensors must be 2D arrays")

    if gravity_tensor.shape != magnetic_tensor.shape or gravity_tensor.shape != homo_tensor.shape:
        raise ValueError("Input tensors must have the same dimensions")

    # 展平数据
    densities_acc = gravity_tensor.ravel()
    magnetizations_acc = magnetic_tensor.ravel()
    homo_tensor_acc = homo_tensor.ravel()
    # 生成数据对序号
    data_numbers = np.arange(len(densities_acc))
    print(data_numbers.shape)
    print(densities_acc.shape)

    # 创建图形
    fig, ax = plt.subplots(figsize=figsize)

    # 绘制重力模型重建精度散点图
    scatter_gravity = plt.scatter(data_numbers, densities_acc,
                                  c=color_gravity,
                                  alpha=alpha,
                                  edgecolors='none',
                                  s=5,
                                  label='Residual Density')

    # 绘制磁力模型重建精度散点图
    scatter_magnetic = plt.scatter(data_numbers, magnetizations_acc,
                                   c=color_magnetic,
                                   alpha=alpha,
                                   edgecolors='none',
                                   s=5,
                                   label='Magnetization Intensity')

    # 绘制同源模型重建精度散点图
    scatter_homo = plt.scatter(data_numbers, homo_tensor_acc,
                               c=color_homo,
                               alpha=alpha,
                               edgecolors='none',
                               s=5,
                               label='Source Homology Region')

    # 添加重力、磁力和homo的参考直线
    # ax.axhline(y=gravity_mean, color=(255/255, 50/255, 50/255), linestyle='-', clip_on=False)
    # ax.axhline(y=magnetic_mean, color=(50/255, 50/255, 255/255), linestyle='-', clip_on=False)
    # ax.axhline(y=homo_mean, color=(50/255, 255/255, 50/255), linestyle='--', clip_on=False)
    ax.axhline(y=gravity_mean, color='red', linestyle='-', clip_on=False)
    ax.axhline(y=magnetic_mean, color='blue', linestyle='-', clip_on=False)
    ax.axhline(y=homo_mean, color='green', linestyle='--', clip_on=False)

    # 添加标签和标题
    ax.set_xlabel(f'Data Pairs Number', fontsize=15)
    ax.set_ylabel(f'Dice', fontsize=15)
    ax.tick_params(axis='both', labelsize=15)

    # 设置坐标轴刻度
    xticklabels = ['0','10000','20000']
    ax.set_xticks(np.arange(0, len(data_numbers), 688))
    ax.set_xticklabels(xticklabels, fontsize=15)
    ax.set_yticks(np.arange(0.4, 1.01, 0.1))

    # 设置坐标轴范围
    ax.set_xlim(0, len(data_numbers))
    ax.set_ylim(0.4, 1.0)

    # 设置 X 轴和 Y 轴的位置，使其分离
    ax.spines['left'].set_position(('outward', 15))
    ax.spines['bottom'].set_position(('outward', 15))

    # 隐藏顶部和右侧的坐标轴
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 添加图例，设置位置为左下角
    ax.legend(fontsize=15, loc=loc)

    # 添加网格和样式调整
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()

    # 显示图形
    plt.savefig('{}.png'.format(name), dpi=600)
    plt.show()

def release_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()