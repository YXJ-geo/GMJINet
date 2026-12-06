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


mpl.use(os.environ.get('MPLBACKEND', 'Agg'))  # 无图形界面时用 Agg；设为 Qt5Agg 可弹窗

# 网格边长
l = 300
nx = 56
ny = 64
nz = 24
pad = 3


# 构造长方体组合的合成重磁模型（CB 类型训练/测试样本）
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

# 构造随机游走形态的合成重磁模型（RW 类型训练/测试样本）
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


# 值替换，不累加
# 值累加

# 概率最大的物性为格子物性
# 把逐类概率图取最大概率类，转成物性值矩阵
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
# 批平均 Dice 损失（预训练主损失）
def DiceLoss(pre, tru):
    smooth = 1e-6
    num = pre.size(0) # num = batch_size # num = pre.size(0)
    m_pre = pre.view(num, -1)  # flatten整形 # m_pre = pre.view(num, -1)
    m_tru = tru.view(num, -1)  # flatten整形 # m_tru = tru.view(num, -1)
    intersection = (m_pre * m_tru).sum() + smooth
    union = m_pre.sum() + m_tru.sum() + smooth
    loss = 1 - 2 * intersection / union
    return loss


# 逐样本 Dice 损失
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


# 多标签（逐类 sigmoid）Dice 损失，用于多物性分类训练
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

# Dice + BCE 复合损失，数值稳定、支持 AMP 混合精度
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


# 两个概率/二值掩码的 Dice 系数（训练过程监控）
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

# 掩码 Dice 系数（评估用，张量与 numpy 均可）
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


# 模型体内部平滑约束（微调损失中的平滑项）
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


# 误差平方和
def SSE(m_pre, m_tru):
    return torch.sum(torch.pow(m_pre - m_tru, 2))

# 均方根误差（通用版本）
def RMSE(m_pre, m_tru):
    m_pre = torch.tensor(m_pre)
    m_tru = torch.tensor(m_tru)
    return torch.sqrt(torch.mean(torch.pow(m_pre - m_tru, 2)))

# 均方根误差（torch 张量版，训练/评估用）
def RMSE_train(m_pre, m_tru):
    return torch.sqrt(torch.mean(torch.pow(m_pre - m_tru, 2)))


# 用训练集均值/标准差对验证集做 Z-score 标准化（numpy）
def Zscore_Normalization_Val(input, mean, std):
    output = np.zeros_like(input)
    for i in range(len(input)):
        output[i] = (input[i] - mean) / std
    return output


# 训练集 Z-score 标准化，同时返回均值与标准差
def Zscore_Normalization_Tra_t(input):
    output = torch.zeros_like(input)
    mean = torch.mean(input)
    std = torch.std(input)
    for i in range(len(input)):
        output[i] = (input[i] - mean) / std
    return output, mean, std


# 用训练集统计量对验证集做 Z-score 标准化（张量版）
def Zscore_Normalization_Val_t(input, mean, std):
    output = torch.zeros_like(input)
    for i in range(len(input)):
        output[i] = (input[i] - mean) / std
    return output

# 标签（物性模型）训练集 Z-score 标准化
def Zscore_Normalization_label_Tra_t(input):
    output = torch.zeros_like(input)
    mean = torch.mean(input)
    std = torch.std(input)
    for i in range(len(input)):
        output[i] = (input[i] - mean) / std
    return output, mean, std

# 标签（物性模型）验证集 Z-score 标准化
def Zscore_Normalization_label_Val_t(input, mean, std):
    output = torch.zeros_like(input)
    for i in range(len(input)):
        output[i] = (input[i] - mean) / std
    return output


# 早停计数器：连续 patience 轮无改善则置停止标志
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


# 三维物性体绘图（按测区 Easting/Northing/Depth 坐标）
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


# 重磁同源区域三维绘图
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


# 重磁模型与同源区域联合三维绘图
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


# #画xoz剖面密度图
# 参数
rat=1.6

# 固定 x 的 y-z 剖面（真实平面切片，含边框）
def plot_xoz_border(model_grav, model_mag, xline_grav, xline_mag, zend, dtype, name):
    wid = 0.6 *rat
    hei = 0.2 *rat
    lef = (1 - wid) / 2
    bot = (1 - hei) / 2

    labelfont = '15'
    # 平面切片：固定 x，取整个 y-z 面
    # （此前这里误用了三段拼接 model[x]、model[x-2]、model[x-3]，
    #  会把剖面画成折面，深部体会被切掉；已修正为真实平面）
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
# 固定 x 的重磁联合剖面 + 同源掩膜
def plot_xoz_border_combined(model_grav, model_mag, xline_grav, xline_mag, zend, name):
    wid = 0.6 *rat
    hei = 0.2 *rat
    lef = (1 - wid) / 2
    bot = (1 - hei) / 2

    labelfont = '15'
    linewid = 1.5

    # 平面切片：固定 x，取整个 y-z 面（同 plot_xoz_border 的修正）
    mask1 = model_grav[xline_grav, :, 0:zend].T
    mask2 = model_mag[xline_mag, :, 0:zend].T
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
# 斜线
# 直线带边框
# 固定 y 的 x-z 剖面（真实平面切片，含边框）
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
# 固定 y 的重磁联合剖面 + 同源掩膜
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
# 带边框
# 带边框（重磁边界整合到同一图中）


# 画fielddata重力异常等值线图
# 画32*32重力异常等值线图
# 画syn重力异常等值线图
# 画Jining—syn重力异常等值线图


# 异常/残差等值线图（色标范围自动）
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


# 画物性交会图
# 密度-磁化强度交会图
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

# 释放 GPU 显存
def release_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
