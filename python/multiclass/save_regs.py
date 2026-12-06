# ---------------------------------------------------------------------------
# Data locations. Override with environment variables instead of editing code:
#   DL_DATA_ROOT   synthetic datasets / kernel matrices  (default ../Forward_modeling)
#   DL_FIELD_ROOT  field data (Jining survey)            (default ../Fielddata)
# ---------------------------------------------------------------------------
import os as _os

_DATA_ROOT = _os.environ.get('DL_DATA_ROOT', '../Forward_modeling')
_FIELD_ROOT = _os.environ.get('DL_FIELD_ROOT', '../Fielddata')
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from Methods import *
import h5py
import os
import torch.backends.cudnn as cudnn
from MIMO_VNet import *
from MBIOVnet import *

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


def plot_3d_model(m, cmap='Reds', figsize=(8, 7), edge_color='#333333', linewidth=0, title='Regs Combine'):
    """
    绘制三维模型的体素可视化图，按数值大小映射颜色深浅，0值背景完全透明

    参数:
        m : np.ndarray
            三维数值模型数组，0代表背景，非0代表异常体
        cmap : str
            颜色映射方案，重力用 'Reds'，磁力用 'Blues'
        figsize : tuple
            画布尺寸
        edge_color : str
            体素边缘轮廓色
        linewidth : float
            体素边缘线宽
        title : str
            图表标题
    """
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    mask = m != 0

    # 数值归一化范围（仅统计异常体数值，避免0值拉低色阶）
    # if mask.any():
    #     vmin = m[mask].min()
    #     vmax = m[mask].max()
    # else:
    #     vmin, vmax = 0, 1
    vmin, vmax = 0, m[mask].max()
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    cmap_obj = plt.get_cmap(cmap)

    # 构建面颜色：背景全透明，异常体按数值映射对应色阶
    face_colors = np.zeros((*m.shape, 4), dtype=np.float32)
    face_colors[mask] = cmap_obj(norm(m[mask]))

    # 构建边缘颜色：仅异常体显示轮廓
    edge_colors = np.full(m.shape, 'none', dtype=object)
    edge_colors[mask] = edge_color

    # 绘制体素
    ax.voxels(mask, facecolors=face_colors, edgecolors=edge_colors, linewidth=linewidth)

    # 坐标轴与标题
    ax.set_xlabel('X (0-56)')
    ax.set_ylabel('Y (0-64)')
    ax.set_zlabel('Z (0-24)')
    ax.set_title(title)
    ax.set_box_aspect(m.shape)

    # 添加对应色棒
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.12)

    plt.tight_layout()
    plt.show(block=True)


# ========== 主程序：全立方体拼接实现6类模型 ==========
if __name__ == "__main__":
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

    mspace = (56, 64, 24)
    density_list = [0.4, 0.5, 0.6, 0.7, 0.8]
    magnetization_list = [16, 21, 27, 33, 39]
    # 多分类
    NUM_CLASSES_GRAV = len(density_list)
    NUM_CLASSES_MAG = len(magnetization_list)  # 多分类类别数
    w_grav = 0.3e3
    w_mag = 14

    pre_d_g_low = 0
    pre_d_g_high = 15
    pre_d_m_low = -500
    pre_d_m_high = 4500

    nx = 56
    ny = 64
    nz = 24
    xobs = 56
    yobs = 64

    # -------------------- 重力模型组合 m_grav --------------------
    val1g=density_list[0]    # Type Ⅰ：单个长方体
    val2g=density_list[1]    # Type Ⅱ：倾斜岩脉
    val3g=density_list[2]    # Type Ⅲ：垂直分离双棱柱
    val4g=density_list[3]    # Type Ⅳ：向斜
    val5g=density_list[4]    # Type Ⅴ：平行垂直双棱柱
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
    m = add_model(m, mspace, size=(8, 18, 3), loc=(x0, y0-step-6-3, z0), value=val1g)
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
    val1g=magnetization_list[0]    # Type Ⅰ：单个长方体
    val2g=magnetization_list[1]    # Type Ⅱ：倾斜岩脉
    val3g=magnetization_list[2]    # Type Ⅲ：垂直分离双棱柱
    val4g=magnetization_list[3]    # Type Ⅳ：向斜
    val5g=magnetization_list[4]    # Type Ⅴ：平行垂直双棱柱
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
    m = add_model(m, mspace, size=(18, 6, 3), loc=(x0-10, y0 + 4 * step + step2, z0), value=val1g)
    # m_mag = m[:, :, ::-1]  # Z轴反转
    m_mag = m

    # 正演数据
    m_grav = np.nan_to_num(m_grav)
    m_grav = m_grav.reshape((nx,ny,nz),order='F')
    m_mag = np.nan_to_num(m_mag)
    m_mag = m_mag.reshape((nx,ny,nz),order='F')
    # 绘制实测数据预测模型的正演结果图
    m_grav_re = m_grav.reshape((56 * 64 * 24, 1), order='F')
    m_mag_re = m_mag.reshape((56 * 64 * 24, 1), order='F')
    d_grav = np.mat(G_grav) * np.mat(m_grav_re) * 1000
    d_mag = np.mat(G_mag) * np.mat(-m_mag_re)
    d_grav = d_grav.A.reshape((1,1,yobs,xobs))
    d_mag = d_mag.A.reshape((1,1,yobs,xobs))

    # 加噪
    random.seed(1)
    d_grav += np.random.normal(0, 0.01 * np.max(d_grav), (1,1,yobs,xobs))
    random.seed(2)
    d_mag += np.random.normal(0, 0.01 * np.max(d_mag), (1,1,yobs,xobs))

    from scipy.io import savemat

    data = {
        "d": d_grav[0,0],  # 在 MATLAB 中加载后，变量名为 A
        "m": m_grav  # 在 MATLAB 中加载后，变量名为 A
    }
    savemat("REGS_Combination_Grav.mat", data)

    data = {
        "d": d_mag[0,0],  # 在 MATLAB 中加载后，变量名为 A
        "m": m_mag  # 在 MATLAB 中加载后，变量名为 A
    }
    savemat("REGS_Combination_Mag.mat", data)