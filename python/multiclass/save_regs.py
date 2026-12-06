

import os as _os

_DATA_ROOT = _os.environ.get('DL_DATA_ROOT', '../Forward_modeling')
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from Methods import *
import h5py
import os
import torch.backends.cudnn as cudnn
from MIMO_VNet import *
from MBIOVnet import *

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

def plot_3d_model(m, cmap='Reds', figsize=(8, 7), edge_color='#333333', linewidth=0, title='Regs Combine'):
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    mask = m != 0

    vmin, vmax = 0, m[mask].max()
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    cmap_obj = plt.get_cmap(cmap)

    face_colors = np.zeros((*m.shape, 4), dtype=np.float32)
    face_colors[mask] = cmap_obj(norm(m[mask]))

    edge_colors = np.full(m.shape, 'none', dtype=object)
    edge_colors[mask] = edge_color

    ax.voxels(mask, facecolors=face_colors, edgecolors=edge_colors, linewidth=linewidth)

    ax.set_xlabel('X (0-56)')
    ax.set_ylabel('Y (0-64)')
    ax.set_zlabel('Z (0-24)')
    ax.set_title(title)
    ax.set_box_aspect(m.shape)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.12)

    plt.tight_layout()
    plt.show(block=True)

if __name__ == "__main__":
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

    mspace = (56, 64, 24)
    density_list = [0.4, 0.5, 0.6, 0.7, 0.8]
    magnetization_list = [16, 21, 27, 33, 39]

    NUM_CLASSES_GRAV = len(density_list)
    NUM_CLASSES_MAG = len(magnetization_list)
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

    val1g=density_list[0]
    val2g=density_list[1]
    val3g=density_list[2]
    val4g=density_list[3]
    val5g=density_list[4]

    m = np.zeros(mspace, dtype=np.float32)

    m = add_model(m, mspace, size=(18, 6, 6), loc=(5, 46, 13), value=val3g)

    m = add_model(m, mspace, size=(6, 6, 6), loc=(5, 7, 3), value=val4g)

    m = add_model(m, mspace, size=(6, 12, 3), loc=(21, 28, 15), value=val2g)
    m = add_model(m, mspace, size=(6, 12, 3), loc=(24, 28, 12), value=val2g)
    m = add_model(m, mspace, size=(6, 12, 3), loc=(27, 28, 9), value=val2g)
    m = add_model(m, mspace, size=(6, 12, 3), loc=(31, 28, 6), value=val2g)

    x0, y0, z0 = 45, 18, 3
    step, step2, deep = 3, 15, 3

    m = add_model(m, mspace, size=(8, 18, 3), loc=(x0, y0-step-6-3, z0), value=val1g)

    m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0 + 2 * step + step2, z0 + 2 * deep), value=val5g)
    m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0 + 3 * step + step2, z0 + deep), value=val5g)
    m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0 + 4 * step + step2, z0), value=val5g)
    m = add_model(m, mspace, size=(8, 6, 3), loc=(x0, y0 + 1 * step + step2, z0 + 3 * deep), value=val5g)

    m_grav = m

    val1g=magnetization_list[0]
    val2g=magnetization_list[1]
    val3g=magnetization_list[2]
    val4g=magnetization_list[3]
    val5g=magnetization_list[4]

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

    m = add_model(m, mspace, size=(18, 6, 3), loc=(x0-10, y0 + 4 * step + step2, z0), value=val1g)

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

    from scipy.io import savemat

    data = {
        "d": d_grav[0,0],
        "m": m_grav
    }
    savemat("REGS_Combination_Grav.mat", data)

    data = {
        "d": d_mag[0,0],
        "m": m_mag
    }
    savemat("REGS_Combination_Mag.mat", data)
