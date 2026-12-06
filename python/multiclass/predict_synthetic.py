

import os as _os

_DATA_ROOT = _os.environ.get('DL_DATA_ROOT', '../Forward_modeling')
_WEIGHTS = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                      '..', '..', 'weights')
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
    density_list1 = density_list
    magnetization_list1 = magnetization_list

    NUM_CLASSES_GRAV = len(density_list)
    NUM_CLASSES_MAG = len(magnetization_list)
    w_grav = 0.3e3
    w_mag = 14

    pre_d_g_low = 0
    pre_d_g_high = 15
    pre_d_m_low = -500
    pre_d_m_high = 7000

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

    Model_field_Jining(m_grav * 1000, w_grav, type='grav', name='tru_m_grav_regs')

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

    Model_field_Jining(m_mag, w_mag, type='mag', name='tru_m_mag_regs')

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

    plot_contour_d_Jining_res_auto(d_grav[0,0], dtype='grav', name='tru_d_grav_regs', low=pre_d_g_low, high=pre_d_g_high, ncolor=20, tick_interval=4)
    plot_contour_d_Jining_res_auto(d_mag[0,0], dtype='mag', name='tru_d_mag_regs', low=pre_d_m_low, high=pre_d_m_high, ncolor=20, tick_interval=4)

    banner = True

    # Table 1 rows: D = pre-trained MBIOVnet (D-GMJINet), P = physics-fine-tuned
    # MBIOVnet (P-GMJINet), VD / VP = MIMO_VNet baseline. Override with
    # GMJINET_VARIANT=P (default is D).
    variant = os.environ.get('GMJINET_VARIANT', 'D').upper()

    if variant == 'P':
        filepath_nn = _WEIGHTS + r'/finetuned_synthetic_2000_25w2.pth'
        net_name = 'XP'
        model = MBIOVnet(nla='none', num_classes_grav=NUM_CLASSES_GRAV, num_classes_mag=NUM_CLASSES_MAG)
    elif variant == 'VD':
        filepath_nn = _WEIGHTS + r'/pretrained_mimovnet_ep80.pth'
        net_name = 'VD'
        model = MIMO_VNet(nla='none', num_classes_grav=NUM_CLASSES_GRAV, num_classes_mag=NUM_CLASSES_MAG)
    elif variant == 'VP':
        filepath_nn = _WEIGHTS + r'/finetuned_synthetic_vnet.pth'
        net_name = 'VP'
        model = MIMO_VNet(nla='none', num_classes_grav=NUM_CLASSES_GRAV, num_classes_mag=NUM_CLASSES_MAG)
    else:
        filepath_nn = _WEIGHTS + r'/pretrained_mbiovnet_ep80.pth'
        net_name = 'XD'
        model = MBIOVnet(nla='none', num_classes_grav=NUM_CLASSES_GRAV, num_classes_mag=NUM_CLASSES_MAG)

    model.load_state_dict(torch.load(filepath_nn, map_location='cpu'))

    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d, nn.BatchNorm1d)):
            m.eval()
            m.training = False
            m.weight.requires_grad = False
            m.bias.requires_grad = False

    tra_d_grav_mean = 2.947265625
    tra_d_grav_std = 3.919921875
    tra_d_mag_mean = 307.0
    tra_d_mag_std = 1201.0

    d_grav_n = Zscore_Normalization_Val(d_grav, mean=tra_d_grav_mean, std=tra_d_grav_std)
    d_mag_n = Zscore_Normalization_Val(d_mag, mean=tra_d_mag_mean, std=tra_d_mag_std)

    d_grav_n = torch.tensor(d_grav_n, dtype=torch.float32)
    d_mag_n = torch.tensor(d_mag_n, dtype=torch.float32)
    d_grav = torch.tensor(d_grav, dtype=torch.float32)
    d_mag = torch.tensor(d_mag, dtype=torch.float32)
    model = model.cuda()
    model.eval()

    with torch.no_grad():
        pre_m_grav, pre_m_mag = model(d_grav_n.cuda(), d_mag_n.cuda())
        pre_m_grav, pre_m_mag = torch.sigmoid(pre_m_grav), torch.sigmoid(pre_m_mag)

    pre_m_grav = preds_to_property_max_prob(pre_m_grav, density_list1, prob_threshold=0) * 1000
    pre_m_mag = preds_to_property_max_prob(pre_m_mag, magnetization_list1, prob_threshold=0)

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

    pre_m_grav = pre_m_grav.double().cpu().numpy()
    pre_m_mag = pre_m_mag.double().cpu().numpy()
    print(np.max(pre_m_grav), np.min(pre_m_grav))

    if banner:

        Model_field_Jining(pre_m_grav, w_grav, type='grav', name='pre_m_grav_regs{}'.format(net_name))
        Model_field_Jining(pre_m_mag, w_mag, type='mag', name='pre_m_mag_regs{}'.format(net_name))

        plot_property_crossplot(m_grav, m_mag, name='cross_plot_regs_tru',
                                density_unit='g/cm³', magnetization_unit='A/m', color='blue', alpha=0.3, figsize=(8, 7))
        plot_property_crossplot(pre_m_grav / 1000, pre_m_mag, name='cross_plot_regs{}'.format(net_name),
                                density_unit='g/cm³', magnetization_unit='A/m', color='blue', alpha=0.3, figsize=(8, 7))

        pre_d_g_low = 0
        pre_d_g_high = 15
        pre_d_m_low = -500
        pre_d_m_high = 4500
        line_pad0 = 10
        line_pad56 = 48
        lineY_pad0 = 32

        plot_xoz_border_combined(m_grav*1000, m_mag, xline_grav=line_pad0, xline_mag=line_pad0, zend=nz,
                                 name='tru_m_AA')
        plot_xoz_border_combined(m_grav*1000, m_mag, xline_grav=line_pad56, xline_mag=line_pad56, zend=nz,
                                 name='tru_m_BB')
        plot_yoz_border_combined(m_grav*1000, m_mag, yline_grav=lineY_pad0, yline_mag=lineY_pad0, zend=nz,
                                 name='tru_m_CC')

        plot_xoz_border(m_grav*1000, m_mag, xline_grav=line_pad0, xline_mag=line_pad0, zend=nz, dtype='grav',
                        name='tru_m_AA_grav')
        plot_xoz_border(m_grav*1000, m_mag, xline_grav=line_pad0, xline_mag=line_pad0, zend=nz, dtype='mag',
                        name='tru_m_AA_mag')
        plot_xoz_border(m_grav*1000, m_mag, xline_grav=line_pad56, xline_mag=line_pad56, zend=nz,
                        dtype='grav', name='tru_m_BB_grav')
        plot_xoz_border(m_grav*1000, m_mag, xline_grav=line_pad56, xline_mag=line_pad56, zend=nz,
                        dtype='mag', name='tru_m_BB_mag')
        plot_yoz_border(m_grav*1000, m_mag, yline_grav=lineY_pad0, yline_mag=lineY_pad0, zend=nz, dtype='grav',
                        name='tru_m_CC_grav')
        plot_yoz_border(m_grav*1000, m_mag, yline_grav=lineY_pad0, yline_mag=lineY_pad0, zend=nz, dtype='mag',
                        name='tru_m_CC_mag')

        plot_xoz_border_combined(pre_m_grav, pre_m_mag, xline_grav=line_pad0, xline_mag=line_pad0, zend=nz,
                                 name='pre_m_AA{}'.format(net_name))
        plot_xoz_border_combined(pre_m_grav, pre_m_mag, xline_grav=line_pad56, xline_mag=line_pad56, zend=nz,
                                 name='pre_m_BB{}'.format(net_name))
        plot_yoz_border_combined(pre_m_grav, pre_m_mag, yline_grav=lineY_pad0, yline_mag=lineY_pad0, zend=nz,
                                 name='pre_m_CC{}'.format(net_name))

        plot_xoz_border(pre_m_grav, pre_m_mag, xline_grav=line_pad0, xline_mag=line_pad0, zend=nz, dtype='grav',
                        name='pre_m_AA_grav{}'.format(net_name))
        plot_xoz_border(pre_m_grav, pre_m_mag, xline_grav=line_pad0, xline_mag=line_pad0, zend=nz, dtype='mag',
                        name='pre_m_AA_mag{}'.format(net_name))
        plot_xoz_border(pre_m_grav, pre_m_mag, xline_grav=line_pad56, xline_mag=line_pad56, zend=nz,
                        dtype='grav', name='pre_m_BB_grav{}'.format(net_name))
        plot_xoz_border(pre_m_grav, pre_m_mag, xline_grav=line_pad56, xline_mag=line_pad56, zend=nz,
                        dtype='mag', name='pre_m_BB_mag{}'.format(net_name))
        plot_yoz_border(pre_m_grav, pre_m_mag, yline_grav=lineY_pad0, yline_mag=lineY_pad0, zend=nz, dtype='grav',
                        name='pre_m_CC_grav{}'.format(net_name))
        plot_yoz_border(pre_m_grav, pre_m_mag, yline_grav=lineY_pad0, yline_mag=lineY_pad0, zend=nz, dtype='mag',
                        name='pre_m_CC_mag{}'.format(net_name))

        pre_m_grav_th = np.where(pre_m_grav > w_grav, pre_m_grav, 0)
        pre_m_mag_th = np.where(pre_m_mag > w_mag, pre_m_mag, 0)

        pre_m_grav_mask = pre_m_grav_th != 0
        pre_m_mag_mask = pre_m_mag_th != 0
        tru_m_grav = m_grav != 0
        tru_m_mag = m_mag != 0

        pre_m_homo = pre_m_grav_mask & pre_m_mag_mask
        tru_m_homo = tru_m_grav & tru_m_mag

        Model_homo(pre_m_homo, fname=net_name)

        print('pre_d_grav Dtype', pre_d_grav.dtype)
        plot_contour_d_Jining_res_auto(np.array(pre_d_grav[0, 0].cpu()), dtype='grav',
                                       name='pre_d_grav_regs{}'.format(net_name), low=pre_d_g_low,
                                       high=pre_d_g_high, ncolor=20, tick_interval=4)
        plot_contour_d_Jining_res_auto(np.array(pre_d_mag[0, 0].cpu()), dtype='mag',
                                       name='pre_d_mag_regs{}'.format(net_name), low=pre_d_m_low,
                                       high=pre_d_m_high, ncolor=20, tick_interval=4)

        res_d_grav = np.array((pre_d_grav[0, 0] - d_grav[0, 0].cuda()).cpu())
        res_d_mag = np.array((pre_d_mag[0, 0] - d_mag[0, 0].cuda()).cpu())

        print('Consistent-source Dice ', Dice_re(tru_m_homo, pre_m_homo))
        print('Density Dice ', Dice_re(tru_m_grav, pre_m_grav_mask))
        print('Magnetization Dice ', Dice_re(tru_m_mag, pre_m_mag_mask))
        print('Gravity Ed', RMSE_train(pre_d_grav[0, 0], d_grav[0, 0].cuda()).item())
        print('Magnetic Ed', RMSE_train(pre_d_mag[0, 0], d_mag[0, 0].cuda()).item())
        plot_contour_d_Jining_res_auto(res_d_grav, dtype='grav', name='res_d_grav{}'.format(net_name),
                                       low=-2, high=2, ncolor=20, tick_interval=5)
        plot_contour_d_Jining_res_auto(res_d_mag, dtype='mag', name='res_d_mag{}'.format(net_name),
                                       low=-500, high=500, ncolor=20, tick_interval=5)
