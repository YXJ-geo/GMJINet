import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D
import matplotlib
matplotlib.use(os.environ.get('MPLBACKEND', 'Agg'))
nx = 56
ny = 64
nz = 24
n = 0
path_test_tra = r'mutibody/tra_part1/model{}.dat'.format(n)
path_test_val = r'mutibody/tra_part2/model{}.dat'.format(n)

data1 = pd.read_table(path_test_tra, sep='\t', header=None, engine='python')
data2 = pd.read_table(path_test_val, sep='\t', header=None, engine='python')
model = np.zeros((nx, ny, nz))
print(model.shape)

for i in range(len(data1)):
    index = data1.iloc[i]
    x = index[0] - 1
    y = index[1] - 1
    z = index[2] - 1
    model[x][y][z] = index[3]

model = model > 0
fig = plt.figure(figsize=(8, 4))
ax1 = fig.add_axes(Axes3D(fig))
ax1.voxels(model, facecolors='r', edgecolors='w', linewidth=0.5)
plt.xticks(np.arange(0, nx, 1), ['0'] + [" "] * int((nx-3)//2) + ['8400'] + [" "] * int((nx-3)//2+1) + ['16800'], fontsize='15')
ax1.set_xlabel('Easting (m)',labelpad=8, fontsize='15')
plt.yticks(np.arange(0, ny, 1), ['0'] + [" "] * int((ny-3)//2) + ['9600'] + [" "] * int((ny-3)//2+1) + ['19200'], fontsize='15')
ax1.set_ylabel('Northing (m)',labelpad=4, fontsize='15')
ax1.set_zticks(np.arange(0, nz, 1),['0'] + [" "] * int((nz-3)//2) + ['3600'] + [" "] * int((nz-3)//2+1) + ['7200'], fontsize='15')
ax1.set_zlabel('Depth (m)',labelpad=4, fontsize='15')
ax1.invert_zaxis()
ax1.get_proj = lambda: np.dot(Axes3D.get_proj(ax1), np.diag([1.914, 1.406, 1, 1.5]))
plt.show()

model = np.zeros((nx, ny, nz))
for i in range(len(data2)):
    index = data2.iloc[i]
    x = index[0] - 1
    y = index[1] - 1
    z = index[2] - 1
    model[x][y][z] = index[3]

model = model > 0
fig = plt.figure(figsize=(8, 4))
ax2 = fig.add_axes(Axes3D(fig))
ax2.voxels(model, facecolors='r', edgecolors='w', linewidth=0.5)
plt.xticks(np.arange(0, nx, 1), ['0'] + [" "] * int((nx-3)//2) + ['8400'] + [" "] * int((nx-3)//2+1) + ['16800'], fontsize='15')
ax2.set_xlabel('Easting (m)',labelpad=8, fontsize='15')
plt.yticks(np.arange(0, ny, 1), ['0'] + [" "] * int((ny-3)//2) + ['9600'] + [" "] * int((ny-3)//2+1) + ['19200'], fontsize='15')
ax2.set_ylabel('Northing (m)',labelpad=4, fontsize='15')
ax2.set_zticks(np.arange(0, nz, 1),['0'] + [" "] * int((nz-3)//2) + ['3600'] + [" "] * int((nz-3)//2+1) + ['7200'], fontsize='15')
ax2.set_zlabel('Depth (m)',labelpad=4, fontsize='15')
ax2.invert_zaxis()
ax2.get_proj = lambda: np.dot(Axes3D.get_proj(ax2), np.diag([1.914, 1.406, 1, 1.5]))
plt.show()
