
import numpy as np
import random


# def run_1(shape_seed, loc_seed, num_steps, L, W, D1, D2):
#     xyz = []
#     random.seed(loc_seed)
#     # x0：（13，18）x0+1：（14，19）
#     x0 = random.randint(L//2-3, L//2+2)
#     random.seed(loc_seed)
#     # y0：（13，18）y0+1：（14，19）
#     y0 = random.randint(W//2-3, W//2+2)
#     random.seed(loc_seed)
#     # z0：（6，9）z0+1：（7，10）
#     z0 = random.randint(D2//2-2, D2//2+1)
#     cube1 = [x0, y0, z0]
#     cube2 = [x0 + 1, y0, z0]
#     cube3 = [x0, y0 + 1, z0]
#     cube4 = [x0 + 1, y0 + 1, z0]
#     cube5 = [x0, y0, z0 + 1]
#     cube6 = [x0 + 1, y0, z0 + 1]
#     cube7 = [x0, y0 + 1, z0 + 1]
#     cube8 = [x0 + 1, y0 + 1, z0 + 1]
#     xyz.extend((cube1, cube2, cube3, cube4, cube5, cube6, cube7, cube8))
#     for i in range(int(num_steps)):
#         random.seed(i * shape_seed)
#         axis = random.randint(0, 2)
#         random.seed(i * shape_seed)
#         stride = random.choice([-1, 1])
#         cube1[axis] += stride
#         cube2[axis] += stride
#         cube3[axis] += stride
#         cube4[axis] += stride
#         cube5[axis] += stride
#         cube6[axis] += stride
#         cube7[axis] += stride
#         cube8[axis] += stride
#         if cube8[0] - (x0 + 1) >= 12 or x0 - cube1[0] >= 12:
#             break
#         if cube8[1] - (y0 + 1) >= 12 or y0 - cube1[1] >= 12:
#             break
#         if cube8[2] - (z0 + 1) >= 5 or z0 - cube1[2] >= 5:
#             break
#         xyz.extend((cube1[:], cube2[:], cube3[:], cube4[:], cube5[:], cube6[:], cube7[:], cube8[:]))
#     random.seed(loc_seed)
#     axis = random.choice([-1,1])
#     if axis == -1:
#         xyz = xyz
#     if axis == 1:
#         xyz = np.array(xyz)
#         xyz[:, [0, 1, 2]] = xyz[:, [1, 0, 2]]
#         xyz = xyz.tolist()
#     return xyz
#
# def run_2(shape_seed, loc_seed, num_steps, L, W, D1, D2):
#     xyz = []
#     random.seed(loc_seed)
#     # x0：（17，22）x0+1：（18，23）
#     x0 = random.randint(L//2-3, L//2+2) + 4
#     random.seed(loc_seed)
#     # y0：（17，22）y0+1：（18，23）
#     y0 = random.randint(W//2-3, W//2+2) + 4
#     random.seed(loc_seed)
#     # +模型向下平移，-模型向上平移
#     # z0：（9，12）z0+1：（10，13）
#     z0 = random.randint(D2//2-2, D2//2+1) + 3
#     cube1 = [x0, y0, z0]
#     cube2 = [x0 + 1, y0, z0]
#     cube3 = [x0, y0 + 1, z0]
#     cube4 = [x0 + 1, y0 + 1, z0]
#     cube5 = [x0, y0, z0 + 1]
#     cube6 = [x0 + 1, y0, z0 + 1]
#     cube7 = [x0, y0 + 1, z0 + 1]
#     cube8 = [x0 + 1, y0 + 1, z0 + 1]
#     xyz.extend((cube1, cube2, cube3, cube4, cube5, cube6, cube7, cube8))
#     for i in range(int(num_steps)):
#         random.seed(i * shape_seed)
#         axis = random.randint(0, 2)
#         random.seed(i * shape_seed)
#         stride = random.choice([-1, 1])
#         cube1[axis] += stride
#         cube2[axis] += stride
#         cube3[axis] += stride
#         cube4[axis] += stride
#         cube5[axis] += stride
#         cube6[axis] += stride
#         cube7[axis] += stride
#         cube8[axis] += stride
#         if cube8[0] - (x0 + 1) >= 8 or x0 - cube1[0] >= 16:
#             break
#         if cube8[1] - (y0 + 1) >= 8 or y0 - cube1[1] >= 16:
#             break
#         if cube8[2] - (z0 + 1) >= 2 or z0 - cube1[2] >= 8:
#             break
#         xyz.extend((cube1[:], cube2[:], cube3[:], cube4[:], cube5[:], cube6[:], cube7[:], cube8[:]))
#     random.seed(loc_seed)
#     axis = random.choice([-1,1])
#     if axis == -1:
#         xyz = xyz
#     if axis == 1:
#         xyz = np.array(xyz)
#         xyz[:, [0, 1, 2]] = xyz[:, [1, 0, 2]]
#         xyz = xyz.tolist()
#     return xyz

def run_1(shape_seed, loc_seed, num_steps, nx, ny, nz, pad):
    xyz = []
    random.seed(loc_seed)
    x0 = random.randint(nx // 2 - nx // 4, nx // 2 + nx // 4)
    random.seed(loc_seed)
    y0 = random.randint(ny // 2 - ny // 4, ny // 2 + ny // 4)
    random.seed(loc_seed)
    z0 = random.randint(nz // 2 - nz // 4, nz // 2 + nz // 4)
    cube1 = [x0, y0, z0]
    cube2 = [x0 + 1, y0, z0]
    cube3 = [x0, y0 + 1, z0]
    cube4 = [x0 + 1, y0 + 1, z0]
    cube5 = [x0, y0, z0 + 1]
    cube6 = [x0 + 1, y0, z0 + 1]
    cube7 = [x0, y0 + 1, z0 + 1]
    cube8 = [x0 + 1, y0 + 1, z0 + 1]
    xyz.extend((cube1, cube2, cube3, cube4, cube5, cube6, cube7, cube8))
    for i in range(int(num_steps)):
        random.seed(i * shape_seed)
        axis = random.randint(0, 2)
        random.seed(i * shape_seed)
        stride = random.choice([-1, 1])
        cube1[axis] += stride
        cube2[axis] += stride
        cube3[axis] += stride
        cube4[axis] += stride
        cube5[axis] += stride
        cube6[axis] += stride
        cube7[axis] += stride
        cube8[axis] += stride
        if cube8[0] >= nx - pad - 1 or cube1[0] <= pad + 1:
            cube8[0] = nx - pad - 1
            cube1[0] = pad + 1
        if cube8[1] >= ny - pad - 1 or cube1[1] <= pad + 1:
            cube8[1] = ny - pad - 1
            cube1[1] = pad + 1
        if cube8[2] >= nz - 1 or cube1[2] >= 1:
            cube8[2] = nz - 1
            cube1[2] = 1
        xyz.extend((cube1[:], cube2[:], cube3[:], cube4[:], cube5[:], cube6[:], cube7[:], cube8[:]))
    random.seed(loc_seed)
    axis = random.choice([-1,1])
    if axis == -1:
        xyz = xyz
    if axis == 1:
        xyz = np.array(xyz)
        xyz[:, [0, 1, 2]] = xyz[:, [1, 0, 2]]
        xyz = xyz.tolist()
    return xyz

def run_2(shape_seed, loc_seed, num_steps, nx, ny, nz, pad):
    # +模型向下平移，-模型向上平移
    xyz = []
    random.seed(2 * loc_seed)
    x0 = random.randint(nx // 2 - nx // 4, nx // 2 + nx // 4)
    random.seed(2 * loc_seed)
    y0 = random.randint(ny // 2 - ny // 4, ny // 2 + ny // 4)
    random.seed(2 * loc_seed)
    z0 = random.randint(nz // 2 - nz // 4, nz // 2 + nz // 4)
    cube1 = [x0, y0, z0]
    cube2 = [x0 + 1, y0, z0]
    cube3 = [x0, y0 + 1, z0]
    cube4 = [x0 + 1, y0 + 1, z0]
    cube5 = [x0, y0, z0 + 1]
    cube6 = [x0 + 1, y0, z0 + 1]
    cube7 = [x0, y0 + 1, z0 + 1]
    cube8 = [x0 + 1, y0 + 1, z0 + 1]
    xyz.extend((cube1, cube2, cube3, cube4, cube5, cube6, cube7, cube8))
    for i in range(int(num_steps)):
        random.seed(2 * i * shape_seed)
        axis = random.randint(0, 2)
        random.seed(2 * i * shape_seed)
        stride = random.choice([-1, 1])
        cube1[axis] += stride
        cube2[axis] += stride
        cube3[axis] += stride
        cube4[axis] += stride
        cube5[axis] += stride
        cube6[axis] += stride
        cube7[axis] += stride
        cube8[axis] += stride
        if cube8[0] >= nx - pad - 1 or cube1[0] <= pad + 1:
            cube8[0] = nx - pad - 1
            cube1[0] = pad + 1
        if cube8[1] >= ny - pad - 1 or cube1[1] <= pad + 1:
            cube8[1] = ny - pad - 1
            cube1[1] = pad + 1
        if cube8[2] >= nz - 1 or cube1[2] <= 1:
            cube8[2] = nz - 1
            cube1[2] = 1
        xyz.extend((cube1[:], cube2[:], cube3[:], cube4[:], cube5[:], cube6[:], cube7[:], cube8[:]))
    random.seed(loc_seed)
    axis = random.choice([-1,1])
    if axis == -1:
        xyz = xyz
    if axis == 1:
        xyz = np.array(xyz)
        xyz[:, [0, 1, 2]] = xyz[:, [1, 0, 2]]
        xyz = xyz.tolist()
    return xyz

def random_walk(filepath, shape_seed, loc_seed, num_part, num_steps, nx, ny, nz, pad):
    # random.seed(shape_seed)
    # num_part = random.randint(1, 2)
    if num_part == 1:
        model1 = run_1(shape_seed, loc_seed, num_steps, nx, ny, nz, pad)
        xyz = model1
    if num_part == 2:
        num_steps = num_steps // 2
        model1 = run_1(shape_seed, loc_seed, num_steps, nx, ny, nz, pad)
        model2 = run_2(shape_seed, loc_seed, num_steps, nx, ny, nz, pad)
        xyz = model1 + model2

    for i in range(len(xyz)):
        xyz[i].append(1)
    np.savetxt(filepath, xyz, fmt="%d", delimiter='\t')