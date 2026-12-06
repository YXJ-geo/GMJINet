
import numpy as np
import random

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
