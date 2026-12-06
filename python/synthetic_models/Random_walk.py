
import numpy as np
import random

def run(steps, L, W, D1, D2):
    xyz = []
    x0 = random.randint(1, L)
    y0 = random.randint(1, W)
    z0 = random.randint(D1, D2)

    cube1 = [x0, y0, z0]
    cube2 = [x0 + 1, y0, z0]
    cube3 = [x0, y0 + 1, z0]
    cube4 = [x0 + 1, y0 + 1, z0]
    cube5 = [x0, y0, z0 + 1]
    cube6 = [x0 + 1, y0, z0 + 1]
    cube7 = [x0, y0 + 1, z0 + 1]
    cube8 = [x0 + 1, y0 + 1, z0 + 1]
    xyz.extend((cube1, cube2, cube3, cube4, cube5, cube6, cube7, cube8))

    for _ in range(int(steps)):
        axis = random.randint(0, 2)
        stride = random.choice([-2, 2])
        cube1[axis] += stride
        cube2[axis] += stride
        cube3[axis] += stride
        cube4[axis] += stride
        cube5[axis] += stride
        cube6[axis] += stride
        cube7[axis] += stride
        cube8[axis] += stride

        if cube1[0] <= 1:
            cube1[0] = cube3[0] = cube5[0] = cube7[0] = 1
            cube2[0] = cube4[0] = cube6[0] = cube8[0] = 2
        if cube8[0] >= L:
            cube1[0] = cube3[0] = cube5[0] = cube7[0] = L - 1
            cube2[0] = cube4[0] = cube6[0] = cube8[0] = L

        if cube1[1] <= 1:
            cube1[1] = cube2[1] = cube5[1] = cube6[1] = 1
            cube3[1] = cube4[1] = cube7[1] = cube8[1] = 2
        if cube8[1] >= W:
            cube1[1] = cube2[1] = cube5[1] = cube6[1] = W - 1
            cube3[1] = cube4[1] = cube7[1] = cube8[1] = W

        if cube1[2] <= D1:
            cube1[2] = cube2[2] = cube3[2] = cube4[2] = D1
            cube5[2] = cube6[2] = cube7[2] = cube8[2] = D1 + 1
        if cube8[2] >= D2:
            cube1[2] = cube2[2] = cube3[2] = cube4[2] = D2 - 1
            cube5[2] = cube6[2] = cube7[2] = cube8[2] = D2

        xyz.extend((cube1[:], cube2[:], cube3[:], cube4[:], cube5[:], cube6[:], cube7[:], cube8[:]))
    return xyz

def random_walk(path, n, steps, L, W, D1, D2):
    if n == 1:
        model1 = run(steps, L, W, D1, D2)
        xyz = model1
    if n == 2:
        steps = steps / 2
        model1 = run(steps, L, W, D1, D2)
        model2 = run(steps, L, W, D1, D2)
        xyz = model1 + model2

    for i in range(len(xyz)):
        xyz[i].append(1)
    np.savetxt(path, xyz, fmt="%d", delimiter='\t')
