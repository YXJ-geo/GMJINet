import matplotlib.pyplot as plt
import time

from Regrand import *
from Partials import *

import os
print(os.getcwd())

plt.rc('font',family='Times New Roman', size=14)

nx = 56
ny = 64
nz = 24
pad = 3

steps = 320

partial = True

rand_type = 320
rand_type_part = 0
reg_type = 0
reg_type_part = 0

z_type = 16

tra_num_perType = 7
val_num_perType = 3
tra_num_perType_part = 0
val_num_perType_part = 0

path_tra_part1 = r'homo/singlebody/tra_part1/'
path_tra_part2 = r'homo/singlebody/tra_part2/'
path_val_part1 = r'homo/singlebody/val_part1/'
path_val_part2 = r'homo/singlebody/val_part2/'

path_tra_model1 = path_tra_part1 + 'model{}.dat'
path_tra_model2 = path_tra_part2 + 'model{}.dat'

path_val_model1 = path_val_part1 + 'model{}.dat'
path_val_model2 = path_val_part2 + 'model{}.dat'

start = time.time()

seeds_location = []
seeds_axis_homo = []
seeds_stride_homo = []
seeds_axis_tra_part1 = []
seeds_stride_tra_part1 = []
seeds_axis_tra_part2 = []
seeds_stride_tra_part2 = []
seeds_axis_val_part1 = []
seeds_stride_val_part1 = []
seeds_axis_val_part2 = []
seeds_stride_val_part2 = []

for i in range(tra_num_perType + val_num_perType):
    seeds_location.append(random.randint(0, int(1e+100)))

for i in range(rand_type * z_type):

    seeds_axis_homo.append([])

    seeds_stride_homo.append([])
    for j in range(int(steps)):
        seed1 = random.randint(0, int(1e+100))
        seed2 = random.randint(0, int(1e+100))
        seeds_axis_homo[i].append(seed1)
        seeds_stride_homo[i].append(seed2)

for i in range(rand_type * z_type):

    seeds_axis_tra_part1.append([])

    seeds_stride_tra_part1.append([])
    for j in range(int(steps)):
        seed1 = random.randint(0, int(1e+100))
        seed2 = random.randint(0, int(1e+100))
        seeds_axis_tra_part1[i].append(seed1)
        seeds_stride_tra_part1[i].append(seed2)

for i in range(rand_type * z_type):

    seeds_axis_tra_part2.append([])

    seeds_stride_tra_part2.append([])
    for j in range(int(steps)):
        seed1 = random.randint(0, int(1e+100))
        seed2 = random.randint(0, int(1e+100))
        seeds_axis_tra_part2[i].append(seed1)
        seeds_stride_tra_part2[i].append(seed2)

for i in range(rand_type * z_type):

    seeds_axis_val_part1.append([])

    seeds_stride_val_part1.append([])
    for j in range(int(steps)):
        seed1 = random.randint(0, int(1e+100))
        seed2 = random.randint(0, int(1e+100))
        seeds_axis_val_part1[i].append(seed1)
        seeds_stride_val_part1[i].append(seed2)

for i in range(rand_type * z_type):

    seeds_axis_val_part2.append([])

    seeds_stride_val_part2.append([])
    for j in range(int(steps)):
        seed1 = random.randint(0, int(1e+100))
        seed2 = random.randint(0, int(1e+100))
        seeds_axis_val_part2[i].append(seed1)
        seeds_stride_val_part2[i].append(seed2)

for i in range(z_type):
    for j in range(rand_type):
        for k in range(reg_type * tra_num_perType, (reg_type + 1) * tra_num_perType):
            random_walk(seeds_axis_tra_part1[j + i * rand_type], seeds_stride_tra_part1[j + i * rand_type], seeds_location[k - reg_type * tra_num_perType],
                        path_tra_model1.format(k + j * tra_num_perType + i * rand_type * tra_num_perType),
                        steps, nx, ny, nz, i, pad)

for i in range(z_type):
    for j in range(rand_type):
        for k in range(reg_type * tra_num_perType, (reg_type + 1) * tra_num_perType):
            random_walk(seeds_axis_tra_part2[j + i * rand_type], seeds_stride_tra_part2[j + i * rand_type], seeds_location[k - reg_type * tra_num_perType],
                        path_tra_model2.format(k + j * tra_num_perType + i * rand_type * tra_num_perType),
                        steps, nx, ny, nz, i, pad)

for i in range(z_type):
    for j in range(rand_type):
        for k in range(reg_type * val_num_perType, (reg_type + 1) * val_num_perType):
            random_walk(seeds_axis_tra_part1[j + i * rand_type], seeds_stride_tra_part1[j + i * rand_type], seeds_location[k - reg_type * val_num_perType + tra_num_perType],
                        path_val_model1.format(k + j * val_num_perType + i * rand_type * val_num_perType),
                        steps, nx, ny, nz, i, pad)

for i in range(z_type):
    for j in range(rand_type):
        for k in range(reg_type * val_num_perType, (reg_type + 1) * val_num_perType):
            random_walk(seeds_axis_tra_part2[j + i * rand_type], seeds_stride_tra_part2[j + i * rand_type], seeds_location[k - reg_type * val_num_perType + tra_num_perType],
                        path_val_model2.format(k + j * val_num_perType + i * rand_type * val_num_perType),
                        steps, nx, ny, nz, i, pad)

end = time.time()
times = end - start
print('Models generation times : %d s' %times)

