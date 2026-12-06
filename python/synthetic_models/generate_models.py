import matplotlib.pyplot as plt
import time
# from multiprocessing import pool, cpu_count


from Regrand import *
from Partials import *
# from Random_walk import *
# from Random_walk_type import *

import os
print(os.getcwd())

plt.rc('font',family='Times New Roman', size=14)

#剖分空间尺寸：Length，Width，Height
nx = 56
ny = 64
nz = 24
pad = 3
#由于生成3d图Z轴反向，所以D1:模型上界；D2：模型下界（不能超出剖分空间边界H=16，同时由于z=-0.1,D1>1）
# D1 = 2
# D2 = 32
#steps:游走步数
steps = 320
# 部分模型
partial = True

# # 数据集样本数量
# tra 53760 same:40320 part:13440
# val 23040 same:17280 part:5760
# 降低模型种类，增加每一类训练样本数量（不同深度模型对应的输入特征不同，应考虑为不同特征；水平位移模型的输入只是平移但特征相同！）
# 随机游走起点深度范围 nsz = [nz // 6, nz // 6 + z_type]
# 每层的形体类别数
rand_type = 320
rand_type_part = 0
reg_type = 0
reg_type_part = 0
# 层数
z_type = 16 # 16
# 每类形体数量
tra_num_perType = 7 # 105
val_num_perType = 3 # 45
tra_num_perType_part = 0
val_num_perType_part = 0
# 总形体类别：(rand_type + rand_type_part) * z_type = (24 + 8) * 16 = 512
# 总训练样本：(rand_type + rand_type_part) * z_type * (tra_num_perType 或 tra_num_perType_part) 512 * 105 = 53760

# 创建存储路径
# tra, val集集中保存
path_tra_part1 = r'homo/singlebody/tra_part1/'
path_tra_part2 = r'homo/singlebody/tra_part2/'
path_val_part1 = r'homo/singlebody/val_part1/'
path_val_part2 = r'homo/singlebody/val_part2/'

# 生成随机游走模型（按类别）
# path_tra_model_homo = path_tra_homo + 'model{}.dat'
path_tra_model1 = path_tra_part1 + 'model{}.dat'
path_tra_model2 = path_tra_part2 + 'model{}.dat'
# path_val_model_homo = path_val_homo + 'model{}.dat'
path_val_model1 = path_val_part1 + 'model{}.dat'
path_val_model2 = path_val_part2 + 'model{}.dat'

start = time.time()

# 随机数种子列表，控制模型位置和形态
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
# 每类模型每个的起点位置
for i in range(tra_num_perType + val_num_perType):
    seeds_location.append(random.randint(0, int(1e+100)))
# 同源数据集每类模型形状
for i in range(rand_type * z_type):
    # 每次游走方向
    seeds_axis_homo.append([])
    # 每次游走步数+-1
    seeds_stride_homo.append([])
    for j in range(int(steps)):
        seed1 = random.randint(0, int(1e+100))
        seed2 = random.randint(0, int(1e+100))
        seeds_axis_homo[i].append(seed1)
        seeds_stride_homo[i].append(seed2)
# 训练集每类模型形状part1
for i in range(rand_type * z_type):
    # 每次游走方向
    seeds_axis_tra_part1.append([])
    # 每次游走步数+-1
    seeds_stride_tra_part1.append([])
    for j in range(int(steps)):
        seed1 = random.randint(0, int(1e+100))
        seed2 = random.randint(0, int(1e+100))
        seeds_axis_tra_part1[i].append(seed1)
        seeds_stride_tra_part1[i].append(seed2)
# 训练集每类模型形状part2
for i in range(rand_type * z_type):
    # 每次游走方向
    seeds_axis_tra_part2.append([])
    # 每次游走步数+-1
    seeds_stride_tra_part2.append([])
    for j in range(int(steps)):
        seed1 = random.randint(0, int(1e+100))
        seed2 = random.randint(0, int(1e+100))
        seeds_axis_tra_part2[i].append(seed1)
        seeds_stride_tra_part2[i].append(seed2)
# 验证集每类模型形状part1
for i in range(rand_type * z_type):
    # 每次游走方向
    seeds_axis_val_part1.append([])
    # 每次游走步数+-1
    seeds_stride_val_part1.append([])
    for j in range(int(steps)):
        seed1 = random.randint(0, int(1e+100))
        seed2 = random.randint(0, int(1e+100))
        seeds_axis_val_part1[i].append(seed1)
        seeds_stride_val_part1[i].append(seed2)
# 验证集每类模型形状part2
for i in range(rand_type * z_type):
    # 每次游走方向
    seeds_axis_val_part2.append([])
    # 每次游走步数+-1
    seeds_stride_val_part2.append([])
    for j in range(int(steps)):
        seed1 = random.randint(0, int(1e+100))
        seed2 = random.randint(0, int(1e+100))
        seeds_axis_val_part2[i].append(seed1)
        seeds_stride_val_part2[i].append(seed2)
# Gen dataset
# # tra_homo
# # i 深度数取值
# for i in range(z_type):
#     # j 每层模型种类数取值
#     for j in range(rand_type):
#         # k 每层模型个数取值
#         for k in range(reg_type * tra_num_perType, (reg_type + 1) * tra_num_perType):
#             random_walk(seeds_axis_homo[j + i * rand_type], seeds_stride_homo[j + i * rand_type], seeds_location[k - reg_type * tra_num_perType],
#                         path_tra_model_homo.format(k + j * tra_num_perType + i * rand_type * tra_num_perType),
#                         steps, nx, ny, nz, i, pad)
# # val_homo
# for i in range(z_type):
#     for j in range(rand_type):
#         for k in range(reg_type * tra_num_perType, (reg_type + 1) * tra_num_perType):
#             random_walk(seeds_axis_homo[j + i * rand_type], seeds_stride_homo[j + i * rand_type], seeds_location[k - reg_type * tra_num_perType],
#                         path_val_model_homo.format(k + j * val_num_perType + i * rand_type * val_num_perType),
#                         steps, nx, ny, nz, i, pad)
# tra_part1
for i in range(z_type):
    for j in range(rand_type):
        for k in range(reg_type * tra_num_perType, (reg_type + 1) * tra_num_perType):
            random_walk(seeds_axis_tra_part1[j + i * rand_type], seeds_stride_tra_part1[j + i * rand_type], seeds_location[k - reg_type * tra_num_perType],
                        path_tra_model1.format(k + j * tra_num_perType + i * rand_type * tra_num_perType),
                        steps, nx, ny, nz, i, pad)
# tra_part2
for i in range(z_type):
    for j in range(rand_type):
        for k in range(reg_type * tra_num_perType, (reg_type + 1) * tra_num_perType):
            random_walk(seeds_axis_tra_part2[j + i * rand_type], seeds_stride_tra_part2[j + i * rand_type], seeds_location[k - reg_type * tra_num_perType],
                        path_tra_model2.format(k + j * tra_num_perType + i * rand_type * tra_num_perType),
                        steps, nx, ny, nz, i, pad)
# val_part1
for i in range(z_type):
    for j in range(rand_type):
        for k in range(reg_type * val_num_perType, (reg_type + 1) * val_num_perType):
            random_walk(seeds_axis_tra_part1[j + i * rand_type], seeds_stride_tra_part1[j + i * rand_type], seeds_location[k - reg_type * val_num_perType + tra_num_perType],
                        path_val_model1.format(k + j * val_num_perType + i * rand_type * val_num_perType),
                        steps, nx, ny, nz, i, pad)
# val_part2
for i in range(z_type):
    for j in range(rand_type):
        for k in range(reg_type * val_num_perType, (reg_type + 1) * val_num_perType):
            random_walk(seeds_axis_tra_part2[j + i * rand_type], seeds_stride_tra_part2[j + i * rand_type], seeds_location[k - reg_type * val_num_perType + tra_num_perType],
                        path_val_model2.format(k + j * val_num_perType + i * rand_type * val_num_perType),
                        steps, nx, ny, nz, i, pad)

end = time.time()
times = end - start
print('Models generation times : %d s' %times)

