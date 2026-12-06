import numpy as np
import random


def Save_models(model, path):
    m2 = []
    a = []
    for i, j in enumerate(model):
        for m, n in enumerate(j):
            for p, q in enumerate(n):
                if q:
                    a.extend([i, m, p])
                    m2.extend([a])
                    a = []
    for i in range(len(m2)):
            m2[i].append(1)
    np.savetxt(path, m2, fmt="%d", delimiter='\t')

# Type Ⅰ: rectangular prism
# 上限为改15，原来为17
def type1(path, nx, ny, nz, pad):
    L, W, H = np.indices((nx, ny, nz))
    l0 = np.random.randint(pad+1, nx-pad-8)
    w0 = np.random.randint(pad+1, ny-pad-8)
    h0 = np.random.randint(2, nz-8)   # (上界起始深度上限，上界起始深度下限)
    l1 = l0 + 8
    w1 = w0 + 8
    # h0 = 3
    h1 = h0 + 8
    model = (L < l1) & (L >= l0) & (W < w1) & (W >= w0) & (H < h1) & (H >= h0)
    Save_models(model, path)


# Type Ⅱ: dipping dike model
def type2(path, nx, ny, nz, pad):
    L, W, H = np.indices((nx, ny, nz))
    step = random.choice([-4, 4])
    deep = 2
    h0 = np.random.randint(2, nz-4*deep)
    h1 = h0 + deep
    axis = random.choice([-1, 1])
    if axis == 1:
        if step == 4:
            lower = np.random.randint(pad + 1, nx - pad - 8 - 3 * step)
        else:
            lower = np.random.randint(pad + 1 - 3 * step, nx - pad - 8)
        upper = lower + 8
        lower1 = np.random.randint(pad + 1, ny - 8)
        upper1 = lower1 + 8
        model = (L < upper) & (L >= lower) & (W < upper1) & (W >= lower1) & (H < h1) & (H >= h0)
        model1 = (L < upper + step) & (L >= lower + step) & (W < upper1) & (W >= lower1) & (H < h1 + deep) & (
                    H >= h0 + deep)
        model2 = (L < upper + 2 * step) & (L >= lower + 2 * step) & (W < upper1) & (W >= lower1) & (
                    H < h1 + 2 * deep) & (H >= h0 + 2 * deep)
        model3 = (L < upper + 3 * step) & (L >= lower + 3 * step) & (W < upper1) & (W >= lower1) & (
                    H < h1 + 3 * deep) & (H >= h0 + 3 * deep)
        model = model | model1 | model2 | model3

        Save_models(model, path)

    if axis == -1:
        if step == 4:
            lower = np.random.randint(pad + 1, ny - pad - 8 - 3 * step)
        else:
            lower = np.random.randint(pad + 1 - 3 * step, ny - pad - 8)
        upper = lower + 8
        lower1 = np.random.randint(pad + 1, nx - 8)
        upper1 = lower1 + 8
        model = (L < upper1) & (L >= lower1) & (W < upper) & (W >= lower) & (H < h1) & (H >= h0)
        model1 = (L < upper1) & (L >= lower1) & (W < upper + step) & (W >= lower + step) & (H < h1 + deep) & (
                    H >= h0 + deep)
        model2 = (L < upper1) & (L >= lower1) & (W < upper + 2 * step) & (W >= lower + 2 * step) & (
                    H < h1 + 2 * deep) & (H >= h0 + 2 * deep)
        model3 = (L < upper1) & (L >= lower1) & (W < upper + 3 * step) & (W >= lower + 3 * step) & (
                    H < h1 + 3 * deep) & (H >= h0 + 3 * deep)
        model = model | model1 | model2 | model3

        Save_models(model, path)


# Type Ⅲ: vertically separated prism
def type3(path, nx, ny, nz, pad):
    L, W, H = np.indices((nx, ny, nz))
    height = 4
    space = 4
    l0 = np.random.randint(pad+1, nx-pad-8)
    w0 = np.random.randint(pad+1, ny-pad-8)
    h0 = np.random.randint(2, nz-space-2*height)
    l1 = l0 + 8
    w1 = w0 + 8
    h1 = h0 + height
    model = (L < l1) & (L >= l0) & (W < w1) & (W >= w0) & (H < h1) & (H >= h0)
    model1 = (L < l1) & (L >= l0) & (W < w1) & (W >= w0) & (H < h1 + space + height) & (H >= h1 + space)
    model = model | model1
    Save_models(model, path)


# Type Ⅳ: syncline prism
def type4(path, nx, ny, nz, pad):
    L, W, H = np.indices((nx, ny, nz))
    # 立方体片尺寸
    lenth = 6
    lenth1 = 6
    deep = 3
    # 错位步长
    step = lenth / 2
    # 短侧最深处和长侧的距离
    step2 = 2 * lenth
    # 随机旋转
    axis = random.choice([-1, 1])
    if axis == 1:
        # 边界上下限
        # x方向
        lower = np.random.randint(pad+1, nx-pad-5*lenth)
        upper = lower + lenth
        # y方向
        lower1 = np.random.randint(pad+1, ny-pad-lenth1)
        upper1 = lower1 + lenth1
        # z方向
        h0 = np.random.randint(2, nz-6*deep)  # 原为5，修改3
        h1 = h0 + deep
        # 短侧台阶模型3块
        model = (L < upper) & (L >= lower) & (W < upper1) & (W >= lower1) & (H < h1) & (H >= h0)
        model1 = (L < upper + step) & (L >= lower + step) & (W < upper1) & (W >= lower1) & (H < h1 + deep) & (
                    H >= h0 + deep)
        model2 = (L < upper + 2 * step) & (L >= lower + 2 * step) & (W < upper1) & (W >= lower1) & (
                    H < h1 + 2 * deep) & (H >= h0 + 2 * deep)
        # 长侧台阶模型下部4块
        model3 = (L < upper + 2 * step + step2) & (L >= lower + 2 * step + step2) & (W < upper1) & (W >= lower1) & (
                    H < h1 + 2 * deep) & (H >= h0 + 2 * deep)
        model4 = (L < upper + step + step2) & (L >= lower + step + step2) & (W < upper1) & (W >= lower1) & (
                    H < h1 + 3 * deep) & (H >= h0 + 3 * deep)
        model5 = (L < upper + step2) & (L >= lower + step2) & (W < upper1) & (W >= lower1) & (H < h1 + 4 * deep) & (
                    H >= h0 + 4 * deep)
        model6 = (L < upper - step + step2) & (L >= lower - step + step2) & (W < upper1) & (W >= lower1) & (
                    H < h1 + 5 * deep) & (H >= h0 + 5 * deep)
        # 长侧台阶模型上部2块
        model7 = (L < upper + 3 * step + step2) & (L >= lower + 3 * step + step2) & (W < upper1) & (W >= lower1) & (
                    H < h1 + deep) & (H >= h0 + deep)
        model8 = (L < upper + 4 * step + step2) & (L >= lower + 4 * step + step2) & (W < upper1) & (W >= lower1) & (
                    H < h1) & (H >= h0)
        model = model | model1 | model2 | model3 | model4 | model5 | model6 | model7 | model8

        Save_models(model, path)

    if axis == -1:
        # 边界上下限
        lower = np.random.randint(pad+1, ny-pad-5*lenth1)
        upper = lower + lenth
        lower1 = np.random.randint(pad+1, nx-pad-lenth)
        upper1 = lower1 + lenth1
        h0 = np.random.randint(2, nz-6*deep)  # 原为5，修改3
        h1 = h0 + deep
        # 短侧台阶模型3块
        model = (W < upper) & (W >= lower) & (L < upper1) & (L >= lower1) & (H < h1) & (H >= h0)
        model1 = (W < upper + step) & (W >= lower + step) & (L < upper1) & (L >= lower1) & (H < h1 + deep) & (
                    H >= h0 + deep)
        model2 = (W < upper + 2 * step) & (W >= lower + 2 * step) & (L < upper1) & (L >= lower1) & (
                    H < h1 + 2 * deep) & (H >= h0 + 2 * deep)
        # 长侧台阶模型下部4块
        model3 = (W < upper + 2 * step + step2) & (W >= lower + 2 * step + step2) & (L < upper1) & (L >= lower1) & (
                    H < h1 + 2 * deep) & (H >= h0 + 2 * deep)
        model4 = (W < upper + step + step2) & (W >= lower + step + step2) & (L < upper1) & (L >= lower1) & (
                    H < h1 + 3 * deep) & (H >= h0 + 3 * deep)
        model5 = (W < upper + step2) & (W >= lower + step2) & (L < upper1) & (L >= lower1) & (H < h1 + 4 * deep) & (
                    H >= h0 + 4 * deep)
        model6 = (W < upper - step + step2) & (W >= lower - step + step2) & (L < upper1) & (L >= lower1) & (
                    H < h1 + 5 * deep) & (H >= h0 + 5 * deep)
        # 长侧台阶模型上部2块
        model7 = (W < upper + 3 * step + step2) & (W >= lower + 3 * step + step2) & (L < upper1) & (L >= lower1) & (
                    H < h1 + deep) & (H >= h0 + deep)
        model8 = (W < upper + 4 * step + step2) & (W >= lower + 4 * step + step2) & (L < upper1) & (L >= lower1) & (
                    H < h1) & (H >= h0)
        model = model | model1 | model2 | model3 | model4 | model5 | model6 | model7 | model8

        Save_models(model, path)


# Type Ⅴ: parallel vertical prisms model
def type5(path, nx, ny, nz, pad):
    L, W, H = np.indices((nx, ny, nz))
    # 立方体片尺寸
    lenth = 4
    lenth1 = 8
    deep = 8
    # z方向错位步长
    step = 4
    # 模型间距
    step2 = 2*lenth
    # 随机旋转
    axis = random.choice([-1, 1])
    if axis == 1:
        # 边界上下限
        lower = np.random.randint(pad+1, nx-pad-lenth-step2)
        upper = lower + lenth
        lower1 = np.random.randint(pad+1, ny-pad-lenth1)
        upper1 = lower1 + lenth1
        h0 = np.random.randint(pad+1, nz-deep-step)  # 原为9，修改8
        h1 = h0 + deep

        model = (L < upper) & (L >= lower) & (W < upper1) & (W >= lower1) & (H < h1) & (H >= h0)

        model1 = (L < upper + step2) & (L >= lower + step2) & (W < upper1) & (W >= lower1) & (H < h1 + step) & (
                    H >= h0 + step)
        model = model | model1
        Save_models(model, path)
    if axis == -1:
        # 边界上下限
        lower = np.random.randint(pad+1, ny-pad-lenth-step2)
        upper = lower + lenth
        lower1 = np.random.randint(pad+1, nx-pad-lenth1)
        upper1 = lower1 + lenth1
        h0 = np.random.randint(pad+1, nz-deep-step)  # 原为9，修改8
        h1 = h0 + deep

        model = (L < upper1) & (L >= lower1) & (W < upper) & (W >= lower) & (H < h1) & (H >= h0)

        model1 = (L < upper1) & (L >= lower1) & (W < upper + step2) & (W >= lower + step2) & (H < h1 + step) & (
                    H >= h0 + step)
        model = model | model1
        Save_models(model, path)


# # Type Ⅵ: faulted prism

def type6(path, nx, ny, nz, pad):
    L, W, H = np.indices((nx, ny, nz))
    # 立方体片尺寸
    lenth = 6
    lenth1 = 6
    deep = 3
    # 错位步长
    step = lenth // 2
    # 上半模型最下部立方体片平移距离
    step2 = 2 * lenth
    # 随机旋转
    axis = random.choice([-1, 1])
    if axis == 1:
        lower = np.random.randint(pad+1, nx-pad-lenth-step2-lenth-2*step)
        upper = lower + lenth
        lower1 = np.random.randint(pad+1, ny-pad-lenth1)
        upper1 = lower1 + lenth1
        h0 = np.random.randint(2, nz-6*deep)  # 原为5，修改4
        h1 = h0 + deep
        
        model = (L < upper) & (L >= lower) & (W < upper1) & (W >= lower1) & (H < h1) & (H >= h0)
        model1 = (L < upper + step) & (L >= lower + step) & (W < upper1) & (W >= lower1) & (H < h1 + deep) & (
                    H >= h0 + deep)
        model2 = (L < upper + 2 * step) & (L >= lower + 2 * step) & (W < upper1) & (W >= lower1) & (
                    H < h1 + 2 * deep) & (H >= h0 + 2 * deep)

        model4 = (L < upper + 2 * step + step2) & (L >= lower + 2 * step + step2) & (W < upper1) & (W >= lower1) & (
                    H < h1 + 3 * deep) & (H >= h0 + 3 * deep)
        model5 = (L < upper + 3 * step + step2) & (L >= lower + 3 * step + step2) & (W < upper1) & (W >= lower1) & (
                    H < h1 + 4 * deep) & (H >= h0 + 4 * deep)
        model6 = (L < upper + 4 * step + step2) & (L >= lower + 4 * step + step2) & (W < upper1) & (W >= lower1) & (
                    H < h1 + 5 * deep) & (H >= h0 + 5 * deep)

        model = model | model1 | model2 | model4 | model5 | model6

        Save_models(model, path)

    if axis == -1:
        lower = np.random.randint(pad+1, ny-pad-lenth-step2-lenth-2*step)
        upper = lower + lenth
        lower1 = np.random.randint(pad+1, nx-pad-lenth1)
        upper1 = lower1 + lenth1
        h0 = np.random.randint(2, nz-6*deep)  # 原为5，修改4
        h1 = h0 + deep

        model = (L < upper1) & (L >= lower1) & (W < upper) & (W >= lower) & (H < h1) & (H >= h0)
        model1 = (L < upper1) & (L >= lower1) & (W < upper + step) & (W >= lower + step) & (H < h1 + deep) & (
                    H >= h0 + deep)
        model2 = (L < upper1) & (L >= lower1) & (W < upper + 2 * step) & (W >= lower + 2 * step) & (
                    H < h1 + 2 * deep) & (H >= h0 + 2 * deep)

        model4 = (L < upper1) & (L >= lower1) & (W < upper + 2 * step + step2) & (W >= lower + 2 * step + step2) & (
                    H < h1 + 3 * deep) & (H >= h0 + 3 * deep)
        model5 = (L < upper1) & (L >= lower1) & (W < upper + 3 * step + step2) & (W >= lower + 3 * step + step2) & (
                    H < h1 + 4 * deep) & (H >= h0 + 4 * deep)
        model6 = (L < upper1) & (L >= lower1) & (W < upper + 4 * step + step2) & (W >= lower + 4 * step + step2) & (
                    H < h1 + 5 * deep) & (H >= h0 + 5 * deep)
        model = model | model1 | model2 | model4 | model5 | model6

        Save_models(model, path)
# ------------------------
# def run_1(seeds, num_steps, nx, ny, nz, pad):
#     # +模型向下平移，-模型向上平移
#     xyz = []
#     xyz1 = []
#     # 块体1起始点
#     x0 = random.randint(nx // 2 - nx // 4, nx // 2 + nx // 4)
#     y0 = random.randint(ny // 2 - ny // 4, ny // 2 + ny // 4)
#     z0 = random.randint(nz // 2 - nz // 4, nz // 2 + nz // 4)
#     # # 块体2起始点
#     # x1 = random.randint(nx // 2 - nx // 4, nx // 2 + nx // 4)
#     # y1 = random.randint(ny // 2 - ny // 4, ny // 2 + ny // 4)
#     # z1 = random.randint(nz // 2 - nz // 4, nz // 2 + nz // 4)
#     # 块体1起始点
#     cube1 = [x0, y0, z0]
#     cube2 = [x0 + 1, y0, z0]
#     cube3 = [x0, y0 + 1, z0]
#     cube4 = [x0 + 1, y0 + 1, z0]
#     cube5 = [x0, y0, z0 + 1]
#     cube6 = [x0 + 1, y0, z0 + 1]
#     cube7 = [x0, y0 + 1, z0 + 1]
#     cube8 = [x0 + 1, y0 + 1, z0 + 1]
#     # # 块体2起始点
#     # cube11 = [x1, y1, z1]
#     # cube22 = [x1 + 1, y1, z1]
#     # cube33 = [x1, y1 + 1, z1]
#     # cube44 = [x1 + 1, y1 + 1, z1]
#     # cube55 = [x1, y1, z1 + 1]
#     # cube66 = [x1 + 1, y1, z1 + 1]
#     # cube77 = [x1, y1 + 1, z1 + 1]
#     # cube88 = [x1 + 1, y1 + 1, z1 + 1]
#     # 两个相同形态不同位置的块体
#     xyz.extend((cube1, cube2, cube3, cube4, cube5, cube6, cube7, cube8))
#     # xyz1.extend((cube11, cube22, cube33, cube44, cube55, cube66, cube77, cube88))
#     for i in range(int(num_steps)):
#         random.seed(seeds[i])
#         axis = random.randint(0, 2)
#         random.seed(seeds[i])
#         stride = random.choice([-2, 2])
#         cube1[axis] += stride
#         cube2[axis] += stride
#         cube3[axis] += stride
#         cube4[axis] += stride
#         cube5[axis] += stride
#         cube6[axis] += stride
#         cube7[axis] += stride
#         cube8[axis] += stride
#
#         # cube11[axis] += stride
#         # cube22[axis] += stride
#         # cube33[axis] += stride
#         # cube44[axis] += stride
#         # cube55[axis] += stride
#         # cube66[axis] += stride
#         # cube77[axis] += stride
#         # cube88[axis] += stride
#         # # nx方向触及边界
#         # # 左 abs(cube1[0]-(pad+1))
#         # stridex = stride
#         # if cube1[0] <= pad + 1 or cube11[0] <= pad + 1:
#         #     cube1[0] = cube3[0] = cube5[0] = cube7[0] = cube1[0] - stridex
#         #     cube2[0] = cube4[0] = cube6[0] = cube8[0] = cube1[0] - stridex + 1
#         #     cube11[0] = cube33[0] = cube55[0] = cube77[0] = cube11[0] - stridex
#         #     cube22[0] = cube44[0] = cube66[0] = cube88[0] = cube11[0] - stridex + 1
#         # # 右
#         # if cube8[0] >= nx - pad - 1 or cube88[0] >= nx - pad - 1:
#         #     cube1[0] = cube3[0] = cube5[0] = cube7[0] = cube8[0] - stridex - 1
#         #     cube2[0] = cube4[0] = cube6[0] = cube8[0] = cube8[0] - stridex
#         #     cube11[0] = cube33[0] = cube55[0] = cube77[0] = cube88[0] - stridex - 1
#         #     cube22[0] = cube44[0] = cube66[0] = cube88[0] = cube88[0] - stridex
#         # # ny方向触及边界
#         # # 左
#         # stridey = stride
#         # if cube1[1] <= pad + 1 or cube11[1] <= pad + 1:
#         #     cube1[1] = cube2[1] = cube5[1] = cube6[1] = cube1[1] - stridey
#         #     cube3[1] = cube4[1] = cube7[1] = cube8[1] = cube1[1] - stridey + 1
#         #     cube11[1] = cube22[1] = cube55[1] = cube66[1] = cube11[1] - stridey
#         #     cube33[1] = cube44[1] = cube77[1] = cube88[1] = cube11[1] - stridey + 1
#         # # 右
#         # if cube8[1] >= ny - pad - 1 or cube88[1] >= ny - pad - 1:
#         #     cube1[1] = cube2[1] = cube5[1] = cube6[1] = cube8[1] - stridey - 1
#         #     cube3[1] = cube4[1] = cube7[1] = cube8[1] = cube8[1] - stridey
#         #     cube11[1] = cube22[1] = cube55[1] = cube66[1] = cube88[1] - stridey - 1
#         #     cube33[1] = cube44[1] = cube77[1] = cube88[1] = cube88[1] - stridey
#         # # nz方向触及边界
#         # # 上 stride<0
#         # stridez = stride
#         # if cube1[2] <= 2 or cube11[2] <= 2:
#         #     cube1[2] = cube2[2] = cube3[2] = cube4[2] = cube1[2] - stridez
#         #     cube5[2] = cube6[2] = cube7[2] = cube8[2] = cube1[2] - stridez + 1
#         #     cube11[2] = cube22[2] = cube33[2] = cube44[2] = cube11[2] - stridez
#         #     cube55[2] = cube66[2] = cube77[2] = cube88[2] = cube11[2] - stridez + 1
#         # # 下 stride>0
#         # if cube8[2] >= nz - 1 or cube88[2] >= nz - 1:
#         #     cube1[2] = cube2[2] = cube3[2] = cube4[2] = cube8[2] - stridez - 1
#         #     cube5[2] = cube6[2] = cube7[2] = cube8[2] = cube8[2] - stridez
#         #     cube11[2] = cube22[2] = cube33[2] = cube44[2] = cube88[2] - stridez - 1
#         #     cube55[2] = cube66[2] = cube77[2] = cube88[2] = cube88[2] - stridez
#
#         if cube1[0] <= pad + 1:
#             cube1[0] = cube3[0] = cube5[0] = cube7[0] = 1
#             cube2[0] = cube4[0] = cube6[0] = cube8[0] = 2
#         if cube8[0] >= nx - pad - 1:
#             cube1[0] = cube3[0] = cube5[0] = cube7[0] = nx - pad - 1 - 1
#             cube2[0] = cube4[0] = cube6[0] = cube8[0] = nx - pad - 1
#
#         if cube1[1] <= pad + 1:
#             cube1[1] = cube2[1] = cube5[1] = cube6[1] = 1
#             cube3[1] = cube4[1] = cube7[1] = cube8[1] = 2
#         if cube8[1] >= ny - pad - 1:
#             cube1[1] = cube2[1] = cube5[1] = cube6[1] = ny - pad - 1 - 1
#             cube3[1] = cube4[1] = cube7[1] = cube8[1] = ny - pad - 1
#
#         if cube1[2] <= 2:
#             cube1[2] = cube2[2] = cube3[2] = cube4[2] = 2
#             cube5[2] = cube6[2] = cube7[2] = cube8[2] = 2 + 1
#         if cube8[2] >= nz - 1:
#             cube1[2] = cube2[2] = cube3[2] = cube4[2] = nz - 1 - 1
#             cube5[2] = cube6[2] = cube7[2] = cube8[2] = nz - 1
#
#         xyz.extend((cube1[:], cube2[:], cube3[:], cube4[:], cube5[:], cube6[:], cube7[:], cube8[:]))
#         # xyz1.extend((cube11[:], cube22[:], cube33[:], cube44[:], cube55[:], cube66[:], cube77[:], cube88[:]))
#     return xyz
# ------------------------

def run_1(seeds_axis, seeds_stride, seeds_location, num_steps, nx, ny, nz, nsz, pad):
    # +模型向下平移，-模型向上平移
    xyz = []
    # 块体1起始点
    random.seed(seeds_location)
    x0 = random.randint(nx // 2 - nx // 4, nx // 2 + nx // 4)
    random.seed(seeds_location)
    y0 = random.randint(ny // 2 - ny // 4, ny // 2 + ny // 4)
    z0 = nz // 6 + nsz
    cur1 = [x0, y0, z0]
    cur2 = [x0, y0, z0 + 1]
    cur3 = [x0, y0, z0 + 2]

    cur4 = [x0, y0 + 1, z0]
    cur5 = [x0, y0 + 1, z0 + 1]
    cur6 = [x0, y0 + 1, z0 + 2]

    cur7 = [x0, y0 + 2, z0]
    cur8 = [x0, y0 + 2, z0 + 1]
    cur9 = [x0, y0 + 2, z0 + 2]

    cur10 = [x0 + 1, y0, z0]
    cur11 = [x0 + 1, y0, z0 + 1]
    cur12 = [x0 + 1, y0, z0 + 2]

    cur13 = [x0 + 1, y0 + 1, z0]
    cur14 = [x0 + 1, y0 + 1, z0 + 1]
    cur15 = [x0 + 1, y0 + 1, z0 + 2]

    cur16 = [x0 + 1, y0 + 2, z0]
    cur17 = [x0 + 1, y0 + 2, z0 + 1]
    cur18 = [x0 + 1, y0 + 2, z0 + 2]

    cur19 = [x0 + 2, y0, z0]
    cur20 = [x0 + 2, y0, z0 + 1]
    cur21 = [x0 + 2, y0, z0 + 2]

    cur22 = [x0 + 2, y0 + 1, z0]
    cur23 = [x0 + 2, y0 + 1, z0 + 1]
    cur24 = [x0 + 2, y0 + 1, z0 + 2]

    cur25 = [x0 + 2, y0 + 2, z0]
    cur26 = [x0 + 2, y0 + 2, z0 + 1]
    cur27 = [x0 + 2, y0 + 2, z0 + 2]

    xyz.extend((cur1, cur2, cur3, cur4, cur5, cur6, cur7, cur8, cur9,
                cur10, cur11, cur12, cur13, cur14, cur15, cur16, cur17, cur18,
                cur19, cur20, cur21, cur22, cur23, cur24, cur25, cur26, cur27))
    for i in range(int(num_steps)):
        random.seed(seeds_axis[i])
        axis = random.randint(0, 2)
        random.seed(seeds_stride[i])
        stride = random.choice([-1, 1])
        cur1[axis] += stride
        cur2[axis] += stride
        cur3[axis] += stride
        cur4[axis] += stride
        cur5[axis] += stride
        cur6[axis] += stride
        cur7[axis] += stride
        cur8[axis] += stride
        cur9[axis] += stride
        cur10[axis] += stride
        cur11[axis] += stride
        cur12[axis] += stride
        cur13[axis] += stride
        cur14[axis] += stride
        cur15[axis] += stride
        cur16[axis] += stride
        cur17[axis] += stride
        cur18[axis] += stride
        cur19[axis] += stride
        cur20[axis] += stride
        cur21[axis] += stride
        cur22[axis] += stride
        cur23[axis] += stride
        cur24[axis] += stride
        cur25[axis] += stride
        cur26[axis] += stride
        cur27[axis] += stride
        if cur1[0] <= pad+1:
            cur1[0] = cur2[0] = cur3[0] = cur4[0] = cur5[0] = cur6[0] = cur7[0] = cur8[0] = cur9[0] = pad+1
            cur10[0] = cur11[0] = cur12[0] = cur13[0] = cur14[0] = cur15[0] = cur16[0] = cur17[0] = cur18[0] = pad+2
            cur19[0] = cur20[0] = cur21[0] = cur22[0] = cur23[0] = cur24[0] = cur25[0] = cur26[0] = cur27[0] = pad+3
        if cur19[0] >= nx-pad-1:
            cur1[0] = cur2[0] = cur3[0] = cur4[0] = cur5[0] = cur6[0] = cur7[0] = cur8[0] = cur9[0] = nx-pad-3
            cur10[0] = cur11[0] = cur12[0] = cur13[0] = cur14[0] = cur15[0] = cur16[0] = cur17[0] = cur18[0] = nx-pad-2
            cur19[0] = cur20[0] = cur21[0] = cur22[0] = cur23[0] = cur24[0] = cur25[0] = cur26[0] = cur27[0] = nx-pad-1

        if cur1[1] <= pad+1:
            cur1[1] = cur2[1] = cur3[1] = cur10[1] = cur11[1] = cur12[1] = cur19[1] = cur20[1] = cur21[1] = pad+1
            cur4[1] = cur5[1] = cur6[1] = cur13[1] = cur14[1] = cur15[1] = cur22[1] = cur23[1] = cur24[1] = pad+2
            cur7[1] = cur8[1] = cur9[1] = cur16[1] = cur17[1] = cur18[1] = cur25[1] = cur26[1] = cur27[1] = pad+3
        if cur7[1] >= ny-pad-1:
            cur1[1] = cur2[1] = cur3[1] = cur10[1] = cur11[1] = cur12[1] = cur19[1] = cur20[1] = cur21[1] = ny-pad-3
            cur4[1] = cur5[1] = cur6[1] = cur13[1] = cur14[1] = cur15[1] = cur22[1] = cur23[1] = cur24[1] = ny-pad-2
            cur7[1] = cur8[1] = cur9[1] = cur16[1] = cur17[1] = cur18[1] = cur25[1] = cur26[1] = cur27[1] = ny-pad-1

        if cur1[2] <= 2:
            cur1[2] = cur4[2] = cur7[2] = cur10[2] = cur13[2] = cur16[2] = cur19[2] = cur22[2] = cur25[2] = 2
            cur2[2] = cur5[2] = cur8[2] = cur11[2] = cur14[2] = cur17[2] = cur20[2] = cur23[2] = cur26[2] = 2 + 1
            cur3[2] = cur6[2] = cur9[2] = cur12[2] = cur15[2] = cur18[2] = cur21[2] = cur24[2] = cur27[2] = 2 + 2
        if cur3[2] >= nz:
            cur1[2] = cur4[2] = cur7[2] = cur10[2] = cur13[2] = cur16[2] = cur19[2] = cur22[2] = cur25[2] = nz - 1 - 2
            cur2[2] = cur5[2] = cur8[2] = cur11[2] = cur14[2] = cur17[2] = cur20[2] = cur23[2] = cur26[2] = nz - 1 - 1
            cur3[2] = cur6[2] = cur9[2] = cur12[2] = cur15[2] = cur18[2] = cur21[2] = cur24[2] = cur27[2] = nz - 1

        xyz.extend((cur1[:], cur2[:], cur3[:], cur4[:], cur5[:], cur6[:], cur7[:], cur8[:], cur9[:],
                    cur10[:], cur11[:], cur12[:], cur13[:], cur14[:], cur15[:], cur16[:], cur17[:], cur18[:],
                    cur19[:], cur20[:], cur21[:], cur22[:], cur23[:], cur24[:], cur25[:], cur26[:], cur27[:]))

    return xyz

def run_2(seeds_axis, seeds_stride, seeds_location, num_steps, nx, ny, nz, nsz, pad):
    # +模型向下平移，-模型向上平移
    xyz = []
    # 块体1起始点
    random.seed(seeds_location)
    x0 = random.randint(nx // 2 - nx // 4, nx // 2 + nx // 4)
    random.seed(seeds_location)
    y0 = random.randint(ny // 2 - ny // 4, ny // 2 + ny // 4)
    z0 = nz // 6 + nsz
    cur1 = [x0, y0, z0]
    cur2 = [x0, y0, z0 + 1]
    cur3 = [x0, y0, z0 + 2]

    cur4 = [x0, y0 + 1, z0]
    cur5 = [x0, y0 + 1, z0 + 1]
    cur6 = [x0, y0 + 1, z0 + 2]

    cur7 = [x0, y0 + 2, z0]
    cur8 = [x0, y0 + 2, z0 + 1]
    cur9 = [x0, y0 + 2, z0 + 2]

    cur10 = [x0 + 1, y0, z0]
    cur11 = [x0 + 1, y0, z0 + 1]
    cur12 = [x0 + 1, y0, z0 + 2]

    cur13 = [x0 + 1, y0 + 1, z0]
    cur14 = [x0 + 1, y0 + 1, z0 + 1]
    cur15 = [x0 + 1, y0 + 1, z0 + 2]

    cur16 = [x0 + 1, y0 + 2, z0]
    cur17 = [x0 + 1, y0 + 2, z0 + 1]
    cur18 = [x0 + 1, y0 + 2, z0 + 2]

    cur19 = [x0 + 2, y0, z0]
    cur20 = [x0 + 2, y0, z0 + 1]
    cur21 = [x0 + 2, y0, z0 + 2]

    cur22 = [x0 + 2, y0 + 1, z0]
    cur23 = [x0 + 2, y0 + 1, z0 + 1]
    cur24 = [x0 + 2, y0 + 1, z0 + 2]

    cur25 = [x0 + 2, y0 + 2, z0]
    cur26 = [x0 + 2, y0 + 2, z0 + 1]
    cur27 = [x0 + 2, y0 + 2, z0 + 2]

    xyz.extend((cur1, cur2, cur3, cur4, cur5, cur6, cur7, cur8, cur9,
                cur10, cur11, cur12, cur13, cur14, cur15, cur16, cur17, cur18,
                cur19, cur20, cur21, cur22, cur23, cur24, cur25, cur26, cur27))
    for i in range(int(num_steps)):
        random.seed(seeds_axis[i])
        axis = random.randint(0, 2)
        random.seed(seeds_stride[i])
        stride = random.choice([-1, 1])
        cur1[axis] += stride
        cur2[axis] += stride
        cur3[axis] += stride
        cur4[axis] += stride
        cur5[axis] += stride
        cur6[axis] += stride
        cur7[axis] += stride
        cur8[axis] += stride
        cur9[axis] += stride
        cur10[axis] += stride
        cur11[axis] += stride
        cur12[axis] += stride
        cur13[axis] += stride
        cur14[axis] += stride
        cur15[axis] += stride
        cur16[axis] += stride
        cur17[axis] += stride
        cur18[axis] += stride
        cur19[axis] += stride
        cur20[axis] += stride
        cur21[axis] += stride
        cur22[axis] += stride
        cur23[axis] += stride
        cur24[axis] += stride
        cur25[axis] += stride
        cur26[axis] += stride
        cur27[axis] += stride
        if cur1[0] <= pad+1:
            cur1[0] = cur2[0] = cur3[0] = cur4[0] = cur5[0] = cur6[0] = cur7[0] = cur8[0] = cur9[0] = pad+1
            cur10[0] = cur11[0] = cur12[0] = cur13[0] = cur14[0] = cur15[0] = cur16[0] = cur17[0] = cur18[0] = pad+2
            cur19[0] = cur20[0] = cur21[0] = cur22[0] = cur23[0] = cur24[0] = cur25[0] = cur26[0] = cur27[0] = pad+3
        if cur19[0] >= nx-pad-1:
            cur1[0] = cur2[0] = cur3[0] = cur4[0] = cur5[0] = cur6[0] = cur7[0] = cur8[0] = cur9[0] = nx-pad-3
            cur10[0] = cur11[0] = cur12[0] = cur13[0] = cur14[0] = cur15[0] = cur16[0] = cur17[0] = cur18[0] = nx-pad-2
            cur19[0] = cur20[0] = cur21[0] = cur22[0] = cur23[0] = cur24[0] = cur25[0] = cur26[0] = cur27[0] = nx-pad-1

        if cur1[1] <= pad+1:
            cur1[1] = cur2[1] = cur3[1] = cur10[1] = cur11[1] = cur12[1] = cur19[1] = cur20[1] = cur21[1] = pad+1
            cur4[1] = cur5[1] = cur6[1] = cur13[1] = cur14[1] = cur15[1] = cur22[1] = cur23[1] = cur24[1] = pad+2
            cur7[1] = cur8[1] = cur9[1] = cur16[1] = cur17[1] = cur18[1] = cur25[1] = cur26[1] = cur27[1] = pad+3
        if cur7[1] >= ny-pad-1:
            cur1[1] = cur2[1] = cur3[1] = cur10[1] = cur11[1] = cur12[1] = cur19[1] = cur20[1] = cur21[1] = ny-pad-3
            cur4[1] = cur5[1] = cur6[1] = cur13[1] = cur14[1] = cur15[1] = cur22[1] = cur23[1] = cur24[1] = ny-pad-2
            cur7[1] = cur8[1] = cur9[1] = cur16[1] = cur17[1] = cur18[1] = cur25[1] = cur26[1] = cur27[1] = ny-pad-1

        if cur1[2] <= 2:
            cur1[2] = cur4[2] = cur7[2] = cur10[2] = cur13[2] = cur16[2] = cur19[2] = cur22[2] = cur25[2] = 2
            cur2[2] = cur5[2] = cur8[2] = cur11[2] = cur14[2] = cur17[2] = cur20[2] = cur23[2] = cur26[2] = 2 + 1
            cur3[2] = cur6[2] = cur9[2] = cur12[2] = cur15[2] = cur18[2] = cur21[2] = cur24[2] = cur27[2] = 2 + 2
        if cur3[2] >= nz:
            cur1[2] = cur4[2] = cur7[2] = cur10[2] = cur13[2] = cur16[2] = cur19[2] = cur22[2] = cur25[2] = nz - 1 - 2
            cur2[2] = cur5[2] = cur8[2] = cur11[2] = cur14[2] = cur17[2] = cur20[2] = cur23[2] = cur26[2] = nz - 1 - 1
            cur3[2] = cur6[2] = cur9[2] = cur12[2] = cur15[2] = cur18[2] = cur21[2] = cur24[2] = cur27[2] = nz - 1

        xyz.extend((cur1[:], cur2[:], cur3[:], cur4[:], cur5[:], cur6[:], cur7[:], cur8[:], cur9[:],
                    cur10[:], cur11[:], cur12[:], cur13[:], cur14[:], cur15[:], cur16[:], cur17[:], cur18[:],
                    cur19[:], cur20[:], cur21[:], cur22[:], cur23[:], cur24[:], cur25[:], cur26[:], cur27[:]))

    return xyz

def random_walk(seeds_axis, seeds_stride, seeds_location, filepath, num_steps, nx, ny, nz, nsz, pad):
    num_part = 1
    if num_part == 1:
        model1= run_1(seeds_axis, seeds_stride, seeds_location, num_steps, nx, ny, nz, nsz, pad)
        xyz = model1
        for i in range(len(xyz)):
            xyz[i].append(1)
        np.savetxt(filepath, xyz, fmt="%d", delimiter='\t')
    if num_part == 2:
        num_steps = num_steps // 2
        model1 = run_1(seeds_axis, seeds_stride, seeds_location, num_steps, nx, ny, nz, nsz, pad)
        model2 = run_2(seeds_axis, seeds_stride, seeds_location, num_steps, nx, ny, nz, nsz, pad)
        xyz = model1 + model2
        for i in range(len(xyz)):
            xyz[i].append(1)
        np.savetxt(filepath, xyz, fmt="%d", delimiter='\t')

#  ---------------------------------------------------------------------------------------------
# import matplotlib as mpl
# from mpl_toolkits.mplot3d import Axes3D
# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd
# import random
# import time
# import scipy.io as scio
# import math
# import h5py
# from matplotlib.colors import ListedColormap
# import matplotlib.colors as colors
# import os
#
# # plt.rc('font',family='Times New Roman', size=20)
# # %%
# L = 64
# W = 64
# H = 16
# D1 = 1
# D2 = 16
#
# step1 = 70
# step2 = 100
# number = 34000
# path = r"./data/GravInv1/"
# if not os.path.exists(path):
#     os.makedirs(path)
#
#
# # %%
# # GravInv1
# class Random_walk:
#     def __init__(self):
#         self.L = L - 3
#         self.W = W - 3
#         self.H = H
#         self.D1 = D1
#         self.D2 = D2 - 3
#
#     def walk(self, step1, step2):
#         steps = random.randint(step1, step2)
#         xyz = []
#         x0 = random.randint(1, self.L)
#         y0 = random.randint(1, self.W)
#         z0 = random.randint(self.D1, self.D2)
#
#         cur1 = [x0, y0, z0]
#         cur2 = [x0, y0, z0 + 1]
#         cur3 = [x0, y0, z0 + 2]
#
#         cur4 = [x0, y0 + 1, z0]
#         cur5 = [x0, y0 + 1, z0 + 1]
#         cur6 = [x0, y0 + 1, z0 + 2]
#
#         cur7 = [x0, y0 + 2, z0]
#         cur8 = [x0, y0 + 2, z0 + 1]
#         cur9 = [x0, y0 + 2, z0 + 2]
#
#         cur10 = [x0 + 1, y0, z0]
#         cur11 = [x0 + 1, y0, z0 + 1]
#         cur12 = [x0 + 1, y0, z0 + 2]
#
#         cur13 = [x0 + 1, y0 + 1, z0]
#         cur14 = [x0 + 1, y0 + 1, z0 + 1]
#         cur15 = [x0 + 1, y0 + 1, z0 + 2]
#
#         cur16 = [x0 + 1, y0 + 2, z0]
#         cur17 = [x0 + 1, y0 + 2, z0 + 1]
#         cur18 = [x0 + 1, y0 + 2, z0 + 2]
#
#         cur19 = [x0 + 2, y0, z0]
#         cur20 = [x0 + 2, y0, z0 + 1]
#         cur21 = [x0 + 2, y0, z0 + 2]
#
#         cur22 = [x0 + 2, y0 + 1, z0]
#         cur23 = [x0 + 2, y0 + 1, z0 + 1]
#         cur24 = [x0 + 2, y0 + 1, z0 + 2]
#
#         cur25 = [x0 + 2, y0 + 2, z0]
#         cur26 = [x0 + 2, y0 + 2, z0 + 1]
#         cur27 = [x0 + 2, y0 + 2, z0 + 2]
#
#         xyz.extend((cur1, cur2, cur3, cur4, cur5, cur6, cur7, cur8, cur9,
#                     cur10, cur11, cur12, cur13, cur14, cur15, cur16, cur17, cur18,
#                     cur19,cur20,cur21,cur22,cur23,cur24,cur25,cur26,cur27))
#         for _ in range(steps):
#             axis = random.randint(0, 2)
#             stride = random.choice([-3, 3])
#
#             cur1[axis] += stride
#             cur2[axis] += stride
#             cur3[axis] += stride
#             cur4[axis] += stride
#             cur5[axis] += stride
#             cur6[axis] += stride
#             cur7[axis] += stride
#             cur8[axis] += stride
#             cur9[axis] += stride
#             cur10[axis] += stride
#             cur11[axis] += stride
#             cur12[axis] += stride
#             cur13[axis] += stride
#             cur14[axis] += stride
#             cur15[axis] += stride
#             cur16[axis] += stride
#             cur17[axis] += stride
#             cur18[axis] += stride
#             cur19[axis] += stride
#             cur20[axis] += stride
#             cur21[axis] += stride
#             cur22[axis] += stride
#             cur23[axis] += stride
#             cur24[axis] += stride
#             cur25[axis] += stride
#             cur26[axis] += stride
#             cur27[axis] += stride
#             if cur1[0] <= 1:
#                 cur1[0] = cur2[0] = cur3[0] = cur4[0] = cur5[0] = cur6[0] = cur7[0] = cur8[0] = cur9[0] = 1
#                 cur10[0] = cur11[0] = cur12[0] = cur13[0] = cur14[0] = cur15[0] = cur16[0] = cur17[0] = cur18[0] = 2
#                 cur19[0] = cur20[0] = cur21[0] = cur22[0] = cur23[0] = cur24[0] = cur25[0] = cur26[0] = cur27[0] = 3
#             if cur19[0] >= L:
#                 cur1[0] = cur2[0] = cur3[0] = cur4[0] = cur5[0] = cur6[0] = cur7[0] = cur8[0] = cur9[0] = L - 3
#                 cur10[0] = cur11[0] = cur12[0] = cur13[0] = cur14[0] = cur15[0] = cur16[0] = cur17[0] = cur18[0] = L - 2
#                 cur19[0] = cur20[0] = cur21[0] = cur22[0] = cur23[0] = cur24[0] = cur25[0] = cur26[0] = cur27[0] = L - 1
#
#             if cur1[1] <= 1:
#                 cur1[1] = cur2[1] = cur3[1] = cur10[1] = cur11[1] = cur12[1] = cur19[1] = cur20[1] = cur21[1] = 1
#                 cur4[1] = cur5[1] = cur6[1] = cur13[1] = cur14[1] = cur15[1] = cur22[1] = cur23[1] = cur24[1] = 2
#                 cur7[1] = cur8[1] = cur9[1] = cur16[1] = cur17[1] = cur18[1] = cur25[1] = cur26[1] = cur27[1] = 3
#             if cur7[1] >= W:
#                 cur1[1] = cur2[1] = cur3[1] = cur10[1] = cur11[1] = cur12[1] = cur19[1] = cur20[1] = cur21[1] = W - 3
#                 cur4[1] = cur5[1] = cur6[1] = cur13[1] = cur14[1] = cur15[1] = cur22[1] = cur23[1] = cur24[1] = W - 2
#                 cur7[1] = cur8[1] = cur9[1] = cur16[1] = cur17[1] = cur18[1] = cur25[1] = cur26[1] = cur27[1] = W - 1
#
#             if cur1[2] <= D1:
#                 cur1[2] = cur4[2] = cur7[2] = cur10[2] = cur13[2] = cur16[2] = cur19[2] = cur22[2] = cur25[2] = D1
#                 cur2[2] = cur5[2] = cur8[2] = cur11[2] = cur14[2] = cur17[2] = cur20[2] = cur23[2] = cur26[2] = D1 + 1
#                 cur3[2] = cur6[2] = cur9[2] = cur12[2] = cur15[2] = cur18[2] = cur21[2] = cur24[2] = cur27[2] = D1 + 2
#             if cur3[2] >= D2:
#                 cur1[2] = cur4[2] = cur7[2] = cur10[2] = cur13[2] = cur16[2] = cur19[2] = cur22[2] = cur25[2] = D2 - 2
#                 cur2[2] = cur5[2] = cur8[2] = cur11[2] = cur14[2] = cur17[2] = cur20[2] = cur23[2] = cur26[2] = D2 - 1
#                 cur3[2] = cur6[2] = cur9[2] = cur12[2] = cur15[2] = cur18[2] = cur21[2] = cur24[2] = cur27[2] = D2
#
#             xyz.extend((cur1[:], cur2[:], cur3[:], cur4[:], cur5[:], cur6[:], cur7[:], cur8[:], cur9[:],
#                         cur10[:], cur11[:], cur12[:], cur13[:], cur14[:], cur15[:], cur16[:], cur17[:], cur18[:],
#                         cur19[:], cur20[:], cur21[:], cur22[:], cur23[:], cur24[:], cur25[:], cur26[:], cur27[:]))
#
#         return xyz


