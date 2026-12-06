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

def type1(path, nx, ny, nz, pad):
    L, W, H = np.indices((nx, ny, nz))
    l0 = np.random.randint(pad+1, nx-pad-8)
    w0 = np.random.randint(pad+1, ny-pad-8)
    h0 = np.random.randint(2, nz-8)
    l1 = l0 + 8
    w1 = w0 + 8

    h1 = h0 + 8
    model = (L < l1) & (L >= l0) & (W < w1) & (W >= w0) & (H < h1) & (H >= h0)
    Save_models(model, path)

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

def type4(path, nx, ny, nz, pad):
    L, W, H = np.indices((nx, ny, nz))

    lenth = 6
    lenth1 = 6
    deep = 3

    step = lenth / 2

    step2 = 2 * lenth

    axis = random.choice([-1, 1])
    if axis == 1:

        lower = np.random.randint(pad+1, nx-pad-5*lenth)
        upper = lower + lenth

        lower1 = np.random.randint(pad+1, ny-pad-lenth1)
        upper1 = lower1 + lenth1

        h0 = np.random.randint(2, nz-6*deep)
        h1 = h0 + deep

        model = (L < upper) & (L >= lower) & (W < upper1) & (W >= lower1) & (H < h1) & (H >= h0)
        model1 = (L < upper + step) & (L >= lower + step) & (W < upper1) & (W >= lower1) & (H < h1 + deep) & (
                    H >= h0 + deep)
        model2 = (L < upper + 2 * step) & (L >= lower + 2 * step) & (W < upper1) & (W >= lower1) & (
                    H < h1 + 2 * deep) & (H >= h0 + 2 * deep)

        model3 = (L < upper + 2 * step + step2) & (L >= lower + 2 * step + step2) & (W < upper1) & (W >= lower1) & (
                    H < h1 + 2 * deep) & (H >= h0 + 2 * deep)
        model4 = (L < upper + step + step2) & (L >= lower + step + step2) & (W < upper1) & (W >= lower1) & (
                    H < h1 + 3 * deep) & (H >= h0 + 3 * deep)
        model5 = (L < upper + step2) & (L >= lower + step2) & (W < upper1) & (W >= lower1) & (H < h1 + 4 * deep) & (
                    H >= h0 + 4 * deep)
        model6 = (L < upper - step + step2) & (L >= lower - step + step2) & (W < upper1) & (W >= lower1) & (
                    H < h1 + 5 * deep) & (H >= h0 + 5 * deep)

        model7 = (L < upper + 3 * step + step2) & (L >= lower + 3 * step + step2) & (W < upper1) & (W >= lower1) & (
                    H < h1 + deep) & (H >= h0 + deep)
        model8 = (L < upper + 4 * step + step2) & (L >= lower + 4 * step + step2) & (W < upper1) & (W >= lower1) & (
                    H < h1) & (H >= h0)
        model = model | model1 | model2 | model3 | model4 | model5 | model6 | model7 | model8

        Save_models(model, path)

    if axis == -1:

        lower = np.random.randint(pad+1, ny-pad-5*lenth1)
        upper = lower + lenth
        lower1 = np.random.randint(pad+1, nx-pad-lenth)
        upper1 = lower1 + lenth1
        h0 = np.random.randint(2, nz-6*deep)
        h1 = h0 + deep

        model = (W < upper) & (W >= lower) & (L < upper1) & (L >= lower1) & (H < h1) & (H >= h0)
        model1 = (W < upper + step) & (W >= lower + step) & (L < upper1) & (L >= lower1) & (H < h1 + deep) & (
                    H >= h0 + deep)
        model2 = (W < upper + 2 * step) & (W >= lower + 2 * step) & (L < upper1) & (L >= lower1) & (
                    H < h1 + 2 * deep) & (H >= h0 + 2 * deep)

        model3 = (W < upper + 2 * step + step2) & (W >= lower + 2 * step + step2) & (L < upper1) & (L >= lower1) & (
                    H < h1 + 2 * deep) & (H >= h0 + 2 * deep)
        model4 = (W < upper + step + step2) & (W >= lower + step + step2) & (L < upper1) & (L >= lower1) & (
                    H < h1 + 3 * deep) & (H >= h0 + 3 * deep)
        model5 = (W < upper + step2) & (W >= lower + step2) & (L < upper1) & (L >= lower1) & (H < h1 + 4 * deep) & (
                    H >= h0 + 4 * deep)
        model6 = (W < upper - step + step2) & (W >= lower - step + step2) & (L < upper1) & (L >= lower1) & (
                    H < h1 + 5 * deep) & (H >= h0 + 5 * deep)

        model7 = (W < upper + 3 * step + step2) & (W >= lower + 3 * step + step2) & (L < upper1) & (L >= lower1) & (
                    H < h1 + deep) & (H >= h0 + deep)
        model8 = (W < upper + 4 * step + step2) & (W >= lower + 4 * step + step2) & (L < upper1) & (L >= lower1) & (
                    H < h1) & (H >= h0)
        model = model | model1 | model2 | model3 | model4 | model5 | model6 | model7 | model8

        Save_models(model, path)

def type5(path, nx, ny, nz, pad):
    L, W, H = np.indices((nx, ny, nz))

    lenth = 4
    lenth1 = 8
    deep = 8

    step = 4

    step2 = 2*lenth

    axis = random.choice([-1, 1])
    if axis == 1:

        lower = np.random.randint(pad+1, nx-pad-lenth-step2)
        upper = lower + lenth
        lower1 = np.random.randint(pad+1, ny-pad-lenth1)
        upper1 = lower1 + lenth1
        h0 = np.random.randint(pad+1, nz-deep-step)
        h1 = h0 + deep

        model = (L < upper) & (L >= lower) & (W < upper1) & (W >= lower1) & (H < h1) & (H >= h0)

        model1 = (L < upper + step2) & (L >= lower + step2) & (W < upper1) & (W >= lower1) & (H < h1 + step) & (
                    H >= h0 + step)
        model = model | model1
        Save_models(model, path)
    if axis == -1:

        lower = np.random.randint(pad+1, ny-pad-lenth-step2)
        upper = lower + lenth
        lower1 = np.random.randint(pad+1, nx-pad-lenth1)
        upper1 = lower1 + lenth1
        h0 = np.random.randint(pad+1, nz-deep-step)
        h1 = h0 + deep

        model = (L < upper1) & (L >= lower1) & (W < upper) & (W >= lower) & (H < h1) & (H >= h0)

        model1 = (L < upper1) & (L >= lower1) & (W < upper + step2) & (W >= lower + step2) & (H < h1 + step) & (
                    H >= h0 + step)
        model = model | model1
        Save_models(model, path)

def type6(path, nx, ny, nz, pad):
    L, W, H = np.indices((nx, ny, nz))

    lenth = 6
    lenth1 = 6
    deep = 3

    step = lenth // 2

    step2 = 2 * lenth

    axis = random.choice([-1, 1])
    if axis == 1:
        lower = np.random.randint(pad+1, nx-pad-lenth-step2-lenth-2*step)
        upper = lower + lenth
        lower1 = np.random.randint(pad+1, ny-pad-lenth1)
        upper1 = lower1 + lenth1
        h0 = np.random.randint(2, nz-6*deep)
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
        h0 = np.random.randint(2, nz-6*deep)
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

def run_1(seeds_axis, seeds_stride, seeds_location, num_steps, nx, ny, nz, nsz, pad):

    xyz = []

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

    xyz = []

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

