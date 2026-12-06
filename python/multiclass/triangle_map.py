"""
重磁联合反演三参数（w2/w3/w4）灵敏度三元图绘制
- 三角形三边分别对应 w2、w3、w4，均为 log10 归一化到 [-1, 1] 的对数坐标轴
- 仅显示轴两端刻度 -1 / 1
- 关闭网格线
- 跳过空值，仅绘制有指标数值的点
- jet 色图，越红代表指标越好
- 共输出 5 张图，分别对应 5 个评价指标
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

# ============================================================
# 配置
# ============================================================
df = pd.read_csv("表格_20260713.csv")

PARAMS = ["w2", "w3", "w4"]
METRICS = ["dice homo", "dice grav", "dice mag", "ed grav", "ed mag"]

# 指标方向：True=越大越好，False=越小越好（统一映射为"越红越好"）
METRIC_DIRECTION = {
    "dice homo": True,
    "dice grav": True,
    "dice mag": True,
    "ed grav": False,
    "ed mag": False,
}
# 强制指标列为数值类型，非法值（如 '.'）自动转为 NaN
for col in METRICS:
    df[col] = pd.to_numeric(df[col], errors="coerce")
# 三元图三个顶点的笛卡尔坐标（等边三角形，边长=1）
TRI_HEIGHT = np.sqrt(3) / 2


# ============================================================
# 坐标变换工具
# ============================================================
def log10_to_norm11(values):
    """
    log10 变换 → 线性归一化到 [-1, 1]
    轴两端固定为 -1（对应参数最小值）和 1（对应参数最大值）
    """
    log_vals = np.log10(values)
    vmin, vmax = log_vals.min(), log_vals.max()
    # 映射到 [-1, 1]
    norm = 2 * (log_vals - vmin) / (vmax - vmin) - 1
    return norm


def norm11_to_barycentric(a_n, b_n, c_n):
    """
    将 [-1,1] 范围的三个归一化值转为重心坐标 [0,1]，确保 a+b+c=1
    先平移到 [0,1]，再做和为 1 的归一化
    """
    a = (a_n + 1) / 2
    b = (b_n + 1) / 2
    c = (c_n + 1) / 2
    total = a + b + c
    return a / total, b / total, c / total


def barycentric_to_cartesian(a, b, c):
    """
    重心坐标 → 笛卡尔坐标
    a: w2（底边方向，对边为顶边）
    b: w3（右边方向，对边为左边）
    c: w4（左边方向，对边为底边）
    a + b + c = 1
    """
    a, b, c = np.asarray(a), np.asarray(b), np.asarray(c)
    x = b + 0.5 * c
    y = TRI_HEIGHT * c
    return x, y


# ============================================================
# 预计算参数坐标
# ============================================================
param_norm = {}
for p in PARAMS:
    param_norm[p] = log10_to_norm11(df[p].values)

# 转为重心坐标再转笛卡尔坐标
a_n = param_norm["w2"]
b_n = param_norm["w3"]
c_n = param_norm["w4"]
a, b, c = norm11_to_barycentric(a_n, b_n, c_n)
px, py = barycentric_to_cartesian(a, b, c)


# ============================================================
# 绘图辅助：三角形边框 + 两端刻度 + 轴标题
# ============================================================
def draw_ternary_frame(ax):
    # 三个顶点：左下(w2), 右下(w3), 上(w4)
    v0 = np.array([0.0, 0.0])
    v1 = np.array([1.0, 0.0])
    v2 = np.array([0.5, TRI_HEIGHT])

    # 边框
    frame = np.vstack([v0, v1, v2, v0])
    ax.plot(frame[:, 0], frame[:, 1], "k-", linewidth=1.5, zorder=3)

    pad = 0.04

    # ---- 底边（w2）刻度：左端 -1，右端 1 ----
    ax.text(0, -pad, "-1", ha="center", va="top", fontsize=12)
    ax.text(1, -pad, "1", ha="center", va="top", fontsize=12)

    # ---- 右边（w3）刻度：下端 -1，上端 1 ----
    # 右边下端点 v1(1, 0)，上端点 v2(0.5, h)
    dx, dy = pad * 0.5, pad * TRI_HEIGHT
    ax.text(1 + dx, 0 + dy, "-1", ha="left", va="center", fontsize=12, rotation=-60)
    ax.text(0.5 + dx, TRI_HEIGHT + dy, "1", ha="left", va="center", fontsize=12, rotation=-60)

    # ---- 左边（w4）刻度：下端 -1，上端 1 ----
    ax.text(0 - dx, 0 + dy, "-1", ha="right", va="center", fontsize=12, rotation=60)
    ax.text(0.5 - dx, TRI_HEIGHT + dy, "1", ha="right", va="center", fontsize=12, rotation=60)

    # ---- 轴标题 ----
    ax.text(0.5, -0.08, "log$_{10}$w2", ha="center", fontsize=12)
    ax.text(0.8, TRI_HEIGHT / 2, "log$_{10}$w3", ha="center",
            fontsize=12, rotation=-60)
    ax.text(0.2, TRI_HEIGHT / 2, "log$_{10}$w4 ", ha="center",
            fontsize=12, rotation=60)


# ============================================================
# 单张图绘制
# ============================================================
def plot_ternary(metric_name, direction_positive=True):
    values = df[metric_name].values
    valid_mask = ~pd.isna(values)
    n_valid = valid_mask.sum()

    if n_valid == 0:
        print(f"[跳过] 指标 [{metric_name}] 无有效数据")
        return

    # 只取有效数据点
    valid_px = px[valid_mask]
    valid_py = py[valid_mask]
    valid_vals = values[valid_mask]

    # 颜色方向：越红 = 越好
    if direction_positive:
        color_vals = valid_vals
    else:
        color_vals = -valid_vals

    fig, ax = plt.subplots(figsize=(9, 8.5))
    draw_ternary_frame(ax)

    # 散点
    sc = ax.scatter(valid_px, valid_py, c=color_vals, cmap="jet",
                    s=80, edgecolors="black", linewidths=0.1, zorder=2.5)

    # Colorbar（每张图必画）
    sm = ScalarMappable(norm=Normalize(vmin=color_vals.min(), vmax=color_vals.max()),
                        cmap="jet")
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.02)
    cbar.ax.set_ylabel(metric_name, fontsize=11)
    cbar.ax.tick_params(labelsize=9)

    ax.set_title(f"{metric_name}", fontsize=14, pad=25)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-0.2, 1.22)
    ax.set_ylim(-0.15, TRI_HEIGHT + 0.18)

    safe_name = metric_name.replace(" ", "_")
    out_path = f"ternary_{safe_name}.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存: {out_path}  (有效点数: {n_valid})")


# ============================================================
# 批量生成
# ============================================================
if __name__ == "__main__":
    print("=" * 50)
    print("参数范围（原始值）:")
    for p in PARAMS:
        print(f"  {p}: {sorted(df[p].unique())}")
    print(f"\n参数总组合数: {len(df)}")
    print("坐标轴: log10 归一化至 [-1, 1]")
    print("=" * 50)

    for metric in METRICS:
        plot_ternary(metric, direction_positive=METRIC_DIRECTION[metric])

    print("\n全部完成！")