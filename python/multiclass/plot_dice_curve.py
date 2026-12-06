import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import re

# ===================== 核心配置（可根据需求修改） =====================
# CSV文件路径（替换为你的实际路径）
# csv_path = './VNet_Dice曲线.csv'
csv_path = './GMJINet_Dice曲线_测试集.csv'
# 图片保存路径（支持png/jpg/pdf，建议png，dpi=600保证高清）
# save_path = './VNet-Dice_Curve_Plot.png'
save_path = './GMJINet-Dice_Curve_Plot_test.png'
# 绘图标题（可选）
plot_title = 'Dice Coefficient Curve on Testing Set'
# 坐标轴标签
x_label = 'Epochs'
y_label = 'Dice'
# 曲线配色（区分度高，符合学术配色）
colors = ['red', 'blue', (50/255, 255/255, 50/255)]
# 曲线标记（增强辨识度）
markers = ['o', 's', '^']
# 曲线标签
labels = ['Inverted Density Mask', 'Inverted Magnetization Mask', 'Inverted Consistent Source']
# 新增：指定计算均值的起始epoch（比如从20epoch开始计算）
start_epoch_for_mean = 20  # 可修改为任意你需要的起始epoch


# ===================== 绘图主逻辑 =====================
def plot_dice_curve():
    # 1. 读取CSV文件（处理可能的空行/异常值）
    try:
        df = pd.read_csv(csv_path)
        # 检查必要列是否存在
        required_cols = ['epoch', 'GRAV DICE', 'MAG DICE', 'HOMO DICE']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"CSV文件缺少必要列：{col}")

        def extract_tensor_value(tensor_str):
            """
            从 tensor(0.7332, device='cuda:0') 格式字符串中提取浮点数
            """
            # 正则匹配数字（整数/小数，正负都支持）
            match = re.search(r'tensor\(([-+]?\d*\.\d+|\d+)', str(tensor_str))
            if match:
                return float(match.group(1))
            else:
                return None

        df['GRAV DICE'] = df['GRAV DICE'].apply(extract_tensor_value)
        df['MAG DICE'] = df['MAG DICE'].apply(extract_tensor_value)
        df['HOMO DICE'] = df['HOMO DICE'].apply(extract_tensor_value)
        # 去除空值/异常值
        df = df.dropna(subset=required_cols)
        df = df[df['GRAV DICE'].between(0, 1)]  # Dice值必须在0-1之间
        df = df[df['MAG DICE'].between(0, 1)]
        df = df[df['HOMO DICE'].between(0, 1)]
        print(f"成功读取CSV，共{len(df)}个Epoch的数据")

        # ===================== 新增：计算指定epoch后的DICE均值 =====================
        # 筛选出起始epoch之后的数据
        df_filtered = df[df['epoch'] >= start_epoch_for_mean]
        if len(df_filtered) == 0:
            print(f"警告：指定的起始epoch {start_epoch_for_mean} 超过数据最大epoch {df['epoch'].max()}，无法计算均值！")
        else:
            # 计算三条曲线的均值（保留4位小数）
            grav_mean = round(df_filtered['GRAV DICE'].mean(), 4)
            mag_mean = round(df_filtered['MAG DICE'].mean(), 4)
            homo_mean = round(df_filtered['HOMO DICE'].mean(), 4)
            # 打印均值结果
            print(f"\n===== Epoch {start_epoch_for_mean} 之后的DICE均值 =====")
            print(f"{labels[0]} 均值: {grav_mean:.4f}")
            print(f"{labels[1]} 均值: {mag_mean:.4f}")
            print(f"{labels[2]} 均值: {homo_mean:.4f}")
            mean_results = {
                'grav': grav_mean,
                'mag': mag_mean,
                'homo': homo_mean
            }
        # ==========================================================================

    except FileNotFoundError:
        print(f"错误：未找到CSV文件，请检查路径：{csv_path}")
        return
    except Exception as e:
        print(f"读取CSV失败：{str(e)}")
        return

    # 2. 提取数据
    epochs = df['epoch'].values
    grav_dice = df['GRAV DICE'].values
    mag_dice = df['MAG DICE'].values
    homo_dice = df['HOMO DICE'].values

    # 3. 设置绘图样式（符合学术要求）
    plt.rcParams['font.family'] = 'Times New Roman'  # 时代新罗马字体
    plt.rcParams['font.size'] = 20  # 基础字号
    plt.rcParams['axes.linewidth'] = 1.2  # 坐标轴线条宽度
    plt.figure(figsize=(8, 7))  # 绘图尺寸（宽×高）

    # 4. 绘制三条曲线
    plt.plot(epochs, grav_dice, color=colors[0], marker=markers[0],
             markersize=6, linewidth=2, label=labels[0], alpha=0.9)
    plt.plot(epochs, mag_dice, color=colors[1], marker=markers[1],
             markersize=6, linewidth=2, label=labels[1], alpha=0.9)
    plt.plot(epochs, homo_dice, color=colors[2], marker=markers[2],
             markersize=6, linewidth=2, label=labels[2], alpha=0.9)

    # ===================== 新增：在图上标注均值（可选，可注释掉） =====================
    if len(df_filtered) > 0:
        # 直接使用完整标签名，或手动指定更清晰的名称
        annotation_text = (
            f"           Mean Dice (Epoch ≥ {start_epoch_for_mean})\n"
            f"Inverted Density Mask: {grav_mean:.4f}\n"
            f"Inverted Magnetization Mask: {mag_mean:.4f}\n"
            f"Inverted Consistent Source: {homo_mean:.4f}"
        )
        # 调整位置到右上角，避免遮挡曲线
        plt.text(
            x=epochs.max() * 0.29,  # 横坐标65%，更靠左一点
            y=0.6,  # 纵坐标0.92，更靠上
            s=annotation_text,
            fontsize=20,
            fontweight='normal',  # 改为normal，避免太粗
            bbox=dict(boxstyle="round,pad=0.4", facecolor='white', edgecolor='gray', alpha=0.9),  # 加边框更清晰
            verticalalignment='top',
            horizontalalignment='left'
        )
    # ==========================================================================

    # 5. 美化图表
    plt.xlabel(x_label, fontsize=20, fontweight='bold')  # X轴标签
    plt.ylabel(y_label, fontsize=20, fontweight='bold')  # Y轴标签
    plt.title(plot_title, fontsize=20, fontweight='bold', pad=20)  # 标题
    plt.xlim(epochs.min(), epochs.max())  # X轴范围（适配实际Epoch）
    plt.ylim(0, 1.0)  # Y轴范围（Dice值0-1）
    plt.grid(True, alpha=0.3, linestyle='--', linewidth=1)  # 网格线
    plt.legend(loc='lower right', fontsize=20, framealpha=0.9)  # 图例
    # plt.tight_layout()  # 自适应布局（避免标签被截断）

    # 6. 保存图片（高清）
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    print(f"\n图片已保存至：{save_path}")

    # 7. 显示图片（可选）
    plt.show()


# ===================== 执行绘图 =====================
if __name__ == '__main__':
    plot_dice_curve()