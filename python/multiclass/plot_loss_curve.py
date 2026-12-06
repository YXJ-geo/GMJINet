import pandas as pd
import matplotlib.pyplot as plt
import re

from fontTools.unicodedata import block

# -------------------------- 1. 配置参数（你只需要改这里）--------------------------
# excel_path = "MBIOVnet_变物性数据集_注意力.csv"
excel_path = "Model_MIMOVnet_变物性数据集_注意力.csv"  # 替换为你的Excel文件路径，如"./loss_data.xlsx"
sheet_name = "Sheet1"            # Excel工作表名，默认Sheet1

# -------------------------- 2. 读取Excel数据 --------------------------
try:
    df = pd.read_csv(excel_path, encoding='utf-8')
except UnicodeDecodeError:
    df = pd.read_csv(excel_path, encoding='gbk')  # 解决中文/特殊字符编码错误

# -------------------------- 3. 提取tensor字符串中的纯数值 --------------------------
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

# 处理训练损失、验证损失列
df['train_loss'] = df['tra_loss_joint'].apply(extract_tensor_value)
df['val_loss'] = df['val_loss_joint'].apply(extract_tensor_value)

# 提取epoch作为x轴
epoch = df['epoch'] + 1
train_loss = df['train_loss']
val_loss = df['val_loss']

# -------------------------- 4. 绘制损失曲线 --------------------------
# 设置中文字体，解决中文乱码（Windows/macOS通用）
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题
plt.rcParams['font.family'] = 'Times New Roman'  # 时代新罗马字体
plt.rcParams['font.size'] = 20  # 基础字号
plt.rcParams['axes.linewidth'] = 1.2  # 坐标轴线条宽度
# 创建画布
plt.figure(figsize=(8, 7), dpi=100)

# 绘制训练损失、验证损失曲线
plt.plot(epoch, train_loss, color='#1f77b4', linewidth=2, label='Training Loss', marker='o', markersize=3)
plt.plot(epoch, val_loss, color='#ff7f0e', linewidth=2, label='Validation Loss', marker='s', markersize=3)

# -------------------------- 5. 图表样式与标注 --------------------------
plt.title('Training & Validation Loss Curve', fontsize=20, pad=20)  # 图表标题
plt.xlabel('Epochs', fontsize=20, fontweight='bold')  # X轴标题
plt.ylabel('Loss', fontsize=20, fontweight='bold') # Y轴标题

plt.legend(loc='upper right', fontsize=20)  # 图例位置、大小
plt.grid(True, alpha=0.3, linestyle='--')   # 网格（半透明虚线）
# plt.tight_layout()  # 自动适配布局，防止标签被截断

# 保存图片（可选，保存为高清PNG）
plt.savefig('loss_curve_VNet.png', dpi=300, bbox_inches='tight')

# 显示图表
plt.show()