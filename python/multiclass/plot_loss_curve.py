import pandas as pd
import matplotlib.pyplot as plt
import re

from fontTools.unicodedata import block

excel_path = "model_mimovnet.csv"
sheet_name = "Sheet1"

try:
    df = pd.read_csv(excel_path, encoding='utf-8')
except UnicodeDecodeError:
    df = pd.read_csv(excel_path, encoding='gbk')

def extract_tensor_value(tensor_str):

    match = re.search(r'tensor\(([-+]?\d*\.\d+|\d+)', str(tensor_str))
    if match:
        return float(match.group(1))
    else:
        return None

df['train_loss'] = df['tra_loss_joint'].apply(extract_tensor_value)
df['val_loss'] = df['val_loss_joint'].apply(extract_tensor_value)

epoch = df['epoch'] + 1
train_loss = df['train_loss']
val_loss = df['val_loss']

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 20
plt.rcParams['axes.linewidth'] = 1.2

plt.figure(figsize=(8, 7), dpi=100)

plt.plot(epoch, train_loss, color='#1f77b4', linewidth=2, label='Training Loss', marker='o', markersize=3)
plt.plot(epoch, val_loss, color='#ff7f0e', linewidth=2, label='Validation Loss', marker='s', markersize=3)

plt.title('Training & Validation Loss Curve', fontsize=20, pad=20)
plt.xlabel('Epochs', fontsize=20, fontweight='bold')
plt.ylabel('Loss', fontsize=20, fontweight='bold')

plt.legend(loc='upper right', fontsize=20)
plt.grid(True, alpha=0.3, linestyle='--')

plt.savefig('loss_curve_VNet.png', dpi=300, bbox_inches='tight')

plt.show()
