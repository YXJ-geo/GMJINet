import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

pad = 3
nx = 56
ny = 64
nz = 24
nlavalue = 'sigmoid'

class Reshape(nn.Module):
    def __init__(self, *args):
        super(Reshape, self).__init__()
        self.shape = args

    def forward(self, x):
        return x.view((x.size(0),) + self.shape)


def passthrough(x, **kwargs):
    return x


def ELUCons(elu, nchan):
    if elu:
        return nn.ELU(inplace=True)
    else:
        return nn.PReLU(nchan)


class ELUConv(nn.Module):
    def __init__(self, inChans, outChans, elu):
        super(ELUConv, self).__init__()
        self.activate = ELUCons(elu, outChans)
        self.conv = nn.Conv3d(inChans, outChans, kernel_size=3, padding=1)
        # self.bn1 = ContBatchNorm3d(outChans)
        self.bn = nn.BatchNorm3d(outChans)

    def forward(self, x):
        out = self.activate(self.bn(self.conv(x)))
        return out

# (32*8*16*16)
# _make_nConv(32, 2, elu)
# 2个LUConv(32, elu)层
# 通过第一层 = (32*8*16*16)
# 通过第二层 = (32*8*16*16)


def convs(inChans, outChans, num_convs, elu):
    layers = []
    for _ in range(num_convs):
        layers.append(ELUConv(inChans, outChans, elu))
    return nn.Sequential(*layers)

class InputTransition(nn.Module):
    def __init__(self, inChans, outChans, elu, pad):
        super(InputTransition, self).__init__()
        self.conv0 = nn.Conv2d(1, nz, kernel_size=3, stride=1, padding=1)
        # self.conv1 = nn.Conv2d(1, outChans, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv3d(1, outChans//inChans, kernel_size=3, stride=1, padding=1)
        # channel维一定在前？？？
        self.reshape = Reshape(1, nz, ny, nx)
        self.activate = ELUCons(elu, outChans)
        self.bn_2d = nn.BatchNorm2d(nz)
        self.bn_3d = nn.BatchNorm3d(outChans//inChans)

    # # 输入为：512,1,48,64
    def forward(self, x1, x2):
        # print(x1.shape)
        # nn.init.constant_(self.conv0.weight.data, 1)
        # 对x1补边，卷积提取浅层特征，拼接增加纵向维度
        x1 = self.reshape(self.activate(self.bn_2d(self.conv0(x1)))) # 512,1,32,48,64 !!!!
        # print(x1.shape)
        x1 = x1.permute(0, 1, 4, 3, 2)  # 512,1,64,48,32 !!!!
        # print(x1.shape)
        x1_skip = x1
        x1 = self.bn_3d(self.conv2(x1))  # 512,8,64,48,32
        x1_skip = torch.cat((x1_skip, x1_skip, x1_skip, x1_skip,
                             x1_skip, x1_skip, x1_skip, x1_skip), dim=1)  # 512,8,64,48,32
        # 对特征x2修改长宽，拼接增加纵向维度,卷积提取浅层特征
        x2 = self.reshape(self.activate(self.bn_2d(self.conv0(x2))))
        x2 = x2.permute(0, 1, 4, 3, 2)  # 512,1,64,48,32 !!!!
        x2_skip = x2
        x2 = self.bn_3d(self.conv2(x2))  # 512,8,64,48,32
        x2_skip = torch.cat((x2_skip, x2_skip, x2_skip, x2_skip,
                             x2_skip, x2_skip, x2_skip, x2_skip), dim=1)  # 512,8,64,48,32

        # 将特征x1,特征x2拼接为特征out，chans=outChans；将out1_skip,out2_skip拼接为out_skip，chans=outChans
        out_skip = torch.cat((x1_skip, x2_skip), dim=1)  # 512,16,64,48,32
        out = torch.cat((x1, x2), dim=1)  # 512,16,64,48,32

        # eliment-wise，对应元素相加（3d卷积后16通道特征图 + 未3d卷积对应16通道数据）
        out = self.activate(torch.add(out, out_skip)) # 512,16,64,48,32
        return out


class OutputTransition(nn.Module):
    def __init__(self, inChans, outChans, elu, nla):
        super(OutputTransition, self).__init__()
        self.conv0 = nn.Conv3d(inChans, outChans, kernel_size=3, stride=1, padding=1)
        self.conv1 = nn.Conv3d(outChans, outChans, kernel_size=1, stride=1, padding=0)
        self.activate = ELUCons(elu, outChans)
        self.bn = nn.BatchNorm3d(outChans)

        # 支持多种非线性激活函数
        if nla == "softmax":
            self.activation = lambda x: F.softmax(x, dim=1)
        elif nla == "sigmoid":
            self.activation = nn.Sigmoid()
        elif nla == "none":
            self.activation = passthrough
        elif nla == "relu":
            self.activation = nn.ReLU()
        else:
            raise ValueError(f"不支持的非线性激活类型: {nla}")

        self.output = nn.Sequential(Reshape(outChans, nx, ny, nz))

    def forward(self, x_in):
        out = self.activate(self.bn(self.conv0(x_in)))
        out = self.conv1(out)
        out = self.activation(out)
        out = self.output(out)
        return out


class Down_Sampling(nn.Module):
    def __init__(self, inChans, outChans, num_convs, elu, dropout=False):
        super(Down_Sampling, self).__init__()
        self.down_conv = nn.Conv3d(inChans, outChans, kernel_size=2, stride=2)
        self.bn = nn.BatchNorm3d(outChans)
        self.do = nn.Dropout3d() if dropout else passthrough
        self.activate = ELUCons(elu, outChans)
        self.convs = convs(outChans, outChans, num_convs, elu)

    def forward(self, x_in):
        x_in = self.activate(self.bn(self.down_conv(x_in)))
        x_skip = self.do(x_in)
        out = self.convs(x_in)
        out = self.activate(torch.add(out, x_skip))
        return out


class Up_Sampling(nn.Module):
    def __init__(self, inChans, outChans, num_convs, elu, dropout=False):
        super(Up_Sampling, self).__init__()
        self.up_conv = nn.ConvTranspose3d(inChans, outChans // 2, kernel_size=2, stride=2)
        self.bn_in = nn.BatchNorm3d(outChans // 2)
        self.do = nn.Dropout3d() if dropout else passthrough
        self.activate0 = ELUCons(elu, outChans // 2)
        self.activate1 = ELUCons(elu, outChans)
        self.convs = convs(outChans, outChans, num_convs, elu)
        self.outChans = outChans

    def forward(self, x_in, x_skipcat):
        x_in = self.do(x_in)
        x_skipcat = self.do(x_skipcat)
        x_in = self.activate0(self.bn_in(self.up_conv(x_in)))
        x_incat = torch.cat((x_in, x_skipcat), 1)
        out = self.convs(x_incat)
        out = self.activate1(torch.add(out, x_incat))
        return out


class MIMO_VNet(nn.Module):
    def __init__(self, elu=True, nla=nlavalue, num_classes_grav=5, num_classes_mag=5):
        super(MIMO_VNet, self).__init__()
        self.input16 = InputTransition(2, 16, elu, pad)
        self.downto8 = Down_Sampling(16, 32, 2, elu, dropout=False)
        self.downto4 = Down_Sampling(32, 64, 3, elu, dropout=False)
        self.downto2 = Down_Sampling(64, 128, 3, elu, dropout=False)
        self.upto4 = Up_Sampling(128, 128, 3, elu, dropout=False)
        self.upto8 = Up_Sampling(128, 64, 2, elu, dropout=False)
        self.upto16 = Up_Sampling(64, 32, 1, elu, dropout=False)

        # 为两个任务分别创建输出层，支持不同类别数
        self.output16_t1 = OutputTransition(32, num_classes_grav, elu, nla)
        self.output16_t2 = OutputTransition(32, num_classes_mag, elu, nla)

    def forward(self, x1, x2):
        out16 = self.input16(x1, x2)
        out8 = self.downto8(out16)
        out4 = self.downto4(out8)
        out2 = self.downto2(out4)
        out = self.upto4(out2, out4)
        out = self.upto8(out, out8)
        out = self.upto16(out, out16)

        # 分别输出两个任务的结果
        out1 = self.output16_t1(out)
        out2 = self.output16_t2(out)
        return out1, out2