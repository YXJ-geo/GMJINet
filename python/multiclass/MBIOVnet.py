import torch
import torch.nn as nn
import torch.nn.functional as F

#
# 多分支输入输出Vnet（Multiple Branches Input&Output Vnet）
#


pad = 3
nx = 56
ny = 64
nz = 24
nlavalue="none"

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
        return nn.ELU(inplace=False)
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

class InputFusion(nn.Module):
    def __init__(self, inChans, outChans, elu, pad):
        super(InputFusion, self).__init__()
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
        # 对x1补边，卷积提取浅层特征，拼接增加纵向维度
        x1 = self.reshape(self.activate(self.bn_2d(self.conv0(x1)))) # 512,1,32,48,64 !!!!
        x1 = x1.permute(0, 1, 4, 3, 2)  # 512,1,64,48,32 !!!!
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


class InputTransition(nn.Module):
    def __init__(self, inChans, outChans, elu, pad):
        super(InputTransition, self).__init__()
        self.conv0 = nn.Conv2d(1, nz, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv3d(1, outChans, kernel_size=3, stride=1, padding=1)
        # channel维一定在前？？？
        self.reshape = Reshape(1, nz, ny, nx)
        self.activate = ELUCons(elu, outChans)
        self.bn_2d = nn.BatchNorm2d(nz)
        self.bn_3d = nn.BatchNorm3d(outChans)

    # # 输入为：512,1,48,64
    def forward(self, x1):
        # 对x1补边，卷积提取浅层特征，拼接增加纵向维度
        x1 = self.reshape(self.activate(self.bn_2d(self.conv0(x1)))) # 512,1,32,48,64 !!!!
        x1 = x1.permute(0, 1, 4, 3, 2)  # 512,1,64,48,32 !!!!
        x1_skip = x1
        x1 = self.bn_3d(self.conv2(x1))  # 512,16,64,48,32
        x1_skip = torch.cat((x1_skip, x1_skip, x1_skip, x1_skip,
                             x1_skip, x1_skip, x1_skip, x1_skip,x1_skip,
                             x1_skip, x1_skip, x1_skip,x1_skip, x1_skip,
                             x1_skip, x1_skip), dim=1)  # 512,16,64,48,32
        out_skip = x1_skip # 512,16,64,48,32
        out = x1  # 512,16,64,48,32
        # element-wise，对应元素相加（3d卷积后16通道特征图 + 未3d卷积对应16通道数据）
        out = self.activate(torch.add(out, out_skip)) # 512,16,64,48,32
        return out


# # 多任务学习2任务情况，outChans = 2，重磁模型分别作为网络输出
class Output(nn.Module):
    def __init__(self, inChans, outChans, elu, nll):
        super(Output, self).__init__()
        self.conv0 = nn.Conv3d(inChans, outChans, kernel_size=3, stride=1, padding=1)
        self.conv1 = nn.Conv3d(outChans, outChans, kernel_size=1, stride=1, padding=0)
        self.activate = ELUCons(elu, 1)
        self.bn = nn.BatchNorm3d(outChans)
        if nll:
            self.sigmoid = F.log_softmax
        else:
            self.sigmoid = nn.Sigmoid()
        self.output = nn.Sequential(Reshape(1, nx, ny, nz))
    # x_in: 512,32,64,48,32
    def forward(self, x_in):

        out = self.activate(self.bn(self.conv0(x_in))) # 512,2,64,48,32
        out = self.conv1(out) # 512,2,64,48,32

        out1 = out[:,0]  # 512,64,48,32 !!!!!
        out1 = self.sigmoid(out1)
        out1 = self.output(out1)  # 512,1,64,48,32

        out2 = out[:,1]  # 512,64,48,32
        out2 = self.sigmoid(out2)
        out2 = self.output(out2)  # 512,1,64,48,32
        return out1, out2

class OutputTransition(nn.Module):
    def __init__(self, inChans, outChans, elu, nla):
        super(OutputTransition, self).__init__()
        self.conv0 = nn.Conv3d(inChans, outChans, kernel_size=3, stride=1, padding=1)
        self.conv1 = nn.Conv3d(outChans, outChans, kernel_size=1, stride=1, padding=0)
        self.activate = ELUCons(elu, outChans)
        self.bn = nn.BatchNorm3d(outChans)
        if nla == "softmax":
            self.sigmoid = lambda x: F.softmax(x, dim=1)  # 仅新增dim=1
        if nla == "sigmoid":
            self.sigmoid = nn.Sigmoid()
        if nla == "none":
            self.sigmoid = nn.Identity()
        if nla == "relu":
            self.sigmoid = nn.ReLU()
        self.output = nn.Sequential(Reshape(outChans, nx, ny, nz))
    # x_in: 512,32,64,48,32
    def forward(self, x_in):
        out = self.activate(self.bn(self.conv0(x_in))) # 512,2,64,48,32
        out = self.conv1(out) # 512,2,64,48,32
        out = self.sigmoid(out)
        out = self.output(out)  # 512,1,64,48,32
        return out


class Down_Conv(nn.Module):
    def __init__(self, inChans, outChans, num_convs, elu, dropout=False):
        super(Down_Conv, self).__init__()
        self.down_conv = nn.Conv3d(inChans, outChans, kernel_size=2, stride=2)
        self.bn = nn.BatchNorm3d(outChans)
        if dropout:
            self.do = nn.Dropout3d()
        else:
            self.do = passthrough
        self.activate = ELUCons(elu, outChans)
        self.convs = convs(outChans, outChans, num_convs, elu)

    def forward(self, x_in):
        x_in = self.activate(self.bn(self.down_conv(x_in)))
        x_skip = self.do(x_in)
        out = self.convs(x_in)
        out = self.activate(torch.add(out, x_skip))
        return out


class Up_Conv(nn.Module):
    def __init__(self, inChans, outChans, num_convs, elu, dropout=False):
        super(Up_Conv, self).__init__()
        self.up_conv = nn.ConvTranspose3d(inChans, outChans//2, kernel_size=2, stride=2)
        self.bn_in = nn.BatchNorm3d(outChans//2)
        # self.bn_skip = nn.BatchNorm3d(outChans)
        if dropout:
            self.do = nn.Dropout3d()
        else:
            self.do = passthrough
        self.activate0 = ELUCons(elu, outChans//2)
        self.activate1 = ELUCons(elu, outChans)
        # self.conv0 = nn.Conv3d(inChans, outChans, kernel_size=1, stride=1, padding=0)
        # self.conv01 = nn.Conv3d(inChans, outChans, kernel_size=1, stride=1, padding=0)
        self.convs = convs(outChans, outChans, num_convs, elu)
        self.outChans = outChans

    def forward(self, x_in, x_skipcat):
        # nn.init.constant_(self.conv01.weight.data, 1)
        x_in = self.do(x_in)
        x_skipcat = self.do(x_skipcat)
        x_in = self.activate0(self.bn_in(self.up_conv(x_in)))
        # x_skip = self.activate(self.bn_skip(self.conv0(x_in)))
        x_incat = torch.cat((x_in, x_skipcat), 1)
        # x_incat = self.activate(self.bn_skip(self.conv01(x_incat)))
        # out = self.activate(self.bn(self.conv0(x_incat)))
        out = self.convs(x_incat)
        out = self.activate1(torch.add(out, x_incat))
        return out

# 动态特征解耦
class DynamicDecouple(nn.Module):
    def __init__(self, inChans, outChans, elu):
        super(DynamicDecouple, self).__init__()
        # 通道降维卷积
        self.activate = ELUCons(elu, outChans)
        self.bn = nn.BatchNorm3d(outChans)
        self.conv = nn.Conv3d(inChans, outChans, 1)
        # 通道注意力生成任务掩码
        self.mask_task1 = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(outChans, outChans, 1),
            nn.Sigmoid()
        )
        self.mask_task2 = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(outChans, outChans, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        # 通道降维
        x = self.activate(self.bn(self.conv(x)))
        m1 = self.mask_task1(x)
        m2 = self.mask_task2(x)
        # m1 = torch.ones_like(x)
        # m2 = torch.ones_like(x)
        feat1 = x * m1
        feat2 = x * m2
        return feat1, feat2

# 注意力模块
class PropertyShapeAttention(nn.Module):
    def __init__(self, in_chans, num_properties, dropout=0.1):
        super().__init__()
        self.num_properties = num_properties
        # 为每个物性通道生成独立的“形态注意力掩码”
        self.attention = nn.Sequential(
            nn.Conv3d(in_chans, num_properties, kernel_size=1),  # 1x1卷积，输出 num_properties 个掩码
            nn.BatchNorm3d(num_properties),
            nn.Sigmoid(),  # 输出0-1之间的3D空间掩码
            nn.Dropout3d(p=dropout)
        )

    def forward(self, x):
        # x: 解码器输出的融合特征, shape=(B, in_chans, nx, ny, nz)
        # 1. 生成注意力掩码
        # attn_mask shape: (B, num_properties, nx, ny, nz)
        attn_mask = self.attention(x)
        # 2. 使用掩码对输入特征进行加权
        #    - x.unsqueeze(1): (B, 1, in_chans, nx, ny, nz)
        #    - attn_mask.unsqueeze(2): (B, num_properties, 1, nx, ny, nz)
        #    - 两者相乘: (B, num_properties, in_chans, nx, ny, nz)
        #      这一步相当于为每个物性通道，都生成了一个被其空间掩码加权后的独立特征图。
        weighted_features = x.unsqueeze(1) * attn_mask.unsqueeze(2)
        # 3. 在物性维度上求和，得到融合了所有物性注意力的最终特征
        #    sum over dim=1 (num_properties dimension)
        #    out shape: (B, in_chans, nx, ny, nz)
        out = torch.sum(weighted_features, dim=1)

        return out

# ___________Task Specific Encoder Branch___________
class Task1Encoder(nn.Module):
    def __init__(self, elu=True):
        super(Task1Encoder, self).__init__()
        # Input1 Transition
        self.input_transition = InputTransition(1, 16, elu, pad)
        # Task1 Encoder
        self.downto16 = Down_Conv(16, 32, 2, elu, dropout=False)  # inchan数为16，conv3d数量为2   outchan数为inchan数的两倍
        self.downto8 = Down_Conv(32, 64, 3, elu, dropout=False)  # inchan数为32，conv3d数量为3


    def forward(self, input1):
        out32_t1 = self.input_transition(input1)
        out16_t1 = self.downto16(out32_t1)
        out8_t1 = self.downto8(out16_t1)
        return out8_t1, out16_t1, out32_t1


class Task2Encoder(nn.Module):
    def __init__(self, elu=True):
        super(Task2Encoder, self).__init__()
        # Input2 Transition
        self.input_transition = InputTransition(1, 16, elu, pad)
        # Task2 Encoder
        self.downto16 = Down_Conv(16, 32, 2, elu, dropout=False)  # inchan数为16，conv3d数量为2   outchan数为inchan数的两倍
        self.downto8 = Down_Conv(32, 64, 3, elu, dropout=False)  # inchan数为32，conv3d数量为3


    def forward(self, input2):
        out32_t2 = self.input_transition(input2)
        out16_t2 = self.downto16(out32_t2)
        out8_t2 = self.downto8(out16_t2)
        return out8_t2, out16_t2, out32_t2


# ___________Shared Encoder___________
class SharedEncoder(nn.Module):
    def __init__(self, elu=True):
        super(SharedEncoder, self).__init__()
        # Shared Encoder
        self.downto4 = Down_Conv(128, 128, 3, elu, dropout=False)  # inchan数为64，conv3d数量为3
        self.decouple = DynamicDecouple(128, 128, elu)


    def forward(self, out8_t1, out8_t2):
        # Multiple Input Fusion
        out8 = torch.cat([out8_t1, out8_t2], dim=1)
        # out8 = out8_t1 + out8_t2
        # Shared Encoder
        out4 = self.downto4(out8)
        out4_t1, out4_t2  = self.decouple(out4) # Chanel=64
        return out4_t1, out4_t2


# ___________Task Specific Decoder Branch___________
class Task1Decoder(nn.Module):
    def __init__(self, elu=True, nla=nlavalue, num_classes=5):
        super(Task1Decoder, self).__init__()
        # Task1 Decoder
        self.upto8 = Up_Conv(128, 128, 3, elu, dropout=False)
        self.upto16 = Up_Conv(128, 64, 2, elu, dropout=False)
        self.upto32 = Up_Conv(64, 32, 1, elu, dropout=False)
        self.prop_shape_attn = PropertyShapeAttention(in_chans=32, num_properties=num_classes)
        # Output1
        self.output32 = OutputTransition(32, num_classes, elu, nla)

    def forward(self, out4_t1, out8_t1, out16_t1, out32_t1):
        out = self.upto8(out4_t1, out8_t1)
        out = self.upto16(out, out16_t1)
        out = self.upto32(out, out32_t1)
        # out = nn.Dropout3d(p=0.2)(out)
        out = nn.Dropout3d(p=0)(out) # 微调的时候
        out = self.prop_shape_attn(out)
        out = self.output32(out)
        return out


class Task2Decoder(nn.Module):
    def __init__(self, elu=True, nla=nlavalue, num_classes=5):
        super(Task2Decoder, self).__init__()
        # Task2 Decoder
        self.upto8 = Up_Conv(128, 128, 3, elu, dropout=False)
        self.upto16 = Up_Conv(128, 64, 2, elu, dropout=False)
        self.upto32 = Up_Conv(64, 32, 1, elu, dropout=False)
        self.prop_shape_attn = PropertyShapeAttention(in_chans=32, num_properties=num_classes)
        # Output2
        self.output32 = OutputTransition(32, num_classes, elu, nla)

    def forward(self, out4_t2, out8_t2, out16_t2, out32_t2):
        out = self.upto8(out4_t2, out8_t2)
        out = self.upto16(out, out16_t2)
        out = self.upto32(out, out32_t2)
        # out = nn.Dropout3d(p=0.2)(out)
        out = nn.Dropout3d(p=0)(out) # 微调的时候
        out = self.prop_shape_attn(out)
        out = self.output32(out)
        return out

# MBIOVnet
class MBIOVnet(nn.Module):
    def __init__(self, elu=True, nla="softmax",num_classes_grav=5, num_classes_mag=5):
        super(MBIOVnet, self).__init__()
        self.task1encoder = Task1Encoder()
        self.task2encoder = Task2Encoder()
        self.shared_encoder = SharedEncoder()
        self.task1decoder = Task1Decoder(elu=elu, nla=nla, num_classes=num_classes_grav)
        self.task2decoder = Task2Decoder(elu=elu, nla=nla, num_classes=num_classes_mag)

    def forward(self, input1, input2):
        # Task Encoders
        out8_t1, out16_t1, out32_t1 = self.task1encoder(input1)
        out8_t2, out16_t2, out32_t2 = self.task2encoder(input2)
        # Shared Encoder
        out4_t1, out4_t2 = self.shared_encoder(out8_t1, out8_t2)
        # Task Decoders
        output1 = self.task1decoder(out4_t1, out8_t1, out16_t1, out32_t1)
        output2 = self.task2decoder(out4_t2, out8_t2, out16_t2, out32_t2)
        return output1, output2


