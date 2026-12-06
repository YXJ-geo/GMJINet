import torch
import torch.nn as nn
import torch.nn.functional as F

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

        self.bn = nn.BatchNorm3d(outChans)

    def forward(self, x):
        out = self.activate(self.bn(self.conv(x)))
        return out

def convs(inChans, outChans, num_convs, elu):
    layers = []
    for _ in range(num_convs):
        layers.append(ELUConv(inChans, outChans, elu))
    return nn.Sequential(*layers)

class InputFusion(nn.Module):
    def __init__(self, inChans, outChans, elu, pad):
        super(InputFusion, self).__init__()
        self.conv0 = nn.Conv2d(1, nz, kernel_size=3, stride=1, padding=1)

        self.conv2 = nn.Conv3d(1, outChans//inChans, kernel_size=3, stride=1, padding=1)

        self.reshape = Reshape(1, nz, ny, nx)
        self.activate = ELUCons(elu, outChans)
        self.bn_2d = nn.BatchNorm2d(nz)
        self.bn_3d = nn.BatchNorm3d(outChans//inChans)

    def forward(self, x1, x2):

        x1 = self.reshape(self.activate(self.bn_2d(self.conv0(x1))))
        x1 = x1.permute(0, 1, 4, 3, 2)
        x1_skip = x1
        x1 = self.bn_3d(self.conv2(x1))
        x1_skip = torch.cat((x1_skip, x1_skip, x1_skip, x1_skip,
                             x1_skip, x1_skip, x1_skip, x1_skip), dim=1)

        x2 = self.reshape(self.activate(self.bn_2d(self.conv0(x2))))
        x2 = x2.permute(0, 1, 4, 3, 2)
        x2_skip = x2
        x2 = self.bn_3d(self.conv2(x2))
        x2_skip = torch.cat((x2_skip, x2_skip, x2_skip, x2_skip,
                             x2_skip, x2_skip, x2_skip, x2_skip), dim=1)

        out_skip = torch.cat((x1_skip, x2_skip), dim=1)
        out = torch.cat((x1, x2), dim=1)

        out = self.activate(torch.add(out, out_skip))
        return out

class InputTransition(nn.Module):
    def __init__(self, inChans, outChans, elu, pad):
        super(InputTransition, self).__init__()
        self.conv0 = nn.Conv2d(1, nz, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv3d(1, outChans, kernel_size=3, stride=1, padding=1)

        self.reshape = Reshape(1, nz, ny, nx)
        self.activate = ELUCons(elu, outChans)
        self.bn_2d = nn.BatchNorm2d(nz)
        self.bn_3d = nn.BatchNorm3d(outChans)

    def forward(self, x1):

        x1 = self.reshape(self.activate(self.bn_2d(self.conv0(x1))))
        x1 = x1.permute(0, 1, 4, 3, 2)
        x1_skip = x1
        x1 = self.bn_3d(self.conv2(x1))
        x1_skip = torch.cat((x1_skip, x1_skip, x1_skip, x1_skip,
                             x1_skip, x1_skip, x1_skip, x1_skip,x1_skip,
                             x1_skip, x1_skip, x1_skip,x1_skip, x1_skip,
                             x1_skip, x1_skip), dim=1)
        out_skip = x1_skip
        out = x1

        out = self.activate(torch.add(out, out_skip))
        return out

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

    def forward(self, x_in):

        out = self.activate(self.bn(self.conv0(x_in)))
        out = self.conv1(out)

        out1 = out[:,0]
        out1 = self.sigmoid(out1)
        out1 = self.output(out1)

        out2 = out[:,1]
        out2 = self.sigmoid(out2)
        out2 = self.output(out2)
        return out1, out2

class OutputTransition(nn.Module):
    def __init__(self, inChans, outChans, elu, nla):
        super(OutputTransition, self).__init__()
        self.conv0 = nn.Conv3d(inChans, outChans, kernel_size=3, stride=1, padding=1)
        self.conv1 = nn.Conv3d(outChans, outChans, kernel_size=1, stride=1, padding=0)
        self.activate = ELUCons(elu, outChans)
        self.bn = nn.BatchNorm3d(outChans)
        if nla == "softmax":
            self.sigmoid = lambda x: F.softmax(x, dim=1)
        if nla == "sigmoid":
            self.sigmoid = nn.Sigmoid()
        if nla == "none":
            self.sigmoid = nn.Identity()
        if nla == "relu":
            self.sigmoid = nn.ReLU()
        self.output = nn.Sequential(Reshape(outChans, nx, ny, nz))

    def forward(self, x_in):
        out = self.activate(self.bn(self.conv0(x_in)))
        out = self.conv1(out)
        out = self.sigmoid(out)
        out = self.output(out)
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

        if dropout:
            self.do = nn.Dropout3d()
        else:
            self.do = passthrough
        self.activate0 = ELUCons(elu, outChans//2)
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

class DynamicDecouple(nn.Module):
    def __init__(self, inChans, outChans, elu):
        super(DynamicDecouple, self).__init__()

        self.activate = ELUCons(elu, outChans)
        self.bn = nn.BatchNorm3d(outChans)
        self.conv = nn.Conv3d(inChans, outChans, 1)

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

        x = self.activate(self.bn(self.conv(x)))
        m1 = self.mask_task1(x)
        m2 = self.mask_task2(x)

        feat1 = x * m1
        feat2 = x * m2
        return feat1, feat2

class PropertyShapeAttention(nn.Module):
    def __init__(self, in_chans, num_properties, dropout=0.1):
        super().__init__()
        self.num_properties = num_properties

        self.attention = nn.Sequential(
            nn.Conv3d(in_chans, num_properties, kernel_size=1),
            nn.BatchNorm3d(num_properties),
            nn.Sigmoid(),
            nn.Dropout3d(p=dropout)
        )

    def forward(self, x):

        attn_mask = self.attention(x)

        weighted_features = x.unsqueeze(1) * attn_mask.unsqueeze(2)

        out = torch.sum(weighted_features, dim=1)

        return out

class Task1Encoder(nn.Module):
    def __init__(self, elu=True):
        super(Task1Encoder, self).__init__()

        self.input_transition = InputTransition(1, 16, elu, pad)

        self.downto16 = Down_Conv(16, 32, 2, elu, dropout=False)
        self.downto8 = Down_Conv(32, 64, 3, elu, dropout=False)

    def forward(self, input1):
        out32_t1 = self.input_transition(input1)
        out16_t1 = self.downto16(out32_t1)
        out8_t1 = self.downto8(out16_t1)
        return out8_t1, out16_t1, out32_t1

class Task2Encoder(nn.Module):
    def __init__(self, elu=True):
        super(Task2Encoder, self).__init__()

        self.input_transition = InputTransition(1, 16, elu, pad)

        self.downto16 = Down_Conv(16, 32, 2, elu, dropout=False)
        self.downto8 = Down_Conv(32, 64, 3, elu, dropout=False)

    def forward(self, input2):
        out32_t2 = self.input_transition(input2)
        out16_t2 = self.downto16(out32_t2)
        out8_t2 = self.downto8(out16_t2)
        return out8_t2, out16_t2, out32_t2

class SharedEncoder(nn.Module):
    def __init__(self, elu=True):
        super(SharedEncoder, self).__init__()

        self.downto4 = Down_Conv(128, 128, 3, elu, dropout=False)
        self.decouple = DynamicDecouple(128, 128, elu)

    def forward(self, out8_t1, out8_t2):

        out8 = torch.cat([out8_t1, out8_t2], dim=1)

        out4 = self.downto4(out8)
        out4_t1, out4_t2  = self.decouple(out4)
        return out4_t1, out4_t2

class Task1Decoder(nn.Module):
    def __init__(self, elu=True, nla=nlavalue, num_classes=5):
        super(Task1Decoder, self).__init__()

        self.upto8 = Up_Conv(128, 128, 3, elu, dropout=False)
        self.upto16 = Up_Conv(128, 64, 2, elu, dropout=False)
        self.upto32 = Up_Conv(64, 32, 1, elu, dropout=False)
        self.prop_shape_attn = PropertyShapeAttention(in_chans=32, num_properties=num_classes)

        self.output32 = OutputTransition(32, num_classes, elu, nla)

    def forward(self, out4_t1, out8_t1, out16_t1, out32_t1):
        out = self.upto8(out4_t1, out8_t1)
        out = self.upto16(out, out16_t1)
        out = self.upto32(out, out32_t1)

        out = nn.Dropout3d(p=0)(out)
        out = self.prop_shape_attn(out)
        out = self.output32(out)
        return out

class Task2Decoder(nn.Module):
    def __init__(self, elu=True, nla=nlavalue, num_classes=5):
        super(Task2Decoder, self).__init__()

        self.upto8 = Up_Conv(128, 128, 3, elu, dropout=False)
        self.upto16 = Up_Conv(128, 64, 2, elu, dropout=False)
        self.upto32 = Up_Conv(64, 32, 1, elu, dropout=False)
        self.prop_shape_attn = PropertyShapeAttention(in_chans=32, num_properties=num_classes)

        self.output32 = OutputTransition(32, num_classes, elu, nla)

    def forward(self, out4_t2, out8_t2, out16_t2, out32_t2):
        out = self.upto8(out4_t2, out8_t2)
        out = self.upto16(out, out16_t2)
        out = self.upto32(out, out32_t2)

        out = nn.Dropout3d(p=0)(out)
        out = self.prop_shape_attn(out)
        out = self.output32(out)
        return out

class MBIOVnet(nn.Module):
    def __init__(self, elu=True, nla="softmax",num_classes_grav=5, num_classes_mag=5):
        super(MBIOVnet, self).__init__()
        self.task1encoder = Task1Encoder()
        self.task2encoder = Task2Encoder()
        self.shared_encoder = SharedEncoder()
        self.task1decoder = Task1Decoder(elu=elu, nla=nla, num_classes=num_classes_grav)
        self.task2decoder = Task2Decoder(elu=elu, nla=nla, num_classes=num_classes_mag)

    def forward(self, input1, input2):

        out8_t1, out16_t1, out32_t1 = self.task1encoder(input1)
        out8_t2, out16_t2, out32_t2 = self.task2encoder(input2)

        out4_t1, out4_t2 = self.shared_encoder(out8_t1, out8_t2)

        output1 = self.task1decoder(out4_t1, out8_t1, out16_t1, out32_t1)
        output2 = self.task2decoder(out4_t2, out8_t2, out16_t2, out32_t2)
        return output1, output2

