"""Single-task baselines for the BKAI comparison. All heads return logits."""
import math

import timm
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50

from src.models.edgepolyp_mtl import resize


def conv(cin, cout, kernel=3, dilation=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, padding=(kernel // 2) * dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Five decoder stages with nearest upsampling, skip concatenation and two 3x3 convolutions."""
    def __init__(self):
        super().__init__()
        self.encoder = timm.create_model("mobilenetv3_large_100", features_only=True)
        channels = self.encoder.feature_info.channels()[::-1]
        self.blocks = nn.ModuleList()
        cin = channels[0]
        for skip, cout in zip(channels[1:] + [0], (256, 128, 64, 32, 16)):
            self.blocks.append(nn.Sequential(conv(cin + skip, cout), conv(cout, cout)))
            cin = cout
        self.readout = nn.Conv2d(cin, 1, 1)

    def forward(self, image):
        levels = self.encoder(image)
        x = levels.pop()
        for block in self.blocks:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            if levels:
                x = torch.cat((x, levels.pop()), dim=1)
            x = block(x)
        return self.readout(x)


class DeepLab(nn.Module):
    """DeepLabV3+ with stride 16 atrous MobileNet, image pooling and stride 4 skip."""
    def __init__(self):
        super().__init__()
        self.encoder = timm.create_model("mobilenetv3_large_100", features_only=True, output_stride=16)
        channels = self.encoder.feature_info.channels()
        self.low = self.encoder.feature_info.reduction().index(4)
        high = channels[-1]
        self.aspp = nn.ModuleList([conv(high, 256, 1)] + [conv(high, 256, 3, d) for d in (6, 12, 18)])
        self.global_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), conv(high, 256, 1))
        self.merge = nn.Sequential(conv(1280, 256, 1), nn.Dropout(0.5))
        self.project = conv(channels[self.low], 48, 1)
        self.decoder = nn.Sequential(conv(304, 256), conv(256, 256), nn.Conv2d(256, 1, 1))

    def forward(self, image):
        features = self.encoder(image)
        low, high = self.project(features[self.low]), features[-1]
        branches = [layer(high) for layer in self.aspp]
        branches.append(resize(self.global_pool(high), high.shape[-2:]))
        x = resize(self.merge(torch.cat(branches, dim=1)), low.shape[-2:])
        return resize(self.decoder(torch.cat((x, low), dim=1)), image.shape[-2:])


# Independent implementation of EGE-UNet following JCruan519/EGE-UNet,
# models/egeunet.py (blob 493be223cd48b0f9d2ac6daeb099db307e8ad470).
# Use logits for numerical stability with BCEWithLogits.
def align(x, shape):
    return F.interpolate(x, size=shape, mode="bilinear", align_corners=True)


class ChannelNorm(nn.LayerNorm):
    def __init__(self, channels):
        super().__init__(channels, eps=1e-6)

    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def axis_filter(width, conv_type):
    return nn.Sequential(conv_type(width, width, 3, padding=1, groups=width),
                         nn.GELU(), conv_type(width, width, 1))


class GHPA(nn.Module):
    """Grouped multi-axis Hadamard product attention on XY, CH, CW and a local branch."""
    def __init__(self, cin, cout):
        super().__init__()
        c = cin // 4
        self.norm = ChannelNorm(cin)
        self.plane = nn.Parameter(torch.ones(1, c, 8, 8))
        self.height = nn.Parameter(torch.ones(1, c, 8))
        self.width = nn.Parameter(torch.ones(1, c, 8))
        self.xy = axis_filter(c, nn.Conv2d)
        self.ch = axis_filter(c, nn.Conv1d)
        self.cw = axis_filter(c, nn.Conv1d)
        self.local = nn.Sequential(nn.Conv2d(c, c, 1), nn.GELU(),
                                   nn.Conv2d(c, c, 3, padding=1, groups=c))
        self.mix = nn.Sequential(ChannelNorm(cin), nn.Conv2d(cin, cin, 3, padding=1, groups=cin),
                                 nn.GELU(), nn.Conv2d(cin, cout, 1))

    def forward(self, x):
        xy, ch, cw, local = self.norm(x).chunk(4, 1)
        h, w = x.shape[-2:]
        # Channel count is unchanged along ZX/ZY. Interpolate only the spatial
        # axis and broadcast across the other, avoiding redundant permutations.
        wh = self.ch(F.interpolate(self.height, size=h, mode="linear", align_corners=True))
        ww = self.cw(F.interpolate(self.width, size=w, mode="linear", align_corners=True))
        return self.mix(torch.cat((xy * self.xy(align(self.plane, (h, w))),
                                   ch * wh.unsqueeze(-1), cw * ww.unsqueeze(-2), self.local(local)), 1))


class AggregationBridge(nn.Module):
    """Fuse projected deeper context, skip and intermediate mask at four dilations."""
    def __init__(self, high, low):
        super().__init__()
        self.project = nn.Conv2d(high, low, 1)
        c = low // 2 + 1
        self.groups = nn.ModuleList(
            nn.Sequential(ChannelNorm(c), nn.Conv2d(c, c, 3, padding=d, dilation=d, groups=c))
            for d in (1, 2, 5, 7))
        self.fuse = nn.Sequential(ChannelNorm(4 * c), nn.Conv2d(4 * c, low, 1))

    def forward(self, deep, shallow, mask):
        projected = align(self.project(deep), shallow.shape[-2:])
        parts = [op(torch.cat((h, s, mask), 1))
                 for op, h, s in zip(self.groups, projected.chunk(4, 1), shallow.chunk(4, 1))]
        return self.fuse(torch.cat(parts, 1))


class EGEUNet(nn.Module):
    """Six widths 8/16/24/32/48/64, five group aggregation bridges, deep supervision."""
    def __init__(self):
        super().__init__()
        widths = (8, 16, 24, 32, 48, 64)
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        self.bridges = nn.ModuleList()
        self.masks = nn.ModuleList()
        for i, (cin, cout) in enumerate(zip((3,) + widths, widths[:-1])):
            op = nn.Conv2d(cin, cout, 3, padding=1) if i < 3 else GHPA(cin, cout)
            self.down.append(nn.Sequential(op, nn.GroupNorm(4, cout), nn.MaxPool2d(2), nn.GELU()))
        self.center = GHPA(48, 64)
        for i, (cin, cout) in enumerate(zip(widths[::-1], widths[-2::-1])):
            op = GHPA(cin, cout) if i < 3 else nn.Conv2d(cin, cout, 3, padding=1)
            self.up.append(nn.Sequential(op, nn.GroupNorm(4, cout)))
            self.bridges.append(AggregationBridge(cin, cout))
            self.masks.append(nn.Conv2d(cout, 1, 1))
        self.head = nn.Conv2d(8, 1, 1)
        for layer in self.modules():
            if isinstance(layer, (nn.Conv1d, nn.Conv2d)):
                fan = math.prod(layer.kernel_size) * layer.out_channels
                if isinstance(layer, nn.Conv2d):
                    fan //= layer.groups
                    nn.init.zeros_(layer.bias)
                nn.init.normal_(layer.weight, std=math.sqrt(2 / fan))

    def forward(self, x):
        shape = x.shape[-2:]
        skips, aux = [], []
        for down in self.down:
            x = down(x)
            skips.append(x)
        x = context = F.gelu(self.center(x))
        for i, (up, bridge, mask_head, skip) in enumerate(zip(self.up, self.bridges, self.masks, reversed(skips))):
            x = up(x)
            x = F.gelu(align(x, skip.shape[-2:]) if i else x)
            mask = mask_head(x)
            context = bridge(context, skip, mask)
            x = x + context
            if self.training:
                aux.append(align(mask, shape))
        result = align(self.head(x), shape)
        return (result, aux) if self.training else result


def make_model(name):
    if name == "B1_unet_mv3":
        return UNet()
    if name == "B2_deeplabv3plus_mv3":
        return DeepLab()
    if name == "B3_ege_unet":
        return EGEUNet()
    if name == "B4_cls_mv3":
        return timm.create_model("mobilenetv3_large_100", num_classes=1)
    if name == "B5_cls_resnet50":
        return resnet50(num_classes=1)
    raise ValueError(name)
