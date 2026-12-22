"""EdgePolyp-MTL: single-logit presence prediction and foreground segmentation."""
from copy import deepcopy

import timm
import torch
from torch import nn
from torch.nn import functional as F


class SharedEncoder(nn.Module):
    def __init__(self, backbone, pretrained):
        super().__init__()
        self.body = timm.create_model(backbone, pretrained=pretrained, features_only=True)
        strides = self.body.feature_info.reduction()
        if not {4, 8, 16, 32}.issubset(strides):
            raise ValueError(f"{backbone} needs feature strides 4, 8, 16 and 32. Got {strides}")
        self.indices = [strides.index(stride) for stride in (4, 8, 16, 32)]
        self.channels = [self.body.feature_info.channels()[i] for i in self.indices]

    def forward(self, image):
        features = self.body(image)
        return [features[i] for i in self.indices]


def pointwise(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


def separable(channels):
    return nn.Sequential(
        nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
        nn.BatchNorm2d(channels),
        nn.ReLU(inplace=True),
        pointwise(channels, channels),
    )


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class LBADD(nn.Module):
    def __init__(self, channels, width, use_lbadd, deploy_mode):
        super().__init__()
        self.projections = nn.ModuleList(pointwise(c, width) for c in channels)
        self.fusions = nn.ModuleList(separable(width) for _ in range(3))
        self.seg_head = nn.Conv2d(width, 1, 1)
        self.boundary = self.gate = self.edge_head = None
        if use_lbadd:
            self.boundary = nn.Sequential(pointwise(width, width // 2), separable(width // 2))
            self.gate = nn.Conv2d(width // 2, width, 1)
            if not deploy_mode:
                self.edge_head = nn.Conv2d(width // 2, 1, 1)

    def forward(self, features, size):
        levels = [project(x) for project, x in zip(self.projections, features)]
        x = levels[-1]
        for lateral, fuse in zip(reversed(levels[:-1]), self.fusions):
            x = fuse(resize(x, lateral.shape[-2:]) + lateral)
        edge_logits = None
        if self.boundary is not None:
            boundary = self.boundary(levels[0])
            x = x + x * torch.sigmoid(self.gate(boundary))
            if self.edge_head is not None and self.training:
                edge_logits = resize(self.edge_head(boundary), size)
        return resize(self.seg_head(x), size), edge_logits


class OMFClassifier(nn.Module):
    def __init__(self, channels, use_omf, detach_mask):
        super().__init__()
        self.use_omf = use_omf
        self.detach_mask = detach_mask
        self.mlp = nn.Sequential(
            nn.Linear(channels * (2 if use_omf else 1), 128), nn.ReLU(inplace=True),
            nn.Linear(128, 1),
        )

    def forward(self, features, seg_logits):
        vector = features.mean(dim=(-2, -1))
        if self.use_omf:
            mask = seg_logits.detach() if self.detach_mask else seg_logits
            weights = resize(torch.sigmoid(mask), features.shape[-2:])
            numerator = (features * weights).sum(dim=(-2, -1))
            foreground = numerator / weights.sum(dim=(-2, -1)).clamp_min(1e-4)
            vector = torch.cat((vector, foreground), dim=1)
        return self.mlp(vector)


class EdgePolypMTL(nn.Module):
    def __init__(
        self, backbone="mobilenetv3_large_100", pretrained=False, width=64,
        deploy_mode: bool = False, use_lbadd: bool = True,
        use_omf: bool = True, detach_mask: bool = False,
    ):
        super().__init__()
        self.encoder = SharedEncoder(backbone, pretrained)
        self.decoder = LBADD(self.encoder.channels, width, use_lbadd, deploy_mode)
        self.classifier = OMFClassifier(self.encoder.channels[-1], use_omf, detach_mask)
        self.deploy_mode = deploy_mode

    def to_deploy(self):
        """Copy the learned inference path, removing only the training readout."""
        model = deepcopy(self).eval()
        model.decoder.edge_head = None
        model.deploy_mode = True
        return model

    def forward(self, image):
        features = self.encoder(image)
        seg, edge = self.decoder(features, image.shape[-2:])
        outputs = {"seg_logits": seg, "cls_logits": self.classifier(features[-1], seg)}
        if edge is not None:
            outputs["edge_logits"] = edge
        return outputs
