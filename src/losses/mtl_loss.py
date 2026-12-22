"""Binary foreground, auxiliary boundary and neoplastic presence objectives."""
import torch
from torch import nn
from torch.nn import functional as F


def boundary_target(mask):
    dilation = F.max_pool2d(mask, 3, stride=1, padding=1)
    erosion = -F.max_pool2d(-mask, 3, stride=1, padding=1)
    return dilation - erosion


class SoftDiceLoss(nn.Module):
    def forward(self, logits, target):
        probs = logits.float().sigmoid().flatten(1)
        target = target.float().flatten(1)
        intersection = (probs * target).sum(1)
        denominator = probs.sum(1) + target.sum(1)
        return (1 - (2 * intersection + 1) / (denominator + 1)).mean()


class MTLLoss(nn.Module):
    def __init__(self, pos_weight=None, uncertainty=True, edge_weight=None, *,
                 weighting_mode=None, edge_loss_weight=None, cls_loss_weight=1.0):
        super().__init__()
        weight = None if pos_weight is None else torch.as_tensor(pos_weight, dtype=torch.float32)
        self.cls_loss = nn.BCEWithLogitsLoss(pos_weight=weight)
        self.pixel_bce = nn.BCEWithLogitsLoss()
        self.dice = SoftDiceLoss()
        # Preserve the pilot's legacy uncertainty flag and unit edge coefficient.
        if weighting_mode is None:
            weighting_mode = "raw_uw" if uncertainty else "fixed"
            if edge_loss_weight is None:
                edge_loss_weight = 1.0
        if weighting_mode not in ("fixed", "raw_uw", "bounded_uw"):
            raise ValueError(f"Unknown weighting mode: {weighting_mode}")
        if edge_weight is not None:
            edge_loss_weight = edge_weight
        if edge_loss_weight is None:
            edge_loss_weight = 0.2 if weighting_mode == "bounded_uw" else 0.3
        if not (0 <= edge_loss_weight < float("inf") and 0 <= cls_loss_weight < float("inf")):
            raise ValueError("Loss weights must be finite and nonnegative")
        self.weighting_mode = weighting_mode
        self.edge_weight = edge_loss_weight
        self.cls_loss_weight = cls_loss_weight
        self.log_var = None if weighting_mode == "fixed" else nn.Parameter(torch.zeros(2))

    def log_variances(self):
        s = self.log_var.clamp(-5, 5)
        if self.weighting_mode == "bounded_uw":
            # Euclidean projection onto s_cls >= s_seg. At equality the two
            # parameters can still move apart when the next update is feasible.
            shift = (s[0] - s[1]).relu() / 2
            s = torch.stack((s[0] - shift, s[1] + shift))
        return s

    @torch.no_grad()
    def project_weights(self):
        if self.weighting_mode == "bounded_uw":
            self.log_var.copy_(self.log_variances())

    def coefficients(self):
        if self.log_var is None:
            return 1.0, self.edge_weight, self.cls_loss_weight
        seg, cls = torch.exp(-self.log_variances()).unbind()
        cls = cls * self.cls_loss_weight
        if self.weighting_mode == "bounded_uw":
            return seg, self.edge_weight, torch.where(cls > seg, seg, cls)
        return seg, self.edge_weight * seg, cls

    @torch.no_grad()
    def effective_weights(self, has_edge):
        seg, edge, cls = self.coefficients()
        return {"seg": float(seg), "edge": float(edge) if has_edge else 0.0, "cls": float(cls)}

    def pixel_loss(self, logits, mask):
        return self.pixel_bce(logits.float(), mask) + self.dice(logits, mask)

    def forward(self, outputs, mask, target=None):
        mask = mask.float()
        seg = self.pixel_loss(outputs["seg_logits"], mask)
        edge = seg.new_zeros(())
        if "edge_logits" in outputs:
            edge = self.pixel_loss(outputs["edge_logits"], boundary_target(mask))
        w_seg, w_edge, w_cls = self.coefficients()
        if self.weighting_mode == "raw_uw":
            total = w_seg * (seg + self.edge_weight * edge)
        else:
            total = w_seg * seg + w_edge * edge
        cls = seg.new_zeros(())
        if target is not None:
            logits = outputs["cls_logits"].float()
            cls = self.cls_loss(logits, target.float().reshape_as(logits))
            total = total + w_cls * cls
        if self.log_var is not None:
            total = total + self.log_variances()[:1 if target is None else 2].sum()
        return {"loss": total, "seg": seg, "edge": edge, "cls": cls}
