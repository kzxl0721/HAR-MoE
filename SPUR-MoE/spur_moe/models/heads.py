"""Shared segmentation and detection heads, plus target-specific classification and landmark heads."""

import torch
from torch import nn
from torch.nn import functional as F


def segmentation_head(dim):
    def norm(channels):
        return nn.GroupNorm(32, channels)

    return nn.Sequential(
        nn.ConvTranspose2d(dim, 512, 2, 2),
        norm(512),
        nn.ReLU(True),
        nn.Conv2d(512, 512, 3, padding=1),
        norm(512),
        nn.ReLU(True),
        nn.ConvTranspose2d(512, 256, 2, 2),
        norm(256),
        nn.ReLU(True),
        nn.Conv2d(256, 256, 3, padding=1),
        norm(256),
        nn.ReLU(True),
        nn.ConvTranspose2d(256, 128, 2, 2),
        norm(128),
        nn.ReLU(True),
        nn.Conv2d(128, 128, 3, padding=1),
        norm(128),
        nn.ReLU(True),
        nn.ConvTranspose2d(128, 64, 2, 2),
        norm(64),
        nn.ReLU(True),
        nn.Dropout2d(0.1),
        nn.Conv2d(64, 1, 1),
    )


def classification_head(dim, num_classes):
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, 1024),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(1024, 512),
        nn.LayerNorm(512),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(512, num_classes),
    )


def soft_dice_loss(logits, targets, smooth=1.0):
    """Mean soft Dice loss across images, including empty masks."""
    probability = torch.sigmoid(logits).flatten(1)
    truth = targets.flatten(1)
    intersection = (probability * truth).sum(1)
    dice = (2 * intersection + smooth) / (probability.sum(1) + truth.sum(1) + smooth)
    return 1 - dice.mean()


def cxcywh_to_xyxy(box):
    half = box[..., 2:] / 2
    return torch.cat([box[..., :2] - half, box[..., :2] + half], dim=-1)


def xyxy_to_cxcywh(box):
    return torch.cat([(box[..., :2] + box[..., 2:]) / 2, box[..., 2:] - box[..., :2]], dim=-1)


def giou_loss(pred, gt, eps=1e-7):
    """1 - GIoU for matching (..., 4) xyxy boxes; GIoU stays informative without overlap."""
    lt, rb = torch.max(pred[..., :2], gt[..., :2]), torch.min(pred[..., 2:], gt[..., 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area_p = (pred[..., 2:] - pred[..., :2]).clamp(min=0).prod(-1)
    area_g = (gt[..., 2:] - gt[..., :2]).clamp(min=0).prod(-1)
    union = area_p + area_g - inter
    hull = (torch.max(pred[..., 2:], gt[..., 2:]) - torch.min(pred[..., :2], gt[..., :2])).prod(-1)
    return 1 - (inter / (union + eps) - (hull - union) / (hull + eps))


def box_regression_loss(pred_xyxy, gt_cxcywh, l1_weight=5.0, giou_weight=2.0):
    """L1 and generalized IoU on normalized corners."""
    gt = cxcywh_to_xyxy(gt_cxcywh.float())
    return l1_weight * F.l1_loss(pred_xyxy, gt) + giou_weight * giou_loss(pred_xyxy, gt).mean()


def spatial_tower(dim, width, upsample):
    """Construct a separate patch decoder for each spatial prediction head."""
    layers = [nn.Conv2d(dim, width, 1), nn.GroupNorm(32, width), nn.GELU()]
    if upsample == 2:
        layers += [nn.ConvTranspose2d(width, width, 2, 2), nn.GroupNorm(32, width), nn.GELU()]
    for _ in range(2):
        layers += [nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(32, width), nn.GELU()]
    return nn.Sequential(*layers)


def grid_centres(size):
    centres = (torch.arange(size, dtype=torch.float32) + 0.5) / size
    cy, cx = torch.meshgrid(centres, centres, indexing="ij")
    return torch.stack([cx.flatten(), cy.flatten()], 1)


class DenseBoxHead(nn.Module):
    """Objectness-weighted box regression on the upsampled patch grid."""

    def __init__(self, dim, grid, width=256, upsample=2):
        super().__init__()
        self.tower = spatial_tower(dim, width, upsample)
        self.score = nn.Conv2d(width, 1, 3, padding=1)
        self.ltrb = nn.Conv2d(width, 4, 3, padding=1)
        # softplus(-2.25) ~= 0.1: every cell starts with a box ~20% of the image wide.
        nn.init.constant_(self.ltrb.bias, -2.25)
        nn.init.normal_(self.ltrb.weight, std=0.01)
        nn.init.normal_(self.score.weight, std=0.01)
        nn.init.zeros_(self.score.bias)
        size = grid * upsample
        self.register_buffer("centres", grid_centres(size), persistent=False)

    def forward(self, x):
        """x: (B, D, h, w) -> final xyxy box (B, 4), logits (B, G), per-cell xyxy (B, G, 4)."""
        return self._decode_features(self.tower(x))

    def _decode_features(self, f):
        logits = self.score(f).flatten(1)
        dist = F.softplus(self.ltrb(f)).flatten(2).transpose(1, 2)
        boxes = torch.cat([self.centres - dist[..., :2], self.centres + dist[..., 2:]], -1)
        box = (logits.softmax(1).unsqueeze(-1) * boxes).sum(1)
        return box, logits, boxes

    def loss(self, box, logits, boxes, gt_cxcywh):
        """Final-box L1+GIoU, plus dense terms that give every cell its own signal:
        cells whose centre lies in the GT box regress it (GIoU, weighted by FCOS centerness)
        and the objectness is a cross-entropy towards the normalised centerness map. The
        cell nearest the GT centre always counts, so a box smaller than a cell still has one."""
        gt = cxcywh_to_xyxy(gt_cxcywh.float())  # (B, 4)
        c = self.centres.unsqueeze(0)  # (1, G, 2)
        left, t = c[..., 0] - gt[:, None, 0], c[..., 1] - gt[:, None, 1]
        r, b = gt[:, None, 2] - c[..., 0], gt[:, None, 3] - c[..., 1]
        ltrb = torch.stack([left, t, r, b], -1)
        inside = ltrb.min(-1).values > 0
        nearest = ((c - gt_cxcywh[:, None, :2].float()) ** 2).sum(-1).argmin(1)
        inside[torch.arange(len(gt), device=gt.device), nearest] = True
        lr, tb = ltrb[..., [0, 2]].clamp(min=1e-6), ltrb[..., [1, 3]].clamp(min=1e-6)
        centerness = torch.sqrt(
            (lr.min(-1).values / lr.max(-1).values) * (tb.min(-1).values / tb.max(-1).values)
        )
        weight = torch.where(inside, centerness.clamp(min=0.05), torch.zeros_like(centerness))
        target = weight / weight.sum(1, keepdim=True)
        score_loss = -(target * logits.log_softmax(1)).sum(1).mean()
        per_cell = giou_loss(boxes, gt[:, None, :].expand_as(boxes))
        dense_loss = ((per_cell * target).sum(1)).mean()
        return box_regression_loss(box, gt_cxcywh) + score_loss + 2.0 * dense_loss


class HeatmapLandmarkHead(nn.Module):
    """Soft-argmax coordinates supervised by L1 and Gaussian heatmap cross-entropy."""

    def __init__(self, dim, grid, num_points, width=256, upsample=2, sigma_cells=1.0):
        super().__init__()
        self.tower = spatial_tower(dim, width, upsample)
        self.score = nn.Conv2d(width, num_points, 3, padding=1)
        nn.init.normal_(self.score.weight, std=0.01)
        nn.init.zeros_(self.score.bias)
        self.num_points = num_points
        self.size = grid * upsample
        self.sigma = sigma_cells / self.size
        self.register_buffer("centres", grid_centres(self.size), persistent=False)

    def forward(self, x):
        """x: (B, D, h, w) -> coords (B, 2K) as x1, y1, x2, y2, ... and logits (B, K, G)."""
        logits = self.score(self.tower(x)).flatten(2)  # (B, K, G)
        pts = logits.softmax(-1) @ self.centres  # (B, K, 2)
        return pts.flatten(1), logits

    def loss(self, coords, logits, target):
        gt = target.float().view(-1, self.num_points, 2)  # (B, K, 2)
        d2 = ((self.centres[None, None] - gt[:, :, None]) ** 2).sum(-1)  # (B, K, G)
        heat = torch.softmax(-d2 / (2 * self.sigma**2), -1)
        ce = -(heat * logits.log_softmax(-1)).sum(-1).mean()
        return 5.0 * F.l1_loss(coords, target.float()) + ce
