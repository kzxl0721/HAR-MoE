"""ViT-B/16 with dataset-specific heads and HAR-MoE in blocks 6, 9 and 12."""

import timm
import torch
from torch import nn
from torch.nn import functional as F

from .routing import AffinityMoE, RoutingConfig
from .tasks import TASKS

MOE_BLOCKS = (5, 8, 11)


def segmentation_head(dim):
    layers = []
    for channels in (512, 256, 128, 64):
        layers.extend(
            [
                nn.ConvTranspose2d(dim, channels, 2, 2),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            ]
        )
        if channels != 64:
            layers.extend(
                [
                    nn.Conv2d(channels, channels, 3, padding=1),
                    nn.BatchNorm2d(channels),
                    nn.ReLU(inplace=True),
                ]
            )
        dim = channels
    return nn.Sequential(*layers, nn.Conv2d(64, 1, 1))


def classification_head(dim, classes):
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, 1024),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(1024, 512),
        nn.LayerNorm(512),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(512, classes),
    )


class HARMoE(nn.Module):
    def __init__(self, config=RoutingConfig(), datasets=tuple(TASKS), backbone_weights=None):
        super().__init__()
        self.config = config
        self.backbone = timm.create_model(
            "vit_base_patch16_224", pretrained=False, num_classes=0, global_pool=""
        )
        if backbone_weights is not None:
            state = torch.load(backbone_weights, map_location="cpu", weights_only=True)
            self.backbone.load_state_dict(
                {
                    key.removeprefix("module."): value
                    for key, value in state.items()
                    if not key.removeprefix("module.").startswith("head.")
                }
            )
        dim = self.backbone.embed_dim
        if config.variant != "vit":
            for index in MOE_BLOCKS:
                self.backbone.blocks[index].mlp = AffinityMoE(dim, config)
        self.heads = nn.ModuleDict(
            {
                name: classification_head(dim, TASKS[name].classes)
                if TASKS[name].classes
                else segmentation_head(dim)
                for name in datasets
            }
        )

    def forward(self, images, dataset):
        """Return logits and mean routing loss. All images use the same dataset."""
        task = TASKS[dataset]
        vit = self.backbone
        x = vit.patch_embed(images)
        cls = vit.cls_token.expand(images.size(0), -1, -1)
        x = vit.pos_drop(torch.cat([cls, x], dim=1) + vit.pos_embed)
        losses = []
        for block in vit.blocks:
            if isinstance(block.mlp, AffinityMoE):
                x = x + block.drop_path1(block.ls1(block.attn(block.norm1(x))))
                delta, auxiliary = block.mlp(block.norm2(x), task.task_id, task.organ_id)
                x = x + block.drop_path2(block.ls2(delta))
                losses.append(auxiliary)
            else:
                x = block(x)
        features = vit.norm(x)
        if task.classes:
            head_input = features[:, 0]
        else:
            grid = vit.patch_embed.grid_size
            head_input = features[:, 1:].transpose(1, 2).reshape(len(x), vit.embed_dim, *grid)
        aux = torch.stack(losses).mean() if losses else x.new_zeros(())
        return self.heads[dataset](head_input), aux


def task_loss(logits, target):
    """Eq. (7). Classification uses CE and binary masks use equal parts BCE and Dice."""
    if logits.ndim == 2:
        return F.cross_entropy(logits, target)
    prob = logits.sigmoid().flatten(1)
    mask = target.flatten(1)
    dice = (2 * (prob * mask).sum(1) + 1) / (prob.sum(1) + mask.sum(1) + 1)
    return (F.binary_cross_entropy_with_logits(logits, target) + (1 - dice).mean()) / 2
