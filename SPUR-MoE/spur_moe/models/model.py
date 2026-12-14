"""ViT-B/16 with sparse feed-forward layers and four ultrasound prediction tasks."""

from pathlib import Path

import timm
import torch
from torch import nn
from torch.nn import functional as F

from ..config import PROJECT, Experiment
from ..data.cohorts import BY_NAME, COHORTS, ORGANS, TASKS
from .experts import ExpertPool
from .heads import (
    DenseBoxHead,
    HeatmapLandmarkHead,
    classification_head,
    segmentation_head,
    soft_dice_loss,
    xyxy_to_cxcywh,
)
from .routing import AffinityBranches, TaskBoundedRouter
from .uter import UsageTracker, routing_loss


class SparseMoE(nn.Module):
    def __init__(self, dim, hidden, config):
        super().__init__()
        branches = AffinityBranches(dim, len(TASKS), len(ORGANS), config.routing)
        self.expert_pool = ExpertPool(dim, hidden, branches.num_experts)
        self.layer_norm = nn.LayerNorm(dim)
        self.router = TaskBoundedRouter(dim, branches)
        self.usage = UsageTracker(len(TASKS), branches.num_experts, config.routing.k2, config.uter)

    def forward(self, x, tasks, organs):
        # Pre-normalize both routing and expert inputs, preserving the residual in Eq. 6.
        tokens = self.layer_norm(x)
        route = self.router(tokens, tasks, organs)
        output = x + self.expert_pool(tokens, route.selected, route.gates)
        terms = None
        if self.training:
            self.usage.record(tasks, route.selected)
            terms = self.usage.feedback(tasks, self.router.branches.allowed, route)
        return output, terms


def load_backbone(backbone, path, grid):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing ViT-B/16 MAE initialization at {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    keys = backbone.state_dict().keys()
    state = {
        k.removeprefix("module."): v for k, v in state.items() if k.removeprefix("module.") in keys
    }
    if "pos_embed" in state and state["pos_embed"].shape != backbone.pos_embed.shape:
        state["pos_embed"] = timm.layers.resample_abs_pos_embed(state["pos_embed"], [grid, grid])
    backbone.load_state_dict(state, strict=True)


class SPURMoE(nn.Module):
    def __init__(self, config: Experiment, *, pretrained=True):
        super().__init__()
        self.config = config
        self.grid = config.image_size // 16
        self.backbone = timm.create_model(
            "vit_base_patch16_224",
            pretrained=False,
            num_classes=0,
            global_pool="",
            img_size=config.image_size,
        )
        if pretrained:
            load_backbone(self.backbone, PROJECT / config.pretrained, self.grid)
        dim = self.backbone.embed_dim
        for number, block in enumerate(self.backbone.blocks, start=1):
            if number in config.moe_blocks:
                block.mlp = SparseMoE(dim, 4 * dim, config)

        self.seg_head = segmentation_head(dim)
        self.cls_heads = nn.ModuleDict(
            {
                f"cls_{n}": classification_head(dim, n)
                for n in sorted({c.targets for c in COHORTS if c.task == "classification"})
            }
        )
        self.det_head = DenseBoxHead(dim, self.grid)
        self.reg_heads = nn.ModuleDict(
            {
                f"reg_{n}pts": HeatmapLandmarkHead(dim, self.grid, n)
                for n in sorted({c.targets for c in COHORTS if c.task == "regression"})
            }
        )
        self.log_variances = nn.ParameterList(nn.Parameter(torch.zeros(())) for _ in TASKS)

    def update_usage(self):
        for block in self.backbone.blocks:
            if isinstance(block.mlp, SparseMoE):
                block.mlp.usage.update()

    def encode(self, images, tasks, organs):
        if images.size(1) == 1:
            images = images.repeat(1, 3, 1, 1)
        patches = self.backbone.patch_embed(images)
        # Flatten before expanding to keep CLS gradient strides contiguous at batch size one.
        cls = self.backbone.cls_token.flatten().expand(len(images), 1, -1)
        x = self.backbone.pos_drop(torch.cat((cls, patches), dim=1) + self.backbone.pos_embed)
        terms = []
        for block in self.backbone.blocks:
            if isinstance(block.mlp, SparseMoE):
                x = x + block.attn(block.norm1(x))
                residual, feedback = block.mlp(block.norm2(x), tasks, organs)
                x = x + residual
                if feedback is not None:
                    terms.append(feedback)
            else:
                x = block(x)
        aux = routing_loss(torch.stack(terms), self.config.uter) if terms else x.new_zeros(())
        return self.backbone.norm(x), aux

    def predict(self, features, cohort, target=None):
        """Decode one cohort. Targets are optional for inference."""
        loss = None
        task = cohort.task
        if task == "classification":
            output = self.cls_heads[f"cls_{cohort.targets}"](features[:, 0])
            if target is not None:
                loss = F.cross_entropy(output, target, label_smoothing=self.config.label_smoothing)
            return output, loss

        grid = features[:, 1:].transpose(1, 2).reshape(len(features), -1, self.grid, self.grid)
        if task == "segmentation":
            output = self.seg_head(grid)
            if target is not None:
                weight = self.config.dice_weight
                bce = F.binary_cross_entropy_with_logits(output, target)
                loss = (1 - weight) * bce + weight * soft_dice_loss(output, target)
        elif task == "detection":
            box, logits, boxes = self.det_head(grid)
            output = xyxy_to_cxcywh(box.clamp(0, 1))
            if target is not None:
                loss = self.det_head.loss(box, logits, boxes, target)
        else:
            head = self.reg_heads[f"reg_{cohort.targets}pts"]
            output, logits = head(grid)
            if target is not None:
                loss = head.loss(output, logits, target)
        return output, loss

    def forward(self, batch):
        name = batch["dataset"][0]
        if any(n != name for n in batch["dataset"]):
            raise ValueError("Each mini-batch must come from one cohort")
        cohort = BY_NAME[name]
        features, aux = self.encode(batch["image"], batch["task_id"], batch["organ_id"])
        output, loss = self.predict(features, cohort, batch.get("target"))
        if self.training:
            if loss is None:
                raise ValueError("Training requires targets")
            # Eqs. 12–13. Only the supervised term receives uncertainty weighting.
            eta = self.log_variances[TASKS.index(cohort.task)]
            loss = torch.exp(-eta) * loss + eta + aux
        return output, loss, aux
