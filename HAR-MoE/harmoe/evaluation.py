"""Table 3 metrics and optional image-level expert selection statistics."""

from collections import defaultdict
from statistics import mean

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score

from .routing import Router
from .tasks import TASKS


def mask_scores(logits, target):
    prediction = (logits > 0).flatten(1)
    target = target.bool().flatten(1)
    intersection = (prediction & target).sum(1)
    total = prediction.sum(1) + target.sum(1)
    dice = (2 * intersection + 1e-6) / (total + 1e-6)
    iou = (intersection + 1e-6) / (total - intersection + 1e-6)
    return torch.stack((dice, iou), dim=1)


def classification_scores(labels, probabilities):
    classes = probabilities.shape[1]
    predicted = probabilities.argmax(axis=1)
    auc = None
    if len(np.unique(labels)) == classes:
        scores = probabilities[:, 1] if classes == 2 else probabilities
        auc = float(roc_auc_score(labels, scores, average="macro", multi_class="ovr"))
    return {
        "accuracy": float((predicted == labels).mean()),
        "f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
        "auc": auc,
    }


def summarize(results):
    groups = {}
    for key, metrics in results.items():
        groups.setdefault(TASKS[key].group, []).append(metrics)
    return {
        group: {
            metric: mean(row[metric] for row in rows)
            if all(row[metric] is not None for row in rows)
            else None
            for metric in rows[0]
        }
        for group, rows in groups.items()
    }


def selection_score(results):
    scores = []
    for metric in ("dice", "f1"):
        values = [r[metric] for r in results.values() if metric in r]
        if values:
            scores.append(mean(values))
    return mean(scores)


@torch.inference_mode()
def evaluate(model, loader, device, routing=False):
    model.eval()
    masks = defaultdict(list)
    labels = defaultdict(list)
    probabilities = defaultdict(list)
    counts = defaultdict(dict)
    hooks = []

    def collect(layer):
        def hook(module, inputs, route):
            stages = {"active": route.indices}
            if module.coarse is not None:
                stages["candidates"] = route.candidates
            for stage, indices in stages.items():
                name = f"block_{layer}_{stage}"
                hits = torch.bincount(indices.flatten(), minlength=module.config.experts).cpu()
                counts[key][name] = counts[key].get(name, 0) + hits

        return hook

    if routing:
        for layer, block in enumerate(model.backbone.blocks, 1):
            router = getattr(block.mlp, "router", None)
            if isinstance(router, Router):
                hooks.append(router.register_forward_hook(collect(layer)))
    try:
        for images, targets, keys in loader:
            key = keys[0]
            logits, _ = model(images.to(device), key)
            if TASKS[key].classes:
                labels[key].append(targets)
                probabilities[key].append(logits.softmax(1).cpu())
            else:
                masks[key].append(mask_scores(logits, targets.to(device)).cpu())
    finally:
        for handle in hooks:
            handle.remove()

    results = {}
    for key, batches in masks.items():
        dice, iou = torch.cat(batches).double().mean(0).tolist()
        results[key] = {"dice": dice, "iou": iou}
    for key, batches in labels.items():
        results[key] = classification_scores(
            torch.cat(batches).numpy(), torch.cat(probabilities[key]).numpy()
        )
    report = {"datasets": results, "groups": summarize(results)}
    if routing:
        report["selection_rate"] = {
            ds.task.key: {
                stage: (hits / len(ds)).tolist() for stage, hits in counts[ds.task.key].items()
            }
            for ds in loader.dataset.datasets
        }
    return report
