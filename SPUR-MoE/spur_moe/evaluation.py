"""Per-image spatial metrics and unweighted cohort averages (Section 4.1.3)."""

import json

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader

from .data.cohorts import BY_NAME
from .models.heads import cxcywh_to_xyxy


def move_batch(batch, device):
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def mask_metrics(logits, targets, smooth=1e-6):
    pred = (logits.sigmoid() > 0.5).flatten(1).float()
    truth = targets.flatten(1).float()
    intersection = (pred * truth).sum(1)
    total = pred.sum(1) + truth.sum(1)
    return {
        "dice": (2 * intersection + smooth) / (total + smooth),
        "iou": (intersection + smooth) / (total - intersection + smooth),
    }


def box_iou(predictions, targets):
    pred, truth = cxcywh_to_xyxy(predictions), cxcywh_to_xyxy(targets)
    start = torch.maximum(pred[:, :2], truth[:, :2])
    end = torch.minimum(pred[:, 2:], truth[:, 2:])
    intersection = (end - start).clamp_min(0).prod(1)
    union = predictions[:, 2:].prod(1) + targets[:, 2:].prod(1) - intersection
    return intersection / (union + 1e-6)


def landmark_metrics(predictions, targets, size):
    delta = (predictions - targets).reshape(len(targets), -1, 2) * size
    distances = delta.norm(dim=-1)
    return {"mre": distances.mean(1), "sdr_10px": (distances <= 10).float().mean(1)}


def classification_metrics(labels, probs):
    predictions = probs.argmax(1)
    # Partial diagnostic splits can lack a class, making AUC undefined.
    auc = None
    if len(np.unique(labels)) == probs.shape[1]:
        auc = float(
            roc_auc_score(
                labels,
                probs[:, 1] if probs.shape[1] == 2 else probs,
                multi_class="ovr",
                average="macro",
            )
        )
    return {
        "accuracy": float(np.mean(labels == predictions)),
        "f1": float(f1_score(labels, predictions, average="macro")),
        "auc": auc,
    }


def summarize(results):
    """Each cohort contributes once. Report subtype classification separately."""
    groups = {}
    for name, scores in results.items():
        cohort = BY_NAME[name]
        group = cohort.task
        if group == "classification":
            group = "binary" if cohort.targets == 2 else "four_class"
        groups.setdefault(group, []).append(scores)
    summary = {}
    for group, rows in groups.items():
        summary[group] = {}
        for metric in rows[0]:
            values = [row[metric] for row in rows]
            summary[group][metric] = None if None in values else float(np.mean(values))
    return summary


def selection_score(results):
    """Original validation rule, with one bounded score per source cohort."""
    metric = dict(segmentation="dice", classification="f1", detection="iou", regression="sdr_10px")
    return float(np.mean([scores[metric[BY_NAME[name].task]] for name, scores in results.items()]))


@torch.inference_mode()
def evaluate(model, datasets, device, batch_size, *, max_batches=0):
    model.eval()
    results = {}
    for name, dataset in datasets.items():
        loader = DataLoader(dataset, batch_size=batch_size, pin_memory=device.type == "cuda")
        labels, probabilities = [], []
        totals = {}
        count = 0
        for step, batch in enumerate(loader):
            if max_batches and step >= max_batches:
                break
            batch = move_batch(batch, device)
            target = batch.pop("target")
            output, _, _ = model(batch)
            task = dataset.cohort.task
            if task == "classification":
                labels.append(target.cpu())
                probabilities.append(output.softmax(-1).cpu())
                continue
            if task == "segmentation":
                scores = mask_metrics(output, target)
            elif task == "detection":
                scores = {"iou": box_iou(output, target)}
            else:
                scores = landmark_metrics(output, target, batch["image"].size(-1))
            for key, values in scores.items():
                totals[key] = totals.get(key, 0.0) + values.double().sum().item()
            count += len(target)
        if labels:
            results[name] = classification_metrics(
                torch.cat(labels).numpy(), torch.cat(probabilities).numpy()
            )
        else:
            results[name] = {key: total / count for key, total in totals.items()}
    return results


def write_report(model, datasets, device, batch_size, destination):
    results = evaluate(model, datasets, device, batch_size)
    summary = summarize(results)
    destination.write_text(json.dumps({"summary": summary, "cohorts": results}, indent=2))
    print(json.dumps(summary, indent=2))
