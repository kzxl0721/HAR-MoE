# SPUR-MoE

**Specialization-preserving and usage-aware routing for unified ultrasound analysis**

A shared ViT-B/16 learns segmentation, classification, detection and landmark localization across 23 ultrasound cohorts. Each image has access to eight shared experts and two experts private to its task. Four experts process all tokens of that image at each sparse layer.

[Model](spur_moe/models/model.py) · [TBHR](spur_moe/models/routing.py) · [UTER](spur_moe/models/uter.py) · [Configuration](configs/paper.json) · [Cohorts](spur_moe/data/cohorts.py)

## Getting started

Run commands from the repository root with Python 3.10 or later. Install a matching PyTorch and torchvision build for your hardware, then install the remaining dependencies. The unit tests run on CPU without images or weights.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### Prepare the inputs

Obtain the UUSIC25 and FMC-UIA data under their respective access terms. The loader expects prepared partitions. The paper uses the released validation images for testing and splits the released training images into training and validation sets. The repository includes cohort counts and mappings. It omits images, individual split assignments and checkpoints.

Use the ImageNet-1K MAE weights for `timm` model `vit_base_patch16_224.mae`. Place its PyTorch state dictionary at `vit_base_patch16_224/pytorch_model.bin`. Training checks that all backbone parameters load before replacing the three feed-forward layers.

All configured paths are relative to the repository root. You can edit [paper.json](configs/paper.json) or use local links for the input directories. Each cohort folder below contains `train`, `val` and `test`.

```text
datasets/
├── segmentation/<cohort>/<split>/
│   ├── imgs/
│   └── masks/
├── classification/<cohort>/<split>/<class>/
├── detection/<cohort>/<split>/
│   ├── images/
│   └── annotations/
└── regression/<cohort>/<split>/
    ├── imgs/
    └── labels.csv
```

Use the names in [cohorts.py](spur_moe/data/cohorts.py) without the task prefix. For example, `seg_BUSI` maps to `datasets/segmentation/BUSI`.

| Task | Annotation convention |
| --- | --- |
| Segmentation | Grayscale masks with the same filenames as the images |
| Classification | One directory per class, ordered lexicographically across all splits |
| Detection | Pascal VOC XML with matching filename stems. The largest box is the target |
| Landmarks | CSV columns `filename,x_1,y_1,...` with normalized coordinates for two or three points |

Check the expected 13,200 training, 1,884 validation and 3,801 test samples. The check also compares class names across splits and decodes one sample per cohort per split. Matching counts alone cannot establish identical sample membership.

```bash
python train.py --check-data
python train.py --smoke
```

The smoke test runs one training step and one validation batch per cohort at batch size one per process. It skips the test split and checkpoint writes.

### Train and evaluate

Choose one launch command. On two GPUs each rank receives up to 12 images for a global batch size of 24. The world size must divide the configured global batch size.

```bash
# Single process
python train.py --config configs/paper.json

# Two GPUs
torchrun --standalone --nproc_per_node=2 train.py --config configs/paper.json
```

Each run writes the effective configuration, `validation.jsonl`, the best validation checkpoint `best.pt` and the final report `test.json` to a timestamped directory under `outputs/`. To evaluate a saved model, replace `RUN` with the run directory name. The checkpoint includes the architecture settings and all model weights.

```bash
python evaluate.py outputs/RUN/best.pt --split test --batch-size 12
```

The evaluator writes `best.test.json` alongside the checkpoint. Reports contain cohort results and unweighted cohort means. Dice, mask IoU, box IoU and mean radial error are computed per image first. Classification reports accuracy, macro-F1 and AUC, with four-class breast subtyping separate from the binary cohort mean. Scores are fractions except for radial error in pixels. Undefined AUC is stored as `null`.

## How the implementation maps to the paper

| Paper | Implementation | Main experiment |
| --- | --- | --- |
| Fig. 2 and §4.1.2 | [Encoder](spur_moe/models/model.py) | 224 × 224 inputs, MoE at blocks 6, 9 and 12 using one-based numbering |
| Eqs. 2–4 | [Candidate construction](spur_moe/models/routing.py) | Both private experts and the top six organ-conditioned shared experts. The learned gate assigns prior mass to each branch |
| Eqs. 5–6 | [Router](spur_moe/models/routing.py) and [experts](spur_moe/models/experts.py) | Joint Top-4 by log-prior plus refinement, softmax over selected scores, residual aggregation |
| Eqs. 7–8 | [Usage history](spur_moe/models/uter.py) | EMA decay 0.99. Trigger below 0.02 on every eligible task after all have been observed |
| Eqs. 9–11 | [Routing feedback](spur_moe/models/uter.py) | Probability floor 0.0625 before candidate selection. Missed candidates use the detached execution cutoff with zero margin |
| Eqs. 12–13 | [Objective](spur_moe/models/model.py) and [training loop](spur_moe/training.py) | Learned task uncertainty, floor and ranking coefficients of 0.01 each, averaging over layers with positive combined loss |
| §4.1.2 | [Sampler](spur_moe/data/sampler.py) and [configuration](configs/paper.json) | Shuffled round-robin over cohorts, 100 epochs, seed 42, AdamW with cosine decay from 1e-4 to 1e-6 |

The first 2,000 optimizer steps collect execution rates. Each subsequent step computes feedback from historical rates, then updates them after optimization. Distributed training pools pair counts and execution events across ranks. Inference uses only the learned routing and task heads.

### Implementation details

This release covers the main SPUR-MoE model. The following choices document details beyond the main paper's equations.

- The [heads](spur_moe/models/heads.py) use a GroupNorm decoder with equally weighted BCE and soft Dice, CLS-token classification with label smoothing of 0.05, dense box regression, and heatmap-based landmark localization. The [augmentations](spur_moe/data/transforms.py) transform boxes along with images and preserve landmark order.
- Each round visits every cohort once. Small cohorts repeat until the largest cohort completes an epoch. Final batches may be shorter. All ranks follow the same cohort order.
- The training loop uses a single AdamW learning-rate schedule, weight decay of 0.01 and gradient clipping at norm 1. The auxiliary objective contains only the two UTER terms.
- Checkpoint selection averages one validation score per cohort across all 23 cohorts. The scores are segmentation Dice, classification macro-F1, detection IoU and landmark success rate within 10 pixels. The test split is evaluated after selection.
- The state dictionary uses the module names in this repository. The evaluation command expects a checkpoint produced by this training entry point.
