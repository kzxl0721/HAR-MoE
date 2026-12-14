<h1 align="center">HAR-MoE</h1>
<p align="center"><strong>Hierarchical Affinity-aware Routing Mixture-of-Experts for Unified Multi-Organ Ultrasound Analysis</strong></p>

<p align="center">
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#setup">Setup</a> ·
  <a href="#data">Data</a> ·
  <a href="#training">Training</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#ablations">Ablations</a> ·
  <a href="REPRODUCTION.zh-CN.md">中文复现说明</a>
</p>

**HAR-MoE** uses one Vision Transformer for ultrasound segmentation and classification across **15 datasets and seven organs**. At each mixture-of-experts (MoE) layer, the task router selects eight candidate experts from a pool of 16. The organ router then chooses which four run for that image.

![HAR-MoE architecture showing ultrasound inputs, a shared ViT encoder, segmentation and classification heads, and the two stages of expert selection](assets/overview.png)

*Figure 2 from the paper. HAR-MoE replaces the feed-forward networks in ViT-B/16 blocks 6, 9 and 12. Within each block, all tokens from an image share the same four experts.*

## Method

Segmentation provides a training signal at every pixel, while classification provides one label per image. When both tasks compete for the same experts, segmentation can dominate training. HAR-MoE gives each task a learned preference over experts before the model considers anatomy.

![Comparison of single-pool, parallel multi-pool, condition-driven and hierarchical expert routing](assets/routing.png)

*Figure 1 from the paper. In panel (d), the organ router can only choose experts that passed the task router.*

Both [routers](harmoe/routing.py) use the mean of the image’s token embeddings, including the CLS token. Each has its own multilayer perceptron and a learned affinity matrix.

1. **Select eight candidates by task.** The first router scores all 16 experts and adds the row of the 2 × 16 task affinity matrix for segmentation or classification. The eight highest-scoring experts advance to the next stage.
2. **Activate four experts by organ.** The second router adds the relevant row of the 7 × 16 organ affinity matrix to its scores. It applies softmax over the eight candidates and keeps the four largest weights without renormalizing them.

The [Transformer block](harmoe/model.py) adds the weighted outputs of the four SwiGLU experts to the residual stream. Each task directory has its own prediction head. Segmentation heads use the spatial patch grid and classification heads use the CLS token.

## Results

Table 3 of the paper reports the following scores for models trained on both tasks. All values are percentages, and higher is better. On four-class breast cancer subtyping, HAR-MoE reached **58.12% F1**, 16.46 percentage points above the next highest score (MTANet, 41.66%).

| Model | Seg. Dice | Seg. mIoU | Binary ACC | Binary F1 | Binary AUC | Subtype ACC | Subtype F1 | Subtype AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UniUSNet | 86.15 | 77.10 | 88.15 | 82.76 | 92.73 | 52.08 | 27.16 | 45.38 |
| MTANet | 81.94 | 73.63 | 87.75 | 79.33 | 87.27 | 50.00 | 41.66 | 65.82 |
| M4oE-MTL | 82.65 | 70.85 | 88.85 | 85.50 | 90.08 | 63.64 | 19.44 | 69.14 |
| TaskExpert | 83.56 | 73.05 | 86.64 | 81.32 | 87.87 | 62.50 | 37.45 | 68.06 |
| AdaMV-MoE | 87.90 | 79.45 | 91.20 | 87.56 | 90.92 | 68.75 | 37.06 | 68.24 |
| ViT-MTL | 83.99 | 74.24 | 79.54 | 74.04 | 80.62 | 64.58 | 19.62 | 57.22 |
| **HAR-MoE** | **88.33** | **80.01** | **92.59** | **90.05** | **95.09** | **76.47** | **58.12** | **71.29** |

### Expert activation

![Heatmaps of task-level expert selection across 16 experts and organ-level selection for segmentation and classification across eight candidates](assets/activation.png)

*Figure 3 from the paper. Panel (a) shows task-level selection. Panels (b) and (c) show organ-level selection for segmentation and classification. In (c), all three breast datasets have their highest selection rates in columns 3, 5, 6 and 7.*

Use [evaluation with `--routing`](#evaluation) to inspect expert selection in your own checkpoint. The [ablation results](#ablations) show how each affinity matrix affects performance.

## Setup

Run commands from the repository root. The tested environment used Linux, Python 3.10, PyTorch 2.4.0 with CUDA 11.8 and one 32 GB NVIDIA V100. Install a matching PyTorch and torchvision build for your platform before installing the remaining packages.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use synthetic inputs and require no downloads or GPU. For the original initialization, obtain the [timm ViT-B/16 MAE checkpoint](https://huggingface.co/timm/vit_base_patch16_224.mae) separately and place its raw PyTorch state dict at `weights/pytorch_model.bin`. Loading occurs before replacing the three FFNs. Omitting `--weights` initializes the entire model from scratch.

## Data

Obtain the [UUSIC 2025](https://uusic2025.github.io/) data under the applicable access terms. Images, annotations and pretrained weights are external to this repository. The loader expects the following layout for each split.

```text
data/
  segmentation/<name>/{train,val,test}/
    imgs/<filename>.png
    masks/<filename>.png
  classification/<name>/{train,val,test}/
    0/<filename>.png
    1/<filename>.png
    2/<filename>.png    # subtype only
    3/<filename>.png    # subtype only
```

Each mask must match its image name and dimensions. Nonzero mask pixels are foreground. Keep the original numeric label mapping across splits. Segmentation images are read in grayscale and repeated over three channels after normalization. Classification images use RGB.

| Organ | Segmentation directories | Classification directories |
| --- | --- | --- |
| Breast | Breast, Breast_luminal, BUS-BRA, BUSI, BUSIS | Breast_and_BUS-BRA, BUSI, Breast_luminal |
| Cardiac | Cardiac, CAMUS | |
| Fetal | Fetal_Head, Fetal_HC | |
| Kidney | Kidney, KidneyUS | |
| Thyroid | Thyroid, DDTI | |
| Appendix | | Appendix |
| Liver | | Liver |

The paper describes 15 datasets. The [dataset registry](harmoe/tasks.py) lists 13 segmentation and 5 classification directories because some sources contribute to both tasks. Only `cls_Breast_luminal` has four classes.

**Existing splits.** Point `--data` to the directory containing both task folders. Run the audit before training.

```bash
python prepare_data.py --data data
```

**Original challenge train/val splits.** First arrange the images as above under `official/` with just `train` and `val`. The following optional command creates a fresh directory of symbolic links. It keeps the original validation set for testing, then holds out approximately one eighth of the training set for validation within each dataset and classification label. This gives approximately 7:1:2 overall for an 80:20 source split. Keep the source files in place. The seed controls an image-level split. Use existing split manifests when available, especially for grouped patient data.

```bash
python prepare_data.py --data official --split-to data --seed 42
```

The audit compares totals by target and organ with Table 1. The project copy contains 1,402 appendix images, while Table 1 lists 1,042. All available examples are retained. The other eight totals match. The original split membership cannot be inferred from aggregate counts.

## Training

```bash
python train.py --data data --weights weights/pytorch_model.bin --output runs/full
```

The [training script](train.py) uses a single device and writes the settings to `config.json`, per-epoch metrics to `metrics.jsonl` and the best validation model to `best.pt`. Each run needs a separate output directory. The validation score averages mean segmentation Dice and mean classification macro-F1. Test data are read only during separate evaluation.

For a four-step check from scratch with three heads, run the following commands.

```bash
python train.py --data data --datasets seg_BUSI cls_BUSI cls_Breast_luminal \
    --epochs 1 --steps 4 --batch-size 2 --workers 0 --output runs/check
python evaluate.py --data data --checkpoint runs/check/best.pt --split val
```

### Defaults and implementation choices

| Setting | Value |
| --- | --- |
| Backbone and resolution | ViT-B/16, 224 × 224 |
| MoE blocks (one-based) | 6, 9, 12 |
| Experts per block | 16 SwiGLU experts, hidden size 3072 |
| Candidate and active experts | 8 and 4 |
| Affinity matrices per block | Task 2 × 16, organ 7 × 16 |
| Training | AdamW, initial LR 0.0001, batch size 32, 100 epochs |
| Auxiliary loss coefficient | 0.01 |
| Full model size | 491,185,193 parameters with all heads |

<details>
<summary><strong>Implementation details beyond Table 2</strong></summary>

- **Sampling.** Each batch comes from one dataset sampled in proportion to the square root of its size. A source reshuffles when exhausted. Epoch length is the number of sources times the number of full batches in the largest source, with a minimum of one batch per source in the length calculation.
- **Routing.** The organ softmax uses temperature 1 by default (Eq. 5).
- **Loss.** For Eq. (7), this implementation uses equal parts binary cross-entropy and soft Dice for masks, and standard cross-entropy for classification. The auxiliary term at each stage is the number of experts times the dot product of normalized selection frequencies and mean pre-selection probabilities. We average across stages and MoE layers. Hard top-K1 indices block supervised gradients to the first router, so its affinity matrix learns through the first-stage balancing loss. Setting the auxiliary weight to zero removes this training signal.
- **Optimization.** The learning rate follows cosine decay to 0.000001. Weight decay is 0.05 and gradient norm is clipped at 1. The seed defaults to 42. GPU execution can vary across runs.

</details>

## Evaluation

```bash
python evaluate.py --data data --checkpoint runs/full/best.pt \
    --split test --routing --output runs/full/test.json
```

Use `--split val` for validation. The [evaluator](harmoe/evaluation.py) reports scores as fractions. Multiply by 100 to compare them with Table 3.

- **`datasets`** contains per-dataset scores. Segmentation uses per-image Dice and IoU at probability threshold 0.5. Classification uses accuracy, macro-F1 and ROC AUC (class 1 for binary, macro one-vs-rest for subtype). A missing class yields a null AUC.
- **`groups`** gives an unweighted mean across datasets for segmentation, binary classification and breast subtyping separately.
- **`selection_rate`** appears with `--routing`. It records the fraction of images selecting each expert by dataset, block and stage. For the default model, both stages use all 16 global expert IDs. Candidate rates sum to 8 and active rates sum to 4. Figure 3(b–c) displays only eight columns for the second stage.

## Ablations

Table 4 compares routing strategies and affinity priors. The three columns below show selected metrics from the paper in percent. To run each variant, set `--variant` during training, keep other settings fixed and give each run a distinct `--output`.

| Method | `--variant` | Seg. Dice ↑ | Binary AUC ↑ | Subtype F1 ↑ |
| :--- | :--- | ---: | ---: | ---: |
| ViT-MTL | `vit` | 83.99 | 80.62 | 19.62 |
| Flat routing | `flat` | 85.21 | 84.84 | 19.05 |
| Flat routing with both priors | `flat-affinity` | 87.24 | 94.28 | 32.17 |
| Hierarchical routing without priors | `hierarchical` | 86.94 | 91.35 | 35.95 |
| Hierarchical with task prior | `task` | 87.38 | 92.97 | 49.37 |
| Hierarchical with organ prior | `organ` | 87.35 | 92.38 | 51.73 |
| **HAR-MoE** | `full` | **88.33** | **95.09** | **58.12** |

Table 5 uses `--experts` values 8, 16, 32 and 64 with K1 = M/2 and K2 = M/4. Use `--aux-weight` values 0.1, 0.01, 0.001 or 0.0001 for the loss ablation. Larger models may require more GPU memory.

## Verification scope

The default model was checked with a four-step training run at batch size 32, validation over all 18 task directories, checkpoint reload and held-out evaluation. This verifies the pipeline. Full 100-epoch training, paper scores, active parameter counts and FLOPs have not been independently reproduced.
