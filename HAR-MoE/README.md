# HAR-MoE

**Hierarchical Affinity-aware Routing Mixture-of-Experts for Unified Multi-Organ Ultrasound Analysis**

This PyTorch implementation covers the paper's segmentation and classification experiments on seven organs. Each image first selects candidate experts by task, then selects active experts by organ. All tokens from that image share the same route.

[中文复现说明](REPRODUCTION.zh-CN.md) · [Model](harmoe/model.py) · [Routing](harmoe/routing.py) · [Dataset registry](harmoe/tasks.py)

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

The paper describes 15 datasets. The project organizes its annotations into 13 segmentation and 5 classification directories, with some sources used in both tasks. Each directory has its own head. Only `cls_Breast_luminal` has four classes.

**Existing splits.** Point `--data` to the directory containing both task folders. Run the audit before training.

```bash
python prepare_data.py --data data
```

**Original challenge train/val splits.** First arrange the images as above under `official/` with just `train` and `val`. The following optional command creates a fresh directory of symbolic links. It keeps the original validation set for testing, then holds out approximately one eighth of the training set for validation within each dataset and classification label. This gives approximately 7:1:2 overall for an 80:20 source split. Keep the source files in place. The seed controls an image-level split. Use existing split manifests when available, especially for grouped patient data.

```bash
python prepare_data.py --data official --split-to data --seed 42
```

The audit compares totals by target and organ with Table 1. The project copy contains 1,402 appendix images, while Table 1 lists 1,042. All available examples are retained. The other eight totals match. The original split membership cannot be inferred from aggregate counts.

## Train and evaluate

```bash
python train.py --data data --weights weights/pytorch_model.bin --output runs/full
python evaluate.py --data data --checkpoint runs/full/best.pt \
    --split test --routing --output runs/full/test.json
```

Training uses a single device and writes the settings to `config.json`, per-epoch metrics to `metrics.jsonl` and the best validation model to `best.pt`. Each run needs a separate output directory. The validation score averages mean segmentation Dice and mean classification macro-F1. Test data are read only during separate evaluation. For a quick check with a smaller set of heads, run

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

The defaults follow Table 2. The following choices specify details left open in the paper.

- **Sampling.** Each batch comes from one dataset sampled in proportion to the square root of its size. A source reshuffles when exhausted. Epoch length is the number of sources times the number of full batches in the largest source, with a minimum of one batch per source in the length calculation.
- **Routing.** The routers pool all tokens, including CLS. Equations (3)–(6) use hard task top-K1, then organ softmax over those candidates with temperature 1. The K2 selected weights retain their candidate-set probabilities. The enclosing transformer block adds the residual once.
- **Loss.** Equation (7) uses equal parts binary cross-entropy and soft Dice for masks, and standard cross-entropy for classification. The auxiliary term at each stage is M times the dot product of normalized selection frequencies and mean pre-selection probabilities. We average across stages and MoE layers. Hard top-K1 indices block supervised gradients to the first router, so its affinity matrix learns through the first-stage balancing loss. Setting the auxiliary weight to zero removes this training signal.
- **Optimization.** The learning rate follows cosine decay to 0.000001. Weight decay is 0.05 and gradient norm is clipped at 1. The seed defaults to 42. GPU execution can vary across runs.

### Reading the evaluation report

`datasets` contains individual metrics. `groups` gives an unweighted mean over datasets within each Table 3 group. Values are fractions. Segmentation uses per-image Dice and IoU at probability threshold 0.5. Classification uses accuracy, macro-F1 and ROC AUC (class 1 for binary, macro one-vs-rest for subtype). A missing class yields a null AUC. With `--routing`, `selection_rate` records the fraction of images selecting each global expert by dataset, block and stage. Candidate and active rows sum to K1 and K2 respectively.

## Ablations

Keep all other settings fixed and change the following training flags. Give each run a distinct `--output`.

| Table 4 method | `--variant` |
| --- | --- |
| ViT-MTL | `vit` |
| Flat routing | `flat` |
| Flat routing with both priors | `flat-affinity` |
| Hierarchical routing without priors | `hierarchical` |
| Hierarchical with task prior | `task` |
| Hierarchical with organ prior | `organ` |
| HAR-MoE | `full` |

Table 5 uses `--experts` values 8, 16, 32 and 64 with K1 = M/2 and K2 = M/4. Use `--aux-weight` values 0.1, 0.01, 0.001 or 0.0001 for the loss ablation. Larger models may require more GPU memory.

## Verification scope

The default model was checked with a four-step training run at batch size 32, validation over all 18 task directories, checkpoint reload and held-out evaluation. This verifies the pipeline. Full 100-epoch training, paper scores, active parameter counts and FLOPs have not been independently reproduced.
