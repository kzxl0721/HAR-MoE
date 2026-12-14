<h1 align="center">SPUR-MoE</h1>
<p align="center"><strong>Specialization-preserving and usage-aware routing for unified ultrasound analysis</strong></p>

<p align="center">
  Qingbo Kang<sup>†</sup>, Yajun Mu<sup>†</sup>, Yong Chen, Jun Gao, Ziyuan Qin, Qikui Zhu, Haina Zhao<sup>*</sup>, Kang Li<sup>*</sup><br>
  <sup>†</sup> Equal contribution &nbsp; · &nbsp; <sup>*</sup> Corresponding authors
</p>

<p align="center">
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#data">Data</a> ·
  <a href="#training">Training</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="SPUR-MoE/configs/paper.json">Configuration</a>
</p>

**SPUR-MoE** uses one vision Transformer for ultrasound segmentation, classification, detection and landmark localization. It learns from **18,885 task-specific samples across 23 cohorts and nine anatomical categories**. Each image activates four experts per sparse layer. The mix of shared and task-private experts can change from image to image.

![SPUR-MoE architecture with a shared ViT-B/16 encoder, task-specific heads, two-stage routing and training-time expert reactivation](SPUR-MoE/assets/overview.png)

*Figure 2 from the paper. The encoder routes each image at blocks 6, 9 and 12. All tokens from that image follow the same route within a block.*

## Method

An expert can be useful for one task even if it rarely runs across the whole dataset. SPUR-MoE uses task identity both to decide which experts an image can access and to judge whether an expert needs more training opportunities.

### Task-Bounded Hierarchical Expert Routing (TBHR)

Each sparse layer has 16 experts. Eight are shared across all four tasks, and each task owns two private experts.

1. **Build eight candidates.** The [router](SPUR-MoE/spur_moe/models/routing.py) keeps both private experts and selects six shared experts using the image and organ identity. A learned gate divides probability mass between the two groups.
2. **Execute four experts.** The router adds an image-, task- and organ-conditioned refinement score to each candidate’s log prior. The four highest scores determine which [experts](SPUR-MoE/spur_moe/models/experts.py) run. A softmax over those scores weights their outputs for residual aggregation.

Both private experts reach the second stage. An image can use zero, one or two of them.

### Usage-Triggered Expert Reactivation (UTER)

During training, [UTER](SPUR-MoE/spur_moe/models/uter.py) tracks how often each task actually executes each expert. After 2,000 warm-up steps, an expert qualifies for feedback only when its moving-average execution rate is below **2% for every task that can access it**.

A probability floor helps experts that rarely reach the candidate set. A ranking loss helps candidates that miss the final four by comparing their scores with the lowest selected score. The [training loop](SPUR-MoE/spur_moe/training.py) updates usage statistics after each optimizer step. Inference requires only the learned router and experts.

## Results

The paper reports the following results for the **four-task models** in Table 2. SPUR-MoE achieved the best score in this group on all seven metrics. Compared with HAR-MoE, it reduced landmark mean radial error (MRE) from **9.43 to 6.29 pixels**, a 33.3% reduction.

| Model | Seg. Dice ↑ | Seg. IoU ↑ | Cls. ACC ↑ | Cls. F1 ↑ | Cls. AUC ↑ | Box IoU ↑ | MRE ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-MTL | 83.64 | 73.92 | 79.03 | 75.26 | 81.37 | 70.69 | 9.20 |
| PLE | 88.75 | 80.51 | 90.82 | 87.77 | 93.59 | 79.72 | 7.15 |
| MH-MTL | 86.26 | 76.79 | 75.93 | 58.56 | 86.70 | 49.39 | 18.15 |
| M2DINO | 88.84 | 80.81 | 90.94 | 87.91 | 94.18 | 61.49 | 7.81 |
| FreqDINO++ | 88.72 | 80.56 | 91.63 | 88.30 | 93.80 | 72.98 | 7.69 |
| USTri-USGen | 85.33 | 75.19 | 89.93 | 85.79 | 92.62 | 58.20 | 6.55 |
| HAR-MoE | 88.17 | 79.82 | 90.91 | 87.28 | 93.29 | 77.42 | 9.43 |
| **SPUR-MoE** | **89.56** | **81.76** | **92.66** | **90.32** | **95.23** | **79.83** | **6.29** |

All scores are percentages except MRE, measured in pixels at 224 × 224. The classification columns cover the four binary cohorts. For **four-class breast cancer subtyping**, Table 3 reports 78.43% accuracy, 59.52% F1 and 73.92% AUC for SPUR-MoE.

![Six examples comparing segmentation masks, detection boxes and landmark locations across models, with SPUR-MoE in the rightmost column](SPUR-MoE/assets/predictions.png)

*Figure 3 from the paper. Dashed cyan outlines mark ground truth and solid orange outlines show predictions. For landmarks, circles mark annotations and crosses show predictions.*

<details>
<summary><strong>Ablations and expert utilization</strong> · Table 4 and Figures 4–5</summary>

Table 4 isolates the effects of TBHR and UTER with the original load-balancing loss disabled. The baseline uses the common-pool hierarchical router from HAR-MoE.

| Routing configuration | Dice (%) ↑ | Binary F1 (%) ↑ | Box IoU (%) ↑ | MRE (px) ↓ |
| :--- | ---: | ---: | ---: | ---: |
| Baseline | 88.34 | 87.97 | 77.86 | 8.32 |
| TBHR only | 88.72 | 89.83 | 77.96 | 6.82 |
| UTER only | 88.92 | 89.76 | 78.08 | 6.39 |
| **TBHR + UTER** | **89.56** | **90.32** | **79.83** | **6.29** |

![Execution rates by task at block 9 and differences in expert routing between tasks across blocks 6, 9 and 12](SPUR-MoE/assets/routing.png)

*Figure 4. With UTER, mean cross-task Jensen–Shannon divergence over shared experts rose from 0.184 to 0.227 bits. The tasks learned more distinct routing patterns.*

![Minimum private-expert execution rates and counts of low-use expert–block pairs with and without UTER](SPUR-MoE/assets/utilization.png)

*Figure 5. Across 48 expert–block pairs, UTER reduced the number used by fewer than 10% of images in every eligible task from six to one. The 10% cutoff is an analysis threshold. Training uses a 2% trigger.*

</details>

## Getting started

Use Python 3.10 or later. From the repository root, enter the `SPUR-MoE/` directory and run all subsequent commands there. Install matching PyTorch and torchvision builds for your hardware. The unit tests run on CPU without datasets or pretrained weights.

```bash
cd SPUR-MoE
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

For training, place the ImageNet-1K MAE state dictionary for `timm` model `vit_base_patch16_224.mae` at `vit_base_patch16_224/pytorch_model.bin`. The [encoder](SPUR-MoE/spur_moe/models/model.py) loads the backbone weights before replacing the three feed-forward layers. Paths in [paper.json](SPUR-MoE/configs/paper.json) are relative to `SPUR-MoE/`.

## Data

The benchmark combines UUSIC25 and FMC-UIA. The authors split the released training data into training and validation partitions and used the released validation data for testing. The [cohort registry](SPUR-MoE/spur_moe/data/cohorts.py) lists the expected counts, anatomical categories and prediction targets.

| Task | Source | Cohorts | Train | Validation | Test | Total |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Segmentation | UUSIC25 | 13 | 4,624 | 655 | 1,335 | 6,614 |
| Classification | UUSIC25 | 5 | 3,390 | 491 | 979 | 4,860 |
| Detection | FMC-UIA | 3 | 3,032 | 431 | 870 | 4,333 |
| Landmark localization | FMC-UIA | 2 | 2,154 | 307 | 617 | 3,078 |
| **Total** | | **23** | **13,200** | **1,884** | **3,801** | **18,885** |

Obtain the data under each source’s access terms. The four-class breast subtype cohort is private. This repository supplies the loaders and cohort metadata. Images, sample-level split assignments and trained checkpoints are excluded. Matching the counts alone cannot establish identical partitions.

### Directory layout

Replace `<split>` with `train`, `val` or `test`. Use the cohort name without its task prefix. For example, `seg_BUSI` maps to `datasets/segmentation/BUSI`.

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

| Task | Expected annotations |
| :--- | :--- |
| Segmentation | Grayscale masks with filenames matching the input images |
| Classification | One folder per class, with consistent names across splits. Labels follow lexicographic order |
| Detection | Pascal VOC XML files with matching filename stems. The loader selects the largest box |
| Landmarks | CSV columns `filename,x_1,y_1,...` with normalized coordinates for two or three points |

Check split counts and class names, then decode one sample from each cohort in each split.

```bash
python train.py --check-data
```

With the MAE weights in place, run one training step and one validation batch per cohort. This smoke test skips the test set and writes no checkpoints.

```bash
python train.py --smoke
```

## Training

Choose one launch command. The global batch size is 24, so two GPUs process up to 12 images each. The number of processes must divide the global batch size.

```bash
# Single process
python train.py --config configs/paper.json

# Two GPUs
torchrun --standalone --nproc_per_node=2 train.py --config configs/paper.json
```

| Setting | Main experiment |
| :--- | :--- |
| Encoder | ViT-B/16 at 224 × 224, MoE in blocks 6, 9 and 12 |
| Sampling | [Shuffled round-robin](SPUR-MoE/spur_moe/data/sampler.py) over 23 cohorts, one cohort per batch |
| Optimization | AdamW for 100 epochs, cosine decay from 1e-4 to 1e-6, seed 42 |
| Routing | 8 shared experts, 2 private experts per task, 8 candidates, 4 executed |
| Usage history | 2,000 warm-up steps, EMA decay 0.99, trigger threshold 0.02 |
| Objective | Learned task uncertainty, probability floor 0.0625, floor and ranking loss weights 0.01 each |

<details>
<summary><strong>Implementation notes and checkpoint selection</strong></summary>

- The [task heads](SPUR-MoE/spur_moe/models/heads.py) use a GroupNorm segmentation decoder with equal BCE and soft Dice weights, CLS-token classification with 0.05 label smoothing, dense box regression and heatmap-based landmark localization.
- The [augmentations](SPUR-MoE/spur_moe/data/transforms.py) transform boxes alongside images and preserve landmark order. Small cohorts repeat until the largest cohort completes an epoch. Final batches may be shorter.
- The optimizer uses weight decay 0.01 and clips the gradient norm at 1. The routing losses are averaged over layers with positive combined feedback. Distributed training pools feedback counts and execution events across ranks.
- The [validation score](SPUR-MoE/spur_moe/evaluation.py) averages one metric per cohort across all 23 cohorts. It uses segmentation Dice, classification macro-F1, box IoU and the fraction of landmarks within 10 pixels. The selected checkpoint is evaluated on the test split after training.

</details>

## Evaluation

Training creates a timestamped directory under `outputs/` containing `config.json`, `validation.jsonl`, the best validation checkpoint `best.pt` and the test report `test.json`.

To evaluate a saved checkpoint, replace `RUN` with the run directory name. The checkpoint contains the model configuration and weights, so evaluation can run without the original MAE file.

```bash
python evaluate.py outputs/RUN/best.pt --split test --batch-size 12
```

The command writes `best.test.json` beside the checkpoint. Use `--split val` for validation. The [evaluator](SPUR-MoE/spur_moe/evaluation.py) computes spatial metrics per image, averages them within each cohort and gives each cohort equal weight in the task mean. It reports binary classification and four-class subtyping separately.

**Reading the JSON reports.** Multiply fractional scores by 100 to compare them with the percentage columns above. MRE is already in pixels. AUC is `null` when a class is absent from the evaluated split.
