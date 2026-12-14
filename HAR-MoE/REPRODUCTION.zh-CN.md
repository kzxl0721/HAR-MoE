# HAR-MoE 复现说明

本仓库对应论文《HAR-MoE: Hierarchical Affinity-aware Routing Mixture-of-Experts for Unified Multi-Organ Ultrasound Analysis》。代码覆盖分割、二分类和乳腺亚型四分类，后两者共享分类任务编号。实验脚本仅包含论文中的任务与路由变体。

## 快速开始

建议使用 Python 3.10 和适配本机 CUDA 的 PyTorch。以下命令在仓库根目录运行，假设 `data/` 已包含原有的三个数据划分，`weights/pytorch_model.bin` 为单独获取的 [ViT-B/16 MAE 权重](https://huggingface.co/timm/vit_base_patch16_224.mae)。可以把路径替换为本机已有目录，无需复制数据。省略 `--weights` 时从头训练。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python prepare_data.py --data data
python train.py --data data --weights weights/pytorch_model.bin --output runs/full
python evaluate.py --data data --checkpoint runs/full/best.pt --routing --output runs/full/test.json
```

默认单卡训练。每轮结束后，先分别计算各分割目录的平均 Dice 和各分类目录的平均宏 F1，再将这两项等权平均，用于选择最佳模型。测试集只在独立评估时使用。英文 [README](README.md) 列出了目录格式、快速检查命令和全部消融参数。

## 论文与实现对照

| 论文位置 | 代码 | 对应内容 |
| --- | --- | --- |
| 第 2.1 节、表 2 | [model.py](harmoe/model.py) | ViT-B/16，224 × 224，在第 6、9、12 个块替换 FFN |
| 公式（1）至（4） | [routing.py](harmoe/routing.py) | 图像级平均池化、两个独立 MLP、任务和器官亲和矩阵 |
| 公式（5）至（6） | [routing.py](harmoe/routing.py)、[model.py](harmoe/model.py) | 仅在 8 个候选中计算 softmax，保留前 4 个门控值，经 SwiGLU 专家加权后加一次残差 |
| 公式（7） | [train.py](train.py)、[model.py](harmoe/model.py) | 单批次单数据集，分割使用 BCE 和软 Dice 各一半，分类使用交叉熵，负载均衡系数为 0.01 |
| 第 3.1 节、表 1 | [tasks.py](harmoe/tasks.py)、[prepare_data.py](prepare_data.py) | 任务与器官映射、数据划分与计数核对 |
| 表 3、图 3 | [evaluate.py](evaluate.py)、[evaluation.py](harmoe/evaluation.py) | 按分割、二分类、亚型分组，另可导出每层每个专家的入选频率 |
| 表 4、表 5 | [train.py](train.py) | 通过 `--variant`、`--experts`、`--aux-weight` 分别指定路由、专家规模与正则系数 |

## 复现边界

- **数据口径**。论文提到 15 个数据集。现有代码按任务划分为 13 个分割目录和 5 个分类目录，部分数据源跨任务复用。18 个目录各有一个输出头，路由只区分 2 类任务和 7 个器官。默认模型共 491,185,193 个参数，与表 5 的 491M 相符。
- **样本差异**。原项目的阑尾分类训练、验证、测试集分别有 978、142、282 个样本，共 1,402 个。表 1 记录为 1,042 个。代码保留全部样本，在核对时给出提醒。其余 8 个分组的合计与表 1 一致。
- **划分方式**。已有 `train/val/test` 时直接使用。仅有原始 `train/val` 时，可运行 `python prepare_data.py --data official --split-to data --seed 42`，通过符号链接将原验证集作为测试集，在原训练集按目录和分类标签划出约 1/8 作为验证集。该工具按图像划分，不能保证患者互斥或还原历史样本名单。
- **版本取舍**。原项目后期脚本将两阶段分数相乘并再次归一化，也有共享输出头的版本。本仓库按照公式（5）和（6）保留候选集合内的概率，输出头参考早期 16 专家实验。该实验记录的批大小为 16，本仓库按表 2 采用 32。
- **论文未给出的细节**。温度取 1，数据集采样权重为样本数的平方根，学习率采用余弦退火，最低为 0.000001。负载均衡损失按阶段分别计算，再在阶段和层之间取均值。由于硬 Top-K 的索引不可导，第一阶段依靠自身的负载均衡项更新。分割指标逐图计算，各目录在组内等权平均。以上实现约定会影响结果。
- **验证范围**。已在 V100 上用原有 ViT 权重和实际数据完成 4 步训练、完整验证、重新加载及测试集评估。尚未重新训练 100 轮，也未独立验证论文报告的性能、激活参数量和 FLOPs。
