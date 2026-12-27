# HRFNet

<div align="center">
<img src="https://github.com/JiaQ-Zhang/HRFNet/blob/main/workflow.jpg" width=603 />
</div>



HRFNet (Hyperspectral-RGB Fusion Network) is a deep learning model for rapid, non-destructive quality classification of agricultural products. The model fuses hyperspectral and RGB image information to combine composition-related spectral responses with appearance-related visual features.
Using tobacco leaves as a representative agricultural product, 94,500 paired hyperspectral-RGB image patches were constructed from 378 samples. PCA was applied to reduce the original 480-band hyperspectral input, with 30 principal components selected for the final model. HRFNet achieved 95.97% overall accuracy, 95.53% average accuracy, and a Cohen’s kappa coefficient of 93.70%, outperforming hyperspectral-only and RGB-only baselines.

**HRFNet** is a hyperspectral–RGB fusion network for non-destructive classification of six tobacco leaf quality indicators: color, maturity, structure, leaf body, oil grade, and chroma. The hyperspectral branch extracts spectral-spatial features with multi-scale convolution, residual blocks, and channel attention. The RGB branch processes a three-band composite view with a Transformer encoder. The two 256-dimensional features are fused for classification.

This repository contains the code and the result tables for the paper:

> *Deep learning-based Hyperspectral-RGB image fusion for non-destructive classification of six quality indicators in tobacco leaves* (Manuscript number: JSFA-26-5448).

The dataset (378 leaves from 48 production sites in Henan Province, China) is not included in this repository and is available from the authors on request.



## Repository layout

```
HRFNet/
├── pipeline/                  # Main data pipeline
│   ├── 1数据处理.py             # Label generation (group averaging, score-interval mapping)
│   ├── 2按任务切分与PCA.py      # Patch extraction, per-leaf 7:2:1 split, training-only PCA
│   ├── 3模型训练.py             # Training script
│   └── model.py               # HRFNet model definition (2,555,891 parameters)
├── experiments/               # Scripts and result tables for every experiment in the paper
│   ├── common/                # Shared training and metric modules
│   ├── 1_six_task_training/   # Main six-task experiment (Table 1)
│   ├── 2_pca_sweep/           # PCA component sweep, k = 20–60 (Table S8)
│   ├── 3_ablation/            # A0–A8 ablation study (Tables 2 and 3)
│   ├── 4_repeated_runs/       # Ten repeated runs of the oil-grade model
│   └── 5_baselines/           # Dual-ResNet18 / Dual-CNN-ViT / Dual-Cross-Attention / RF / SVM (Table S9)
├── evaluations/               # Analysis scripts for the generalization and leakage evaluations
│   ├── 1_partitioning/        # Within-leaf split, whole-leaf split, group-level split (Table S10)
│   ├── 2_heldout_sites/       # Held-out-site evaluation (Table S11)
│   ├── 3_label_table/         # Revised scoring-interval table (Table S1)
│   ├── 4_registration/        # RGB–HSI registration measurement
│   └── 5_early_fusion/        # Early-fusion control (work in progress)
└── checkpoints/               # Best model weights of the six main tasks (not committed, see below)
```

## Environment

- Python 3.11.0
- PyTorch 2.11.0 (CUDA, bfloat16 mixed precision)
- GPU used in the paper: NVIDIA RTX 5090 D

Install the dependencies with:

```bash
pip install -r requirements.txt
```

## Data

The raw hyperspectral and RGB data are **not included** in this repository and are available from the authors on request. The pipeline expects the following inputs:

- Hyperspectral reflectance cubes (480 bands, 396.66–1004.11 nm, 16-bit, stored scaled by 10⁴)
- RGB composite images (three VNIR bands at 650 nm, 550 nm and 450 nm assigned to R, G, B)
- A label file `样本索引与标签.csv` containing, for each leaf, its sample ID and the six indicator labels

## Quick start

1. Edit the data paths at the top of each script. The current paths point to the authors' local drive (`F:\YMH\...`). Change `DATA_ROOT` / `INDEX_PATH` / `OUTPUT` variables to your own folders.
2. Run the pipeline in order:

```bash
python pipeline/1数据处理.py          # generate labels
python pipeline/2按任务切分与PCA.py   # extract patches and apply training-only PCA
python pipeline/3模型训练.py          # train HRFNet (six tasks)
```

3. The training configuration (AdamW, learning rate 1e-3, weight decay 1e-4, batch size 512, cosine schedule with T_max = 100, early stopping on validation macro-F1, seed 42) is defined in `pipeline/3模型训练.py`.

## Reproducing the paper results

| Paper table/figure | Result file | Produced by |
|---|---|---|
| Table 1 (six tasks) | `experiments/1_six_task_training/逐任务指标.csv`, `逐类指标.csv` | `run_6tasks.py`, `compute_metrics.py` |
| Table 2 (ablation) | `experiments/3_ablation/消融实验结果.csv` | `run_ablation.py`, `summarize_ablation.py` |
| Table 3 (significance) | `experiments/3_ablation/消融实验显著性检验.xlsx` (from `消融实验逐seed.csv`) | paired t-test, df = 4 |
| Table S1 (scoring intervals) | `evaluations/3_label_table/表S1_修订评分区间.csv` | `build_S1_from_pipeline.py` |
| Table S8 (PCA sweep) | `experiments/2_pca_sweep/六任务pca池化结果_含时间.csv` | `run_pca_sweep.py`, `summarize_pca_pooled.py` |
| Table S9 (baselines) | `experiments/5_baselines/对比实验结果.csv` | `run_comparison.py`, `run_rf_svm.py` |
| Table S10 (whole-leaf split) | `evaluations/1_partitioning/叶片级划分结果.csv` | `build_leaf_split_data.py`, `run_leaf_split.py` |
| Table S11 (held-out sites) | `evaluations/2_heldout_sites/留出产地评估结果.csv` | `build_site_cv_data.py`, `run_site_cv.py` |
| 10 repeated runs | `experiments/4_repeated_runs/重复实验均值方差.csv` | `run_repeated.py` |

## Model checkpoints

The trained model weights are not committed to this repository. The best checkpoints of the six main tasks and the checkpoints of the ablation, sweep, and repeated-run experiments are available from the authors on request.

## Notes

- `evaluations/5_early_fusion/` contains the early-fusion control (EarlyFusionCNN) that is still work in progress.
- All sites are identified by anonymized numeric codes. No real site names appear in this repository.
- Evaluation convention: per-class ACC equals recall; task-level ACC is the pooled (micro) accuracy; macro-P/R/F1 are unweighted class means; Cohen's κ is computed from the pooled confusion matrix, so κ ≤ ACC always holds.








# Installation
## Install Python

Python 3.11.14 is recommended.

[python](https://www.python.org)


## Install dependent packages

Install the required packages using:

pip install -r requirements.txt





# Contact

Jiaqi Zhang:2025920495@stu.haut.edu.cn
