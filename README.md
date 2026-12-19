# Modality Allocation in Superpixel Graph Attention Networks: Separating Chromatic Edge Priors from Texture Node Descriptors for Tomato Leaf Disease Classification

**Author:** Utkarsh Sah

---

## Overview

Official experimental codebase and statistical verification archive for **Modality Allocation in Superpixel Graph Attention Networks: Separating Chromatic Edge Priors from Texture Node Descriptors for Tomato Leaf Disease Classification**.

Each $128 \times 128$ RGB tomato leaf image ($16{,}384$ pixels) is oversegmented via **SLIC** ($K = 50, m = 10$, `start_label=0`) into $38\text{--}50$ contiguous superpixels ($>350\times$ spatial compression) connected as a 4-connected **Region Adjacency Graph (RAG)**. Across **18,835 leaf images** (**15,064 train / 3,771 held-out test**, 10 classes), we conduct a controlled investigation of **modality allocation** across seven Graph Neural Network (GNN) architectures:

- Lean 2-layer multi-head GATs substantially outperform 2-layer GCNs and $2.20\times$ larger 4-layer sequential GCN–GAT hybrids on compact $\sim$41-node leaf RAGs.
- Calibrating the Gaussian chromatic bandwidth strictly from the empirical median across all $1{,}321{,}371$ undirected training RAG edges ($\sigma_c = 0.113036$, zero test leakage) shows that scalar edge weighting alone on 3-D RGB nodes ($88.60 \pm 1.56\%$) or multiplicative colour–texture edge weighting ($88.94 \pm 1.76\%$) over-attenuates cross-lesion message passing and increases multi-seed variance.
- Separating chromatic boundary affinity onto 1-D edge weights ($w_{ij}^{\mathrm{col}}$) while placing intra-superpixel grayscale roughness $\mathrm{Std}(\mathrm{Gray}(S_i))$ inside 4-D node features (`[R, G, B, Std(Gray)]`) restores stability with $+0.96\%$ parameter overhead ($1{,}079{,}306$ parameters), achieving **91.42 ± 0.92%** test accuracy (**0.8974 ± 0.0119** Macro F1) across five strictly deterministic seeds and outperforming every GAT baseline on all $5/5$ seeds.

---

## Two Experimental Regimes & Transparent Seed-42 Protocol Note

To prevent any ambiguity when inspecting the archived notebooks and CSV logs, the repository distinguishes two execution regimes:

1. **Regime 1 — Strictly Deterministic Five-Seed GAT Ablation (`notebooks/Btech5.ipynb`, `results/multi_seed_results.csv`):**
   - Evaluates all four GAT configurations (`E4-Det` to `E7-Det`) across seeds `{42, 123, 2024, 3407, 9999}` with strict CUDA/cuDNN determinism enforced (`torch.backends.cudnn.deterministic = True`, `cudnn.benchmark = False`) and `set_seed(s)` called immediately prior to both `DataLoader(..., shuffle=True)` construction and weight initialization.
   - **All primary statistical claims, 95% confidence intervals, $t$-tests, and Cohen's $d_z$ effect sizes in the paper come exclusively from Regime 1.** Under Regime 1, `E7-Det` achieves **91.42 ± 0.92%** mean accuracy (**91.81%** on deterministic Seed 42; **92.55%** peak on deterministic Seed 123).
2. **Regime 2 — Single-Run Seven-Architecture Cross-Family Benchmark & Saved Diagnostic Checkpoint (`notebooks/Btech_Proj_2.ipynb`, `Btech3.ipynb`, `Btech4.ipynb`, `Btech6.ipynb`):**
   - Executed under PyTorch's default fast non-deterministic cuDNN atomic reduction kernels (`cudnn.deterministic = False`) to compare GCN, 4-layer Hybrid GCN–GAT cascades, and GAT variants, and to serialize a final checkpoint (`ColorTextureNodeGAT_seed42_final.pth` in `Btech6.ipynb`) for 10-class confusion-matrix diagnostics.
   - In `Btech6.ipynb`, `SEED = 42` was applied after `DataLoader` instantiation without `cudnn.deterministic = True` (producing a different mini-batch shuffle stream and non-deterministic GPU atomic accumulation), yielding **92.73%** test accuracy (**0.9130** Macro F1; consistent with the earlier unseeded run in `Btech4.ipynb` at **92.55%** / **0.9091** Macro F1).

---

## Primary Results: Strictly Deterministic Five-Seed GAT Ablation (Regime 1)

Exact float64 metrics from `results/multi_seed_results.csv` (`Seeds: 42, 123, 2024, 3407, 9999`; sample SD with `ddof=1`):

| Deterministic GAT Configuration | Params | Test Loss | Test Acc (%) | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| `E4-Det`: Binary-RAG GAT (3-D RGB, binary edges) | 1,069,066 | 0.2884 ± 0.0131 | 90.32 ± 0.61 | 0.8836 ± 0.0098 | 0.9025 ± 0.0067 |
| `E5-Det`: Colour-Edge GAT (3-D RGB, 1-D $w_{ij}^{\mathrm{col}}$) | 1,077,258 | 0.3299 ± 0.0541 | 88.60 ± 1.56 | 0.8636 ± 0.0186 | 0.8856 ± 0.0158 |
| `E6-Det`: Joint-Edge GAT (3-D RGB, 1-D $w_{ij}^{\mathrm{joint}}$) | 1,077,258 | 0.3229 ± 0.0568 | 88.94 ± 1.76 | 0.8656 ± 0.0225 | 0.8887 ± 0.0182 |
| **`E7-Det`: Proposed Col-Edge + Tex-Node GAT** | **1,079,306** | **0.2404 ± 0.0288** | **91.42 ± 0.92** | **0.8974 ± 0.0119** | **0.9138 ± 0.0093** |

### Exact Paired Hypothesis Tests (`E7-Det` minus Baseline, $n = 5, \nu = 4$)

Reproducible directly via `python src/compute_statistics.py` (saved in `results/paired_statistical_tests.csv`):

| Paired Comparison | Metric | Mean Diff ($\bar{\Delta} \pm s_\Delta$) | 95% CI ($\nu = 4$) | $t$-stat | Two-Sided $p$ | Cohen's $d_z$ | Seed Wins |
|---|---|---:|---:|---:|---:|---:|---:|
| `E7-Det` vs. `E4-Det` (Binary-RAG) | Accuracy (%) | +1.10 ± 0.60 | [+0.36, +1.84] | +4.11 | 0.0147 | +1.84 | 5/5 |
| `E7-Det` vs. `E4-Det` (Binary-RAG) | Macro F1 | +0.0138 ± 0.0060 | [+0.0063, +0.0213] | +5.10 | 0.0070 | +2.28 | 5/5 |
| `E7-Det` vs. `E4-Det` (Binary-RAG) | Weighted F1 | +0.0112 ± 0.0054 | [+0.0045, +0.0179] | +4.66 | 0.0096 | +2.08 | 5/5 |
| `E7-Det` vs. `E5-Det` (Colour-Edge) | Accuracy (%) | +2.82 ± 0.72 | [+1.93, +3.71] | +8.82 | 0.00091 | +3.95 | 5/5 |
| `E7-Det` vs. `E5-Det` (Colour-Edge) | Macro F1 | +0.0338 ± 0.0075 | [+0.0245, +0.0431] | +10.07 | 0.00055 | +4.50 | 5/5 |
| `E7-Det` vs. `E6-Det` (Joint-Edge) | Accuracy (%) | +2.48 ± 1.28 | [+0.89, +4.08] | +4.32 | 0.0124 | +1.93 | 5/5 |
| `E7-Det` vs. `E6-Det` (Joint-Edge) | Macro F1 | +0.0318 ± 0.0157 | [+0.0123, +0.0512] | +4.54 | 0.0105 | +2.03 | 5/5 |

---

## Seven-Architecture Cross-Family Benchmark (Regime 2, Single-Run)

| ID | Model Architecture | Node / Edge Representation | Params | Test Acc (%) | Macro F1 | Weighted F1 |
|---|---|---|---:|---:|---:|---:|
| E1 | 2-Layer GCN Baseline | 3-D RGB / Binary RAG | 269,834 | 75.31 | 0.7021 | 0.7461 |
| E2 | 4-Layer Hybrid GCN–GAT | 3-D RGB / Binary RAG | 2,376,202 | 86.45 | 0.8388 | 0.8643 |
| E3 | Edge-Augmented Hybrid ($p = 0.1$, He Init) | 3-D RGB / Bernoulli Edge-Aug | 1,323,530 | 88.15 | 0.8563 | 0.8798 |
| E4 | Binary-RAG GAT Baseline | 3-D RGB / Binary RAG | 1,069,066 | 90.59 | 0.8869 | 0.9060 |
| E5 | Colour-Edge GAT | 3-D RGB / 1-D $w_{ij}^{\mathrm{col}}$ | 1,077,258 | 91.09 | 0.8951 | 0.9107 |
| E6 | Joint Colour+Texture Edge GAT | 3-D RGB / 1-D $w_{ij}^{\mathrm{joint}}$ | 1,077,258 | 89.95 | 0.8783 | 0.8977 |
| **E7-Diag** | **Col-Edge + Tex-Node GAT (Diagnostic Checkpoint)** | **4-D RGB+Std / 1-D $w_{ij}^{\mathrm{col}}$** | **1,079,306** | **92.73** | **0.9130** | **0.9270** |

---

## Dataset Configuration & Reproducibility Setup

### 1. Environment Installation

```bash
pip install -r requirements.txt
```

### 2. Portable Dataset Path (`TOMATO_DATA_DIR`)

Place the 10-class PlantVillage Tomato Leaf Disease split (`15,064` training images under `train/` and `3,771` test images under `test/`) in `./data/Tomato Leaf Disease`, or point `TOMATO_DATA_DIR` (or `--data-dir`) to any custom directory:

```bash
# Linux / macOS
export TOMATO_DATA_DIR="/path/to/Tomato Leaf Disease"
python src/Main.py

# Windows PowerShell
$env:TOMATO_DATA_DIR = "C:\path\to\Tomato Leaf Disease"
python src/Main.py
```

Expected fixed 80% / 20% class counts verified by `src/Main.py`:

| ID | Class Subdirectory | Train | Test | Total |
|---:|---|---:|---:|---:|
| 0 | `Tomato___Bacterial_spot` | 1,701 | 426 | 2,127 |
| 1 | `Tomato___Early_blight` | 800 | 200 | 1,000 |
| 2 | `Tomato___Late_blight` | 1,527 | 382 | 1,909 |
| 3 | `Tomato___Leaf_Mold` | 800 | 200 | 1,000 |
| 4 | `Tomato___Septoria_leaf_spot` | 1,416 | 355 | 1,771 |
| 5 | `Tomato___Spider_mites Two-spotted_spider_mite` | 1,340 | 336 | 1,676 |
| 6 | `Tomato___Target_Spot` | 1,123 | 281 | 1,404 |
| 7 | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | 4,285 | 1,072 | 5,357 |
| 8 | `Tomato___Tomato_mosaic_virus` | 800 | 200 | 1,000 |
| 9 | `Tomato___healthy` | 1,272 | 319 | 1,591 |
| **Total** | **10 Classes** | **15,064** | **3,771** | **18,835** |

*(Note: The archived notebooks in `notebooks/` preserve the exact executed cells and original outputs from the workstation experiments for audit provenance; when re-executing a notebook on a different machine, update `INPUT_DIR` in its first configuration cell or import `get_data_dir()` from `src/setup.py`.)*

### 3. Reproducing All Five-Seed Paired Statistical Tests

```bash
python src/compute_statistics.py
```

---

## Repository Structure

```text
├── notebooks/
│   ├── BTech_proj.ipynb          # Dataset indexing, 128x128 scaling, SLIC (K=50) & 4-connected RAG construction
│   ├── Btech_Proj_2.ipynb        # Regime 2: GCN (75.31%), Binary-RAG GAT (90.59%), 4-Layer Hybrid GCN-GAT (86.45%)
│   ├── Btech3.ipynb              # Regime 2: Edge-Augmented Hybrid GCN-GAT (p=0.1, He init -> 88.15%)
│   ├── Btech4.ipynb              # Median sigma_c calibration (0.113036), Colour GAT, Joint-Edge GAT, Proposed Run A (92.55%)
│   ├── Btech5.ipynb              # Regime 1: Strictly deterministic 5-seed GAT ablation (cudnn.deterministic=True)
│   ├── Btech6.ipynb              # Regime 2: Saved diagnostic checkpoint E7-Diag (92.73% Acc, 0.9130 Macro F1) & error table
│   ├── Btech8.ipynb              # Consolidated experiment registry
│   ├── BtechforFig.ipynb         # Superpixel RAG & confusion matrix figure generation
│   └── BtechForFIGURE.ipynb      # Cross-model visualization & baseline checkpoint audit
├── src/
│   ├── setup.py                  # Portable TOMATO_DATA_DIR resolver & deterministic PyTorch/cuDNN seeding
│   ├── preprocessing.py          # Portable 10-class train/test DataFrame loader & 128x128 RGB preprocessing
│   ├── slic.py                   # SLIC superpixel RAG builder, 4-D texture node extractor & median sigma_c calibration
│   ├── Main.py                   # CLI dataset verification entrypoint (--data-dir / $TOMATO_DATA_DIR)
│   └── compute_statistics.py     # Exact float64 5-seed paired t-test, 95% CI & Cohen's d_z verification script
├── results/
│   ├── multi_seed_results.csv        # Raw per-seed test metrics across all 20 deterministic GAT runs (4 models x 5 seeds)
│   └── paired_statistical_tests.csv  # Programmatically generated paired t-tests, 95% CIs, p-values, and Cohen's d_z
└── requirements.txt
```
