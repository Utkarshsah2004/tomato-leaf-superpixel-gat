# Colour-Weighted Superpixel Graph Learning with Texture-Aware Node Features for Tomato Leaf Disease Classification

**Author:** Utkarsh Sah

---

## Overview

Official experimental codebase for **Colour-Weighted Superpixel Graph Learning with Texture-Aware Node Features for Tomato Leaf Disease Classification**.

Each $128 \times 128$ RGB tomato leaf image ($16{,}384$ pixels) is oversegmented via **SLIC** ($K = 50, m = 10$) into $38\text{--}50$ superpixels ($>350\times$ spatial compression) connected as a 4-connected **Region Adjacency Graph (RAG)**. Across **18,835 leaf images** (**15,064 train / 3,771 held-out test**, 10 classes), we benchmark seven Graph Neural Network (GNN) architectures and demonstrate **modality decoupling**: encoding globally calibrated chromatic similarity on 1-D edge attributes ($\sigma_c = 0.113036$, median over all $1{,}321{,}371$ undirected training edges) while placing intra-superpixel luminance roughness $\mathrm{Std}(\mathrm{Gray}(S_i))$ inside 4-D node descriptors consistently outperforms unweighted binary RAGs, colour-only edge weighting, multiplicative joint colour–texture edge weighting, and 4-layer GCN–GAT hybrids.

---

## Benchmark Summary (Held-Out Test Set, $n = 3{,}771$, 100 Epochs)

| Model Architecture | Node / Edge Representation | Params | Test Acc (%) | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|
| 2-Layer GCN Baseline | 3-D RGB / Binary RAG | 269,834 | 75.31 | 0.7021 | 0.7461 |
| 4-Layer Hybrid GCN–GAT | 3-D RGB / Binary RAG | 2,376,202 | 86.45 | 0.8388 | 0.8643 |
| Edge-Augmented Hybrid ($p = 0.1$, He Init) | 3-D RGB / Bernoulli Edge-Aug | 1,323,530 | 88.15 | 0.8563 | 0.8798 |
| Binary-RAG GAT Baseline | 3-D RGB / Binary RAG | 1,069,066 | 90.59 | 0.8869 | 0.9060 |
| Colour-Weighted GAT | 3-D RGB / 1-D $w_{ij}^{\mathrm{col}}$ | 1,077,258 | 91.09 | 0.8951 | 0.9107 |
| Joint Colour+Texture Edge GAT | 3-D RGB / 1-D $w_{ij}^{\mathrm{joint}}$ | 1,077,258 | 89.95 | 0.8783 | 0.8977 |
| **Proposed Colour-Edge + Texture-Node GAT** | **4-D RGB+Std / 1-D $w_{ij}^{\mathrm{col}}$** | **1,079,306** | **92.73** | **0.9130** | **0.9270** |

### Five-Seed Deterministic Ablation (`Seeds: 42, 123, 2024, 3407, 9999`)

| GAT Configuration | Test Accuracy (Mean ± Std) | Macro F1 (Mean ± Std) | Weighted F1 (Mean ± Std) |
|---|---:|---:|---:|
| Binary-RAG GAT (3-D RGB) | 90.32 ± 0.61% | 0.8836 ± 0.0098 | 0.9025 ± 0.0067 |
| Colour-Weighted GAT (3-D RGB + $w_{ij}^{\mathrm{col}}$) | 88.60 ± 1.56% | 0.8636 ± 0.0186 | 0.8856 ± 0.0158 |
| Joint Colour+Texture Edge GAT (3-D RGB + $w_{ij}^{\mathrm{joint}}$) | 88.94 ± 1.76% | 0.8656 ± 0.0225 | 0.8887 ± 0.0182 |
| **Proposed Colour-Edge + Texture-Node GAT** | **91.42 ± 0.92%** | **0.8974 ± 0.0119** | **0.9138 ± 0.0093** |

---

## Repository Structure

```text
├── notebooks/
│   ├── BTech_proj.ipynb          # Dataset indexing, 128x128 normalization, SLIC (K=50) & 4-connected RAG construction
│   ├── Btech_Proj_2.ipynb        # GCN Baseline (75.31%), Binary-RAG GAT (90.59%), 4-Layer Hybrid GCN-GAT (86.45%)
│   ├── Btech3.ipynb              # Stochastic Edge-Augmented Hybrid GCN-GAT (p=0.1, He init -> 88.15%)
│   ├── Btech4.ipynb              # Global median sigma_c calibration (0.113036), Colour GAT, Joint-Edge GAT, Proposed Run A
│   ├── Btech5.ipynb              # 5-seed deterministic ablation across seeds {42, 123, 2024, 3407, 9999}
│   ├── Btech6.ipynb              # Final Seed-42 ColorTextureNodeGAT checkpoint (92.73% Acc, 0.9130 Macro F1) & error analysis
│   ├── Btech8.ipynb              # Consolidated experiment registry
│   ├── BtechforFig.ipynb         # Superpixel RAG & confusion matrix figure scripts
│   └── BtechForFIGURE.ipynb      # Manuscript visualization & baseline checkpoint verification
├── src/
│   ├── setup.py                  # Core PyTorch, PyG, scikit-image, and scikit-learn imports & environment setup
│   ├── preprocessing.py          # Dataset dataframe loader and 128x128 RGB normalization
│   ├── slic.py                   # SLIC superpixel segmentation wrapper (K=50, compactness=10)
│   └── Main.py                   # Dataset directory check
├── results/
│   └── multi_seed_results.csv    # Per-seed test metrics across all 20 deterministic GAT runs (4 models x 5 seeds)
└── requirements.txt
```
