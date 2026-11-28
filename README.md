# MolRuleLoss

Official code for **MolRuleLoss**: *Improving the accuracy and generalizability of molecular property regression models with a substructure-substitution-rule-informed framework* (*Chemical Science*, [10.1039/d6sc01813k](https://doi.org/10.1039/d6sc01813k)).

## Overview

Deep learning models for molecular property regression often struggle when generalizing to structurally novel or out-of-distribution (OOD) molecules. **MolRuleLoss** brings chemical domain knowledge directly into training by extracting substructure substitution rules (SSRs) from matched molecular pair analysis (MMPA) and constraining the model's partial derivatives with respect to substructure counts:

$$\mathcal{L} = \mathcal{L}_{\text{MSE}} + \lambda \, \mathcal{L}_{\text{rule}}, \qquad \frac{\partial \hat{y}}{\partial x_j} - \frac{\partial \hat{y}}{\partial x_i} \approx \Delta P_{i \to j}$$

where $x_i, x_j$ are the counts of substructures $i$ and $j$, and $\Delta P_{i \to j}$ is the property change associated with replacing substructure $i$ with $j$.

![MolRuleLoss Overview](image/overview.png)

On standard MoleculeNet benchmarks (Lipophilicity, ESOL, FreeSolv), adding MolRuleLoss consistently improves prediction accuracy across molecular representation backbones such as GEM and Uni-Mol. In an extreme OOD molecular weight extrapolation task (training on 160–600 Da and testing on >600 Da), partial derivative constraints enable accurate extrapolation where standard MSE-trained models fail.

![Benchmark Results](image/benchmark_results.png)

![Molecular Weight OOD Extrapolation](image/molecular_weight_ood.png)

## Repository Structure

```text
MolRuleLoss/
├── README.md
├── image/
│   ├── overview.png
│   ├── benchmark_results.png
│   └── molecular_weight_ood.png
├── weight/
│   └── regression.pth                 # Pretrained GEM (GeoGNN) encoder weights
├── data/
│   ├── lipophilicity/
│   │   ├── split.csv                  # 8:1:1 scaffold split (3,360 / 420 / 420)
│   │   ├── rules.csv                  # 21 MMPA substructure substitution rules
│   │   ├── vocabulary.json            # Substructure SMARTS vocabulary
│   │   └── geometry.pkl               # Precomputed 3D molecular geometry graphs
│   ├── esol/
│   │   ├── split.csv                  # 8:1:1 scaffold split (893 / 111 / 113)
│   │   ├── rules.csv                  # 40 MMPA substructure substitution rules
│   │   ├── vocabulary.json            # Substructure SMARTS vocabulary
│   │   └── geometry.pkl               # Precomputed 3D molecular geometry graphs
│   ├── freesolv/
│   │   ├── split.csv                  # 8:1:1 scaffold split (513 / 64 / 65)
│   │   ├── rules.csv                  # 65 MMPA substructure substitution rules
│   │   ├── vocabulary.json            # Substructure SMARTS vocabulary
│   │   └── geometry.pkl               # Precomputed 3D molecular geometry graphs
│   └── molecular_weight/
│       ├── chembl_molecular_weight.csv # ChEMBL 160–700 Da OOD split (>601 Da test)
│       └── meta_data.json             # Dataset normalization statistics
└── src/
    ├── GeoGNN.py                      # 3D geometric graph neural network (GEM)
    ├── utils.py                       # Random seed and file I/O helpers
    ├── lipophilicity.py               # GEM + MolRuleLoss on Lipophilicity
    ├── esol.py                        # GEM + MolRuleLoss on ESOL
    ├── freesolv.py                    # GEM + MolRuleLoss on FreeSolv
    └── molecular_weight.py            # Adaptive rule matrix learning on Molecular Weight OOD
```

## Environment Setup

Tested with Python 3.11, PyTorch 2.6/2.8, PyTorch Geometric 2.6, NumPy, pandas, and RDKit.

```bash
conda create -n molruleloss python=3.11 -y
conda activate molruleloss
# Install PyTorch matching your CUDA version (https://pytorch.org/)
pip install torch torch-geometric numpy pandas rdkit
```

## Reproduction

Run any experiment directly from the `src/` directory. Each script trains five independent random seeds (`1024–1028`), selects the best checkpoint per seed by validation RMSE, and prints per-seed and five-seed summary metrics (`mean ± std`). CUDA is used automatically when a GPU is available.

### 1. Lipophilicity (GEM + MolRuleLoss)

```bash
cd src
python lipophilicity.py
```

Reference five-seed results on NVIDIA A100 (seeds `1024–1028`):

| Partition | Molecules | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| Validation | 420 | `0.563 ± 0.008` | `0.427 ± 0.003` | `0.801 ± 0.006` |
| **Test** | 420 | **`0.580 ± 0.012`** | **`0.440 ± 0.012`** | **`0.698 ± 0.013`** |

### 2. ESOL (GEM + MolRuleLoss)

```bash
cd src
python esol.py
```

Reference five-seed results on NVIDIA A100 (seeds `1024–1028`):

| Partition | Molecules | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| Validation | 111 | `0.832 ± 0.043` | `0.675 ± 0.037` | `0.849 ± 0.016` |
| **Test** | 113 | **`0.778 ± 0.034`** | **`0.576 ± 0.028`** | **`0.827 ± 0.015`** |

### 3. FreeSolv (GEM + MolRuleLoss)

```bash
cd src
python freesolv.py
```

Reference five-seed results on NVIDIA A100 (seeds `1024–1028`):

| Partition | Molecules | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| Validation | 64 | `3.620 ± 0.142` | `2.718 ± 0.117` | `0.566 ± 0.034` |
| **Test** | 65 | **`1.261 ± 0.198`** | **`0.924 ± 0.129`** | **`0.813 ± 0.061`** |

### 4. Molecular Weight OOD (Adaptive Rule Matrix)

This experiment predicts molecular weight from 12 explicit-hydrogen element counts (`H, C, O, N, F, S, Cl, Br, P, I, B, Si`) while jointly learning a `12 × 12` pairwise partial-derivative rule matrix directly from the training data (`≤ 601 Da`) and evaluating extrapolation on OOD molecules (`> 601 Da`).

```bash
cd src
python molecular_weight.py
```

Reference five-seed results (seeds `1024–1028`, 2,000 epochs):

| Partition | Molecules | RMSE (Da) | MAE (Da) | R² |
|---|---:|---:|---:|---:|
| Train (≤ 601 Da) | 1,654 | `0.014 ± 0.008` | `0.007 ± 0.005` | `1.000` |
| Validation (≤ 601 Da) | 546 | `0.011 ± 0.006` | `0.007 ± 0.004` | `1.000` |
| **OOD Test (> 601 Da)** | 500 | **`0.074 ± 0.071`** | **`0.036 ± 0.021`** | **`1.000`** |

The learned pairwise derivative matrix recovers the true atomic-mass difference matrix with Pearson correlation `r = 0.9999`.

## Citation

If you find this repository helpful, please cite our paper:

```bibtex
@article{molruleloss2026,
  title   = {Improving the accuracy and generalizability of molecular property regression models with a substructure-substitution-rule-informed framework},
  journal = {Chemical Science},
  year    = {2026},
  doi     = {10.1039/d6sc01813k}
}
```
