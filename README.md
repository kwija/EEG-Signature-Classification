<p align="center">
  <img src="figures/pipeline_overview.png" alt="EEG Signature Classification Pipeline" width="700"/>
</p>

<h1 align="center">🧠 EEG Classification via Path Signatures</h1>

<p align="center">
  <em>Detecting Chronic Alcoholism from EEG Signals using Path Signature Features</em>
</p>

<p align="center">
  <strong>Author:</strong> KHOUAJA Ahmed
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=flat&logo=python" alt="Python"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.3%2B-orange?style=flat&logo=scikit-learn" alt="sklearn"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat" alt="License"/>
</p>

---

## 📋 Overview

This project applies **Path Signatures** — a powerful mathematical tool from rough path theory — to classify EEG (electroencephalogram) signals for **chronic alcoholism detection**.

Path signatures provide a rich, mathematically principled representation of multivariate time series that captures **nonlinear temporal interactions** between EEG channels, outperforming classical statistical baselines especially in constrained sensor configurations.

### Key Highlights

- 🔬 **Rigorous anti-leakage protocol**: `StratifiedGroupKFold` ensures no subject appears in both train and test sets
- 🎯 **Subject-level evaluation**: Probabilities are aggregated per subject before computing AUC, reflecting realistic clinical decision-making
- 🔄 **Nested cross-validation**: Hyperparameter `C` is tuned on inner folds only — no information leakage
- 📊 **Fair comparison**: Same protocol applied to 4 configurations (Baseline/Signature × 10/64 channels)
- 📈 **Ablation studies**: Impact of time-augmentation and truncation order quantified

---

## 📊 Results

<p align="center">
  <img src="figures/results_comparison.png" alt="Results Comparison" width="600"/>
</p>

| Method | AUC (mean ± std) | Accuracy (mean ± std) |
|:---:|:---:|:---:|
| Baseline 10ch | 0.705 ± 0.123 | 0.663 ± 0.103 |
| **Signature 10ch** | **0.746 ± 0.112** | **0.705 ± 0.105** |
| Baseline 64ch | 0.729 ± 0.121 | 0.697 ± 0.104 |
| Signature 64ch | 0.731 ± 0.101 | 0.672 ± 0.101 |

> **Key Finding**: Signatures provide the largest improvement in the **constrained regime (10 channels)**, achieving +0.041 AUC over the statistical baseline. This demonstrates the ability of path signatures to extract richer information from limited sensor configurations — a particularly valuable property for portable/low-cost EEG devices.

### Ablation Results

| Configuration | AUC |
|:---|:---:|
| Order 2, Time-aug ✅ (reference) | 0.731 |
| Order 2, Time-aug ❌ | 0.682 (Δ = −0.049) |
| Order 3, Time-aug ✅ | 0.688 (Δ = −0.043) |

Time-augmentation is the **most impactful component**, encoding temporal position explicitly into the signature representation.

---

## 🗂️ Repository Structure

```
EEG-Signature-Classification/
├── README.md                   # This file
├── requirements.txt            # Python dependencies
├── .gitignore                  # Git ignore rules
│
├── src/                        # Modular source code
│   ├── __init__.py
│   ├── config.py               # Constants & configuration
│   ├── data_loader.py          # Dataset download, indexing & parsing
│   ├── features.py             # Baseline & signature feature extraction
│   ├── evaluation.py           # Nested CV evaluation pipeline
│   └── visualization.py        # Plotting utilities
│
├── notebooks/                  # Jupyter notebooks
│   └── EEG_Signature_Classification.ipynb
│
├── docs/                       # Academic report
│   └── Rapport_Projet_Signature_KHOUAJA_Ahmed.pdf
│
└── figures/                    # Generated figures
    ├── pipeline_overview.png
    └── results_comparison.png
```

---

## 🔧 Installation

```bash
# Clone the repository
git clone https://github.com/kwija/EEG-Signature-Classification.git
cd EEG-Signature-Classification

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

### Quick Start with the Notebook

Open and run the Jupyter notebook for a complete walkthrough:

```bash
jupyter notebook notebooks/EEG_Signature_Classification.ipynb
```

### Using the Modular API

```python
from src.data_loader import download_uci_eeg, load_dataset
from src.features import extract_baseline, compute_signature
from src.evaluation import create_splits, evaluate_nested

# 1. Download dataset (automatic)
download_uci_eeg()

# 2. Load and prepare data
X_64, X_10, y, groups, df_index = load_dataset()

# 3. Create anti-leakage splits
splits = create_splits(y, groups)

# 4. Extract features
import numpy as np
X_baseline = np.array([extract_baseline(s) for s in X_10])
X_signature = compute_signature(X_10, order=2, time_aug=True)

# 5. Evaluate with nested CV
results_df, y_true, y_pred = evaluate_nested(X_signature, y, groups, splits)
print(results_df)
```

---

## 🧪 Methodology

### Dataset
- **UCI EEG Alcoholism Dataset** — 122 subjects (77 alcoholic, 45 control)
- 64 EEG electrodes, 256 samples per trial (1 second at 256 Hz)
- Subject-level prediction: the clinically relevant setting

### Feature Representations

1. **Baseline**: Per-channel statistics (mean, variance, skewness, kurtosis, energy, amplitude range)
2. **Path Signatures**: Truncated signatures of multivariate EEG paths, optionally augmented with a time coordinate

### Evaluation Protocol

```
For each outer fold (5-fold StratifiedGroupKFold):
  ├─ Inner CV (3-fold) → select best regularization C ∈ {0.1, 1, 10}
  ├─ Train logistic regression with best C
  ├─ Predict probabilities on test trials
  ├─ Aggregate probabilities per subject (mean)
  └─ Compute subject-level AUC and Accuracy
```

---

## 📄 Report

The full academic report (in French) is available in [`docs/Rapport_Projet_Signature_KHOUAJA_Ahmed.pdf`](docs/Rapport_Projet_Signature_KHOUAJA_Ahmed.pdf).

---

## 📜 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <em>Built with ❤️ by KHOUAJA Ahmed</em>
</p>
