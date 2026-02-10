"""
Configuration constants for the EEG Signature Classification pipeline.

Author: KHOUAJA Ahmed
"""

from pathlib import Path

# ─────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────
SEED = 42

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "uci_eeg"
EXTRACT_DIR = DATA_DIR / "extracted"
OUTPUT_DIR = BASE_DIR / "outputs_final"
FIGURES_DIR = BASE_DIR / "figures"

# Alternative paths (if dataset already downloaded elsewhere)
ALT_PATHS = [
    BASE_DIR / "data" / "raw" / "uci_eeg_full" / "extracted",
    BASE_DIR / "data" / "uci_eeg" / "extracted",
    Path.home() / "eeg_data" / "extracted",
]

# ─────────────────────────────────────────────
# Experimental settings
# ─────────────────────────────────────────────
TRIALS_PER_SUBJECT = 10
N_SPLITS = 5
C_GRID = [0.1, 1.0, 10.0]

# ─────────────────────────────────────────────
# EEG Channels
# ─────────────────────────────────────────────
CHANNELS_64 = [
    "FP1", "FP2", "F7", "F8", "AF1", "AF2", "FZ", "F4", "F3", "FC6",
    "FC5", "FC2", "FC1", "T8", "T7", "CZ", "C3", "C4", "CP5", "CP6",
    "CP1", "CP2", "P3", "P4", "PZ", "P8", "P7", "PO2", "PO1", "O2",
    "O1", "X", "AF7", "AF8", "F5", "F6", "FT7", "FT8", "FPZ", "FC4",
    "FC3", "C6", "C5", "F2", "F1", "TP8", "TP7", "AFZ", "CP3", "CP4",
    "P5", "P6", "C1", "C2", "PO7", "PO8", "FCZ", "POZ", "OZ", "P2",
    "P1", "CPZ", "nd", "Y",
]

CHANNELS_10 = ["FP1", "FP2", "F7", "F8", "FZ", "CZ", "C3", "C4", "PZ", "OZ"]
CHANNELS_10_IDX = [CHANNELS_64.index(c) for c in CHANNELS_10]
