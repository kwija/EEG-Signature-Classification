"""
Feature extraction for EEG classification.

This module provides two feature representations:
  1. Baseline statistical features (mean, variance, skewness, kurtosis, energy, range)
  2. Path Signature features computed via the `esig` library

Author: KHOUAJA Ahmed
"""

import numpy as np
from scipy.stats import skew, kurtosis
from tqdm import tqdm

try:
    import esig
except ImportError:
    esig = None
    print("Warning: 'esig' package not installed. Signature features unavailable.")


# ─────────────────────────────────────────────
# Normalization
# ─────────────────────────────────────────────

def normalize_path(signal: np.ndarray) -> np.ndarray:
    """
    Per-channel centering and scaling of a single trial.

    Args:
        signal: Array of shape (T, n_channels).

    Returns:
        Normalized array of the same shape.
    """
    centered = signal - signal.mean(axis=0, keepdims=True)
    std = centered.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    return centered / std


# ─────────────────────────────────────────────
# Baseline statistical features
# ─────────────────────────────────────────────

def extract_baseline(signal: np.ndarray) -> np.ndarray:
    """
    Extract simple statistical features per channel.

    Features per channel: mean, variance, skewness, kurtosis, energy, amplitude range.

    Args:
        signal: Array of shape (T, n_channels).

    Returns:
        1D feature vector of length 6 * n_channels.
    """
    feats = []
    for ch in range(signal.shape[1]):
        x = signal[:, ch]
        feats.extend([
            np.mean(x),
            np.var(x),
            skew(x),
            kurtosis(x),
            np.sum(x ** 2),
            np.max(x) - np.min(x),
        ])
    return np.nan_to_num(np.array(feats))


# ─────────────────────────────────────────────
# Path Signature features
# ─────────────────────────────────────────────

def compute_signature(signals: list, order: int = 2,
                      time_aug: bool = True) -> np.ndarray:
    """
    Compute truncated path signatures for a list of multivariate signals.

    The path signature provides a mathematically rich representation of temporal
    trajectories that captures nonlinear interactions between channels.

    Args:
        signals: List of arrays, each of shape (T, n_channels).
        order: Truncation order for the signature (default: 2).
        time_aug: If True, prepend a time coordinate to each path, encoding
                  temporal position explicitly.

    Returns:
        2D array of shape (n_signals, sig_dim).
    """
    if esig is None:
        raise ImportError("The 'esig' package is required for signature features.")

    feats = []
    for s in tqdm(signals, desc=f"Sig(m={order},t={time_aug})", leave=False):
        path = np.nan_to_num(np.clip(s.astype(np.float64), -1e6, 1e6))
        if time_aug:
            time_col = np.linspace(0, 1, s.shape[0]).reshape(-1, 1)
            path = np.hstack([time_col, path])
        try:
            sig = esig.stream2sig(path, order)
            # Remove the leading 1 (zeroth-order term)
            if len(sig) > 0 and abs(sig[0] - 1.0) < 1e-6:
                sig = sig[1:]
            sig = np.nan_to_num(np.clip(sig, -1e10, 1e10))
        except Exception:
            sig = np.zeros(100)
        feats.append(sig)

    max_len = max(len(f) for f in feats)
    return np.array([np.pad(f, (0, max_len - len(f))) for f in feats])
