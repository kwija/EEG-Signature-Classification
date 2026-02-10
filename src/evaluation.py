"""
Evaluation pipeline for the EEG classification experiments.

Implements:
  - Nested cross-validation with hyperparameter tuning on inner folds
  - Subject-level stratified group K-fold splitting (anti-leakage)
  - Subject-level probability aggregation before metric computation

Author: KHOUAJA Ahmed
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from .config import SEED, N_SPLITS, C_GRID


# ─────────────────────────────────────────────
# Cross-validation splits
# ─────────────────────────────────────────────

def create_splits(y: np.ndarray, groups: np.ndarray,
                  n_splits: int = N_SPLITS,
                  seed: int = SEED) -> list:
    """
    Create subject-level stratified group K-fold splits.

    Ensures that no subject appears in both train and test sets
    within the same fold (anti-leakage guarantee).

    Returns:
        List of (train_indices, test_indices) tuples.
    """
    subj2label = {s: y[groups == s][0] for s in np.unique(groups)}
    subjects = np.array(list(subj2label.keys()))
    y_subjects = np.array([subj2label[s] for s in subjects])

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = []

    for tr_s, te_s in sgkf.split(subjects, y_subjects, subjects):
        tr_subj = set(subjects[tr_s])
        te_subj = set(subjects[te_s])
        tr_idx = np.where(np.isin(groups, list(tr_subj)))[0]
        te_idx = np.where(np.isin(groups, list(te_subj)))[0]
        splits.append((tr_idx, te_idx))

    return splits


def verify_anti_leakage(splits: list, groups: np.ndarray) -> bool:
    """Verify that no subject is shared between train and test in any fold."""
    for i, (tr_idx, te_idx) in enumerate(splits):
        overlap = set(groups[tr_idx]) & set(groups[te_idx])
        if len(overlap) > 0:
            raise AssertionError(f"LEAKAGE detected at fold {i + 1}!")
    return True


# ─────────────────────────────────────────────
# Hyperparameter tuning
# ─────────────────────────────────────────────

def tune_C(X_tr: np.ndarray, y_tr: np.ndarray,
           groups_tr: np.ndarray, C_grid: list = C_GRID,
           seed: int = SEED) -> float:
    """
    Select optimal regularization parameter C via inner cross-validation.

    Uses subject-level AUC as the selection criterion.
    """
    if len(np.unique(groups_tr)) < 3:
        return 1.0

    best_C, best_score = 1.0, 0.0
    try:
        inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        y_subj = pd.DataFrame({"g": groups_tr, "y": y_tr}).groupby("g")["y"].first()

        for C in C_grid:
            scores = []
            for tr_s, te_s in inner_cv.split(y_subj.index, y_subj.values, y_subj.index):
                tr_subj = set(y_subj.index[tr_s])
                te_subj = set(y_subj.index[te_s])
                tr_m = np.isin(groups_tr, list(tr_subj))
                te_m = np.isin(groups_tr, list(te_subj))

                scaler = StandardScaler()
                X_tr_s = np.nan_to_num(scaler.fit_transform(X_tr[tr_m]))
                X_te_s = np.nan_to_num(scaler.transform(X_tr[te_m]))

                clf = LogisticRegression(
                    C=C, max_iter=2000, random_state=seed,
                    class_weight="balanced"
                )
                clf.fit(X_tr_s, y_tr[tr_m])
                y_proba = clf.predict_proba(X_te_s)[:, 1]

                # Subject-level aggregation
                subj_proba = {s: y_proba[groups_tr[te_m] == s].mean() for s in te_subj}
                subj_label = {s: y_tr[te_m][groups_tr[te_m] == s][0] for s in te_subj}
                y_t = np.array([subj_label[s] for s in te_subj])
                y_p = np.array([subj_proba[s] for s in te_subj])

                if len(np.unique(y_t)) > 1:
                    scores.append(roc_auc_score(y_t, y_p))

            if scores and np.mean(scores) > best_score:
                best_score = np.mean(scores)
                best_C = C
    except Exception:
        pass

    return best_C


# ─────────────────────────────────────────────
# Full evaluation
# ─────────────────────────────────────────────

def evaluate_nested(X: np.ndarray, y: np.ndarray,
                    groups: np.ndarray, splits: list,
                    C_grid: list = C_GRID,
                    seed: int = SEED) -> tuple:
    """
    Full nested cross-validation evaluation.

    For each outer fold:
      1. Tune C on inner folds (train portion only)
      2. Train final model with best C
      3. Aggregate predictions at the subject level
      4. Compute accuracy and AUC

    Returns:
        (results_df, all_true_labels, all_predicted_probas)
    """
    results = []
    all_y, all_p = [], []
    X = np.nan_to_num(X)

    for fold, (tr_idx, te_idx) in enumerate(splits):
        best_C = tune_C(X[tr_idx], y[tr_idx], groups[tr_idx], C_grid, seed)

        scaler = StandardScaler()
        X_tr = np.nan_to_num(scaler.fit_transform(X[tr_idx]))
        X_te = np.nan_to_num(scaler.transform(X[te_idx]))

        clf = LogisticRegression(
            C=best_C, max_iter=2000, random_state=seed,
            class_weight="balanced"
        )
        clf.fit(X_tr, y[tr_idx])
        y_proba = clf.predict_proba(X_te)[:, 1]

        # Subject-level aggregation
        test_subj = np.unique(groups[te_idx])
        y_t = np.array([y[te_idx][groups[te_idx] == s][0] for s in test_subj])
        y_p = np.array([y_proba[groups[te_idx] == s].mean() for s in test_subj])

        acc = accuracy_score(y_t, (y_p >= 0.5).astype(int))
        auc = roc_auc_score(y_t, y_p) if len(np.unique(y_t)) > 1 else 0.5

        results.append({
            "Fold": fold + 1,
            "N_subjects": len(test_subj),
            "Accuracy": acc,
            "AUC": auc,
            "C": best_C,
        })
        all_y.extend(y_t)
        all_p.extend(y_p)

    return pd.DataFrame(results), np.array(all_y), np.array(all_p)


def evaluate_simple(X: np.ndarray, y: np.ndarray,
                    groups: np.ndarray, n_splits: int = N_SPLITS,
                    C: float = 1.0, seed: int = SEED) -> tuple:
    """
    Simplified evaluation (no nested tuning) for sensitivity/ablation studies.

    Returns:
        (mean_auc, std_auc)
    """
    subj2label = {s: y[groups == s][0] for s in np.unique(groups)}
    subjects = np.array(list(subj2label.keys()))
    y_subjects = np.array([subj2label[s] for s in subjects])

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    aucs = []

    for tr_s, te_s in sgkf.split(subjects, y_subjects, subjects):
        tr_subj = set(subjects[tr_s])
        te_subj = set(subjects[te_s])
        tr_idx = np.where(np.isin(groups, list(tr_subj)))[0]
        te_idx = np.where(np.isin(groups, list(te_subj)))[0]

        scaler = StandardScaler()
        X_tr = np.nan_to_num(scaler.fit_transform(X[tr_idx]))
        X_te = np.nan_to_num(scaler.transform(X[te_idx]))

        clf = LogisticRegression(
            C=C, max_iter=2000, random_state=seed, class_weight="balanced"
        )
        clf.fit(X_tr, y[tr_idx])
        y_proba = clf.predict_proba(X_te)[:, 1]

        test_subj = np.unique(groups[te_idx])
        y_t = np.array([y[te_idx][groups[te_idx] == s][0] for s in test_subj])
        y_p = np.array([y_proba[groups[te_idx] == s].mean() for s in test_subj])

        if len(np.unique(y_t)) > 1:
            aucs.append(roc_auc_score(y_t, y_p))

    return np.mean(aucs), np.std(aucs)
