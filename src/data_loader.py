"""
Data loading and preparation utilities for the UCI EEG Alcoholism dataset.

This module handles:
  - Downloading the full UCI EEG dataset from KDD
  - Indexing all trial files with metadata (subject, label, error flag)
  - Parsing raw EEG trial files into numpy arrays
  - Sub-sampling trials per subject for controlled experiments

Author: KHOUAJA Ahmed
"""

import gzip
import os
import re
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from .config import (
    CHANNELS_64,
    CHANNELS_10_IDX,
    DATA_DIR,
    EXTRACT_DIR,
    SEED,
    TRIALS_PER_SUBJECT,
    ALT_PATHS,
)


# ─────────────────────────────────────────────
# Download utilities
# ─────────────────────────────────────────────

def _safe_extract(tar: tarfile.TarFile, path: Path) -> None:
    """Secure tar extraction (prevents path traversal attacks)."""
    path = path.resolve()
    for member in tar.getmembers():
        member_path = (path / member.name).resolve()
        if not str(member_path).startswith(str(path) + os.sep) and member_path != path:
            raise RuntimeError(f"Unsafe tar path: {member.name}")
    tar.extractall(path)


def _download_stream(url: str, dst: Path, chunk_size: int = 1024 * 1024) -> None:
    """Robust file download with streaming and User-Agent header."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0"}
    with requests.get(url, stream=True, headers=headers, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", "0") or "0")
        done = 0
        with open(dst, "wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                f.write(chunk)
                done += len(chunk)
    if dst.stat().st_size == 0:
        raise RuntimeError(f"Downloaded file is empty: {dst}")


def _list_subject_archives() -> list:
    """
    Retrieve the list of .tar.gz subject archives from the KDD directory.
    Source: https://kdd.ics.uci.edu/databases/eeg/eeg_full/
    """
    index_url = "https://kdd.ics.uci.edu/databases/eeg/eeg_full/"
    headers = {"User-Agent": "Mozilla/5.0"}
    html = requests.get(index_url, headers=headers, timeout=60).text
    files = sorted(set(re.findall(r'href="([^"]+\.tar\.gz)"', html)))
    if not files:
        page_url = "https://kdd.ics.uci.edu/databases/eeg/eeg.full.html"
        html = requests.get(page_url, headers=headers, timeout=60).text
        files = sorted(set(re.findall(r'href="([^"]+\.tar\.gz)"', html)))
    if not files:
        raise RuntimeError("Unable to retrieve subject archive list (.tar.gz).")
    return [index_url + f for f in files]


def download_uci_eeg(data_dir: Path = DATA_DIR,
                     extract_dir: Path = EXTRACT_DIR) -> bool:
    """
    Download and extract the full UCI EEG dataset (subject-by-subject archives).

    Returns True if the dataset is available with >100 subjects.
    """
    if extract_dir.exists() and len(list(extract_dir.glob("co*"))) > 50:
        subjects = [d for d in extract_dir.iterdir() if d.is_dir()]
        print(f"Dataset already present: {len(subjects)} subjects in {extract_dir}")
        return True

    data_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)

    raw_dir = data_dir / "eeg_full_archives"
    raw_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading UCI EEG (full) dataset via KDD (per-subject archives).")
    subject_urls = _list_subject_archives()
    print(f"Subject files detected: {len(subject_urls)}")

    for i, url in enumerate(subject_urls, start=1):
        fname = url.split("/")[-1]
        dst = raw_dir / fname
        if not dst.exists() or dst.stat().st_size < 1024:
            _download_stream(url, dst)
        if i % 25 == 0:
            print(f"  Downloaded: {i}/{len(subject_urls)}")

    print("Extracting subjects...")
    archives = sorted(raw_dir.glob("*.tar.gz"))
    for i, subj_tar in enumerate(archives, start=1):
        subj_name = subj_tar.name.replace(".tar.gz", "")
        subj_dir = extract_dir / subj_name
        if subj_dir.exists() and any(subj_dir.iterdir()):
            continue
        subj_dir.mkdir(parents=True, exist_ok=True)
        try:
            with tarfile.open(subj_tar, "r:gz") as tar:
                _safe_extract(tar, subj_dir)
        except Exception:
            pass  # Some subjects may have empty/errored files
        if i % 25 == 0:
            print(f"  Extracted: {i}/{len(archives)}")

    subjects = [d for d in extract_dir.iterdir() if d.is_dir()]
    print(f"Extraction complete: {len(subjects)} subjects")
    return len(subjects) > 100


# ─────────────────────────────────────────────
# Indexing & parsing
# ─────────────────────────────────────────────

def read_header_enriched(filepath: Path) -> dict | None:
    """Read a trial file header with error detection."""
    subject_id = filepath.parent.name
    label = 1 if len(subject_id) > 3 and subject_id[3] == "a" else 0
    has_err = False
    n_lines = 0
    try:
        with gzip.open(filepath, "rt") as f:
            for i, line in enumerate(f):
                if line.startswith("#"):
                    if "err" in line.lower():
                        has_err = True
                else:
                    n_lines += 1
                if i > 500:
                    break
    except Exception:
        return None
    if n_lines < 50:
        return None
    return {
        "filepath": str(filepath),
        "subject_id": subject_id,
        "label": label,
        "has_err": has_err,
        "n_lines": n_lines,
    }


def build_index(data_dir: Path) -> pd.DataFrame:
    """Build a comprehensive index of all EEG trial files."""
    records = []
    dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    for subj_dir in tqdm(dirs, desc="Indexing"):
        for gz in subj_dir.glob("**/*.rd.*.gz"):
            info = read_header_enriched(gz)
            if info:
                records.append(info)
    return pd.DataFrame(records)


def select_files(df_index: pd.DataFrame, k: int,
                 exclude_err: bool = True, seed: int = SEED) -> pd.DataFrame:
    """Select k trial files per subject (random sub-sampling)."""
    df = df_index[~df_index["has_err"]] if exclude_err else df_index.copy()
    rng = np.random.RandomState(seed)
    selected = []
    for _, grp in df.groupby("subject_id"):
        n = min(k, len(grp))
        if n > 0:
            selected.append(grp.sample(n=n, random_state=rng))
    return pd.concat(selected, ignore_index=True) if selected else pd.DataFrame()


def parse_trial(filepath: str | Path, channels: list = CHANNELS_64) -> np.ndarray | None:
    """
    Parse a compressed EEG trial file into a numpy array.

    Returns:
        Array of shape (256, n_channels) or None if parsing fails.
    """
    ch_data = {}
    try:
        with gzip.open(filepath, "rt") as f:
            for line in f:
                if not line.strip() or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        ch, sn, val = parts[1], int(parts[2]), float(parts[3])
                        ch_data.setdefault(ch, []).append((sn, val))
                    except (ValueError, IndexError):
                        continue
    except Exception:
        return None
    if any(c not in ch_data for c in channels):
        return None
    sigs = [[v for _, v in sorted(ch_data[c])] for c in channels]
    if len(set(len(s) for s in sigs)) != 1:
        return None
    return np.nan_to_num(np.array(sigs, dtype=np.float64).T)


def load_dataset(extract_dir: Path = EXTRACT_DIR,
                 trials_per_subject: int = TRIALS_PER_SUBJECT,
                 seed: int = SEED) -> tuple:
    """
    Full data loading pipeline: index → select → parse → prepare.

    Returns:
        (X_64, X_10, y, groups) — signals for 64 and 10 channels,
        labels, and subject group assignments.
    """
    from .features import normalize_path

    print("Indexing dataset...")
    df_index = build_index(extract_dir)
    print(f"  Files indexed: {len(df_index)}")
    print(f"  Subjects: {df_index['subject_id'].nunique()}")

    df_selected = select_files(df_index, trials_per_subject, seed=seed)
    print(f"  Files selected: {len(df_selected)} ({trials_per_subject}/subject)")

    print("Parsing signals...")
    trials = []
    for _, row in tqdm(df_selected.iterrows(), total=len(df_selected), desc="Parsing"):
        sig = parse_trial(Path(row["filepath"]), CHANNELS_64)
        if sig is not None:
            trials.append({
                "subject_id": row["subject_id"],
                "label": row["label"],
                "signal": sig,
            })
    print(f"  Trials parsed: {len(trials)}")

    X_64 = [normalize_path(t["signal"]) for t in trials]
    X_10 = [normalize_path(t["signal"][:, CHANNELS_10_IDX]) for t in trials]
    y = np.array([t["label"] for t in trials])
    groups = np.array([t["subject_id"] for t in trials])

    return X_64, X_10, y, groups, df_index
