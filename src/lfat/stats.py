"""Metrics with uncertainty. Frames of one video are correlated, so the bootstrap resamples videos (groups), not frames;
resampling frames would give confidence intervals that are far too narrow."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def point_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    pred = p >= thr
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    div = lambda a, b: a / b if b else float("nan")
    two = len(np.unique(y)) == 2
    return {"n": len(y), "auc": float(roc_auc_score(y, p)) if two else float("nan"),
            "ap": float(average_precision_score(y, p)) if two else float("nan"),
            "accuracy": div(tp + tn, len(y)), "balanced_accuracy": (div(tp, tp + fn) + div(tn, tn + fp)) / 2,
            "precision": div(tp, tp + fp), "recall": div(tp, tp + fn), "specificity": div(tn, tn + fp),
            "f1": float(f1_score(y, pred, zero_division=0)), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def video_level(df: pd.DataFrame) -> pd.DataFrame:
    """One row per group: mean frame probability (the usual video-level protocol)."""
    return df.groupby("group").agg(label=("label", "first"), prob=("prob", "mean")).reset_index()


def grouped_bootstrap(df: pd.DataFrame, thr: float, iters: int = 1000, seed: int = 0,
                      keys=("auc", "ap", "accuracy", "balanced_accuracy", "f1", "precision", "recall")) -> dict:
    """95 % CI for frame-level metrics, resampling whole groups with replacement (stratified by label)."""
    rng = np.random.default_rng(seed)
    by_label = {lab: part.group.unique() for lab, part in df.groupby("label")}
    idx_of = df.groupby("group").indices
    samples = {k: [] for k in keys}
    for _ in range(iters):
        groups = np.concatenate([rng.choice(g, len(g)) for g in by_label.values()])
        rows = np.concatenate([idx_of[g] for g in groups])
        m = point_metrics(df.label.values[rows], df.prob.values[rows], thr)
        for k in keys:
            samples[k].append(m[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in samples.items()}


def threshold_at_val(y: np.ndarray, p: np.ndarray) -> float:
    """Decision threshold chosen on VALIDATION: maximise balanced accuracy (classes are imbalanced in Celeb-DF)."""
    cands = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 197)))
    scores = [point_metrics(y, p, t)["balanced_accuracy"] for t in cands]
    return float(cands[int(np.nanargmax(scores))])


def paired_auc_diff(df_a: pd.DataFrame, df_b: pd.DataFrame, iters: int = 1000, seed: int = 0) -> dict:
    """AUC(a) - AUC(b) on the same test frames with a grouped paired bootstrap (for ablations / model comparison)."""
    m = df_a[["group", "label", "prob"]].join(df_b[["prob"]], rsuffix="_b")
    rng = np.random.default_rng(seed)
    idx_of = m.groupby("group").indices
    by_label = {lab: part.group.unique() for lab, part in m.groupby("label")}
    diffs = []
    for _ in range(iters):
        groups = np.concatenate([rng.choice(g, len(g)) for g in by_label.values()])
        rows = np.concatenate([idx_of[g] for g in groups])
        y = m.label.values[rows]
        diffs.append(roc_auc_score(y, m.prob.values[rows]) - roc_auc_score(y, m.prob_b.values[rows]))
    diffs = np.array(diffs)
    point = roc_auc_score(m.label, m.prob) - roc_auc_score(m.label, m.prob_b)
    return {"diff": float(point), "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "p_le_0": float((diffs <= 0).mean())}
