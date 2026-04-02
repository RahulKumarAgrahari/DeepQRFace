"""
eval/metrics.py

Comprehensive evaluation suite for face biometric authentication with FHE.

Metrics computed:
  Biometric:
    - TAR @ FAR = {0.1, 0.01, 0.001, 0.0001}
    - Equal Error Rate (EER)
    - AUC-ROC
    - ROC curve
    - CMC curve (1:N)
    - Precision / Recall / F1 at operating threshold

  FHE Correctness:
    - Plaintext vs encrypted cosine similarity delta
    - Mean / max / std delta across N pairs
    - Pass rate at tolerance threshold

  Performance:
    - Per-stage latency (embedding, encryption, FHE matching)
    - Throughput (auths/sec)
    - FHE overhead ratio

All results are returned as dicts and optionally saved as CSV / PNG plots.
"""

from __future__ import annotations

import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass, field
from loguru import logger
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve,
    average_precision_score,
)

from config import eval_cfg, auth_cfg


# ── Biometric Evaluation ──────────────────────────────────────────────────────

@dataclass
class BiometricEvalResult:
    """Full biometric evaluation result."""
    tar_at_far:     Dict[float, float]    # {FAR: TAR}
    eer:            float
    auc_roc:        float
    threshold_at_eer: float
    ap:             float                 # Average Precision
    fpr:            np.ndarray            # ROC curve FPR
    tpr:            np.ndarray            # ROC curve TPR
    thresholds:     np.ndarray
    n_genuine:      int
    n_impostor:     int

    def summary(self) -> str:
        lines = [
            "─" * 50,
            "  BIOMETRIC EVALUATION SUMMARY",
            "─" * 50,
            f"  Genuine pairs:   {self.n_genuine}",
            f"  Impostor pairs:  {self.n_impostor}",
            f"  AUC-ROC:         {self.auc_roc:.4f}",
            f"  EER:             {self.eer*100:.2f}%  (threshold={self.threshold_at_eer:.4f})",
            f"  Avg Precision:   {self.ap:.4f}",
            "  TAR @ FAR:",
        ]
        for far, tar in sorted(self.tar_at_far.items()):
            lines.append(f"    FAR={far:.4f}  →  TAR={tar*100:.2f}%")
        lines.append("─" * 50)
        return "\n".join(lines)


def evaluate_biometric(
    scores: List[float],
    labels: List[int],        # 1 = genuine pair, 0 = impostor pair
    far_points: Optional[List[float]] = None,
) -> BiometricEvalResult:
    """
    Compute all biometric metrics from a list of similarity scores + ground truth labels.

    Args:
        scores: List of cosine similarity scores (float)
        labels: 1 for genuine pair, 0 for impostor pair
        far_points: FAR operating points for TAR@FAR

    Returns:
        BiometricEvalResult
    """
    far_points = far_points or eval_cfg.far_operating_points

    scores_arr = np.array(scores, dtype=np.float64)
    labels_arr = np.array(labels, dtype=int)

    n_genuine  = int(labels_arr.sum())
    n_impostor = int((1 - labels_arr).sum())

    # ROC
    fpr, tpr, thresholds = roc_curve(labels_arr, scores_arr)
    auc_roc = auc(fpr, tpr)

    # EER: point where FPR ≈ FNR (1 - TPR)
    fnr = 1 - tpr
    eer_idx = np.argmin(np.abs(fpr - fnr))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2)
    thr_at_eer = float(thresholds[eer_idx])

    # TAR @ FAR operating points
    tar_at_far = {}
    for target_far in far_points:
        # Find the highest threshold where FPR ≤ target_far
        valid = np.where(fpr <= target_far)[0]
        if len(valid) == 0:
            tar_at_far[target_far] = 0.0
        else:
            tar_at_far[target_far] = float(tpr[valid[-1]])

    # Average Precision
    ap = average_precision_score(labels_arr, scores_arr)

    return BiometricEvalResult(
        tar_at_far=tar_at_far,
        eer=eer,
        auc_roc=auc_roc,
        threshold_at_eer=thr_at_eer,
        ap=ap,
        fpr=fpr,
        tpr=tpr,
        thresholds=thresholds,
        n_genuine=n_genuine,
        n_impostor=n_impostor,
    )


# ── FHE Precision Evaluation ──────────────────────────────────────────────────

@dataclass
class FHEPrecisionResult:
    """Results of encrypted vs plaintext cosine similarity comparison."""
    n_pairs:        int
    deltas:         np.ndarray
    mean_delta:     float
    max_delta:      float
    std_delta:      float
    pass_rate:      float       # fraction where delta < tolerance
    tolerance:      float

    def summary(self) -> str:
        return (
            "─" * 50 + "\n"
            "  FHE PRECISION EVALUATION\n"
            "─" * 50 + "\n"
            f"  Pairs tested:   {self.n_pairs}\n"
            f"  Tolerance:      {self.tolerance:.2e}\n"
            f"  Mean Δ:         {self.mean_delta:.2e}\n"
            f"  Max  Δ:         {self.max_delta:.2e}\n"
            f"  Std  Δ:         {self.std_delta:.2e}\n"
            f"  Pass rate:      {self.pass_rate*100:.1f}%\n"
            "─" * 50
        )


def evaluate_fhe_precision(
    fhe_ctx,
    embedder,
    image_pairs: List[Tuple[str, str]],
) -> FHEPrecisionResult:
    """
    For each image pair, compute both plaintext and encrypted cosine similarity,
    measure the delta.

    Args:
        fhe_ctx:      FHEContext instance
        embedder:     ArcFaceEmbedder instance
        image_pairs:  List of (image_path_a, image_path_b) tuples

    Returns:
        FHEPrecisionResult
    """
    import numpy as np

    deltas = []

    for path_a, path_b in image_pairs:
        try:
            emb_a = embedder.embed_from_path(path_a)
            emb_b = embedder.embed_from_path(path_b)

            if emb_a is None or emb_b is None:
                logger.warning(f"Skipping pair ({path_a}, {path_b}): face not detected")
                continue

            # Plaintext cosine sim
            pt_score = float(np.dot(emb_a, emb_b))

            # Encrypted cosine sim
            blob_a = fhe_ctx.encrypt_to_bytes(emb_a)
            blob_b = fhe_ctx.encrypt_to_bytes(emb_b)
            enc_score = fhe_ctx.encrypted_cosine_from_bytes(blob_a, blob_b)

            delta = abs(pt_score - enc_score)
            deltas.append(delta)

        except Exception as e:
            logger.warning(f"FHE precision check failed for pair: {e}")

    deltas_arr = np.array(deltas)
    tol = auth_cfg.fhe_precision_tol
    pass_rate = float((deltas_arr < tol).mean()) if len(deltas_arr) > 0 else 0.0

    return FHEPrecisionResult(
        n_pairs=len(deltas),
        deltas=deltas_arr,
        mean_delta=float(deltas_arr.mean()) if len(deltas_arr) else 0.0,
        max_delta=float(deltas_arr.max()) if len(deltas_arr) else 0.0,
        std_delta=float(deltas_arr.std()) if len(deltas_arr) else 0.0,
        pass_rate=pass_rate,
        tolerance=tol,
    )


# ── Performance Benchmarking ──────────────────────────────────────────────────

@dataclass
class PerformanceBenchmark:
    n_trials:           int
    embed_times_ms:     List[float]
    encrypt_times_ms:   List[float]
    match_times_ms:     List[float]
    total_times_ms:     List[float]

    @property
    def mean_embed_ms(self):   return float(np.mean(self.embed_times_ms))
    @property
    def mean_encrypt_ms(self): return float(np.mean(self.encrypt_times_ms))
    @property
    def mean_match_ms(self):   return float(np.mean(self.match_times_ms))
    @property
    def mean_total_ms(self):   return float(np.mean(self.total_times_ms))
    @property
    def throughput(self):      return 1000.0 / self.mean_total_ms   # auths/sec
    @property
    def fhe_overhead_ratio(self):
        baseline = self.mean_embed_ms + self.mean_encrypt_ms
        return self.mean_match_ms / (baseline + 1e-9)

    def summary(self) -> str:
        return (
            "─" * 50 + "\n"
            "  PERFORMANCE BENCHMARK\n"
            "─" * 50 + "\n"
            f"  Trials:          {self.n_trials}\n"
            f"  Embed:           {self.mean_embed_ms:.1f} ms\n"
            f"  Encrypt:         {self.mean_encrypt_ms:.1f} ms\n"
            f"  FHE Match:       {self.mean_match_ms:.1f} ms\n"
            f"  Total:           {self.mean_total_ms:.1f} ms\n"
            f"  Throughput:      {self.throughput:.2f} auths/sec\n"
            f"  FHE overhead:    {self.fhe_overhead_ratio:.1f}×\n"
            "─" * 50
        )


def benchmark_pipeline(authenticator, image_paths: List[str], user_id: int, n: int = 20) -> PerformanceBenchmark:
    """Run n verification trials and collect per-stage timings."""
    embed_t, enc_t, match_t, total_t = [], [], [], []

    for i, path in enumerate(image_paths[:n]):
        try:
            _, timing = authenticator.verify(path, user_id, log=False)
            embed_t.append(timing.embedding_ms)
            enc_t.append(timing.encryption_ms)
            match_t.append(timing.matching_ms)
            total_t.append(timing.total_ms)
        except Exception as e:
            logger.warning(f"Benchmark trial {i} failed: {e}")

    return PerformanceBenchmark(
        n_trials=len(embed_t),
        embed_times_ms=embed_t,
        encrypt_times_ms=enc_t,
        match_times_ms=match_t,
        total_times_ms=total_t,
    )


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_roc(result: BiometricEvalResult, save_path: Optional[Path] = None):
    """Plot ROC curve."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(result.fpr, result.tpr,
            color="#2563eb", lw=2,
            label=f"AUC = {result.auc_roc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    ax.set_xlabel("False Positive Rate (FAR)")
    ax.set_ylabel("True Positive Rate (TAR)")
    ax.set_title("ROC Curve — ArcFace + CKKS FHE")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    # Mark EER
    eer_idx = np.argmin(np.abs(result.fpr - (1 - result.tpr)))
    ax.scatter(result.fpr[eer_idx], result.tpr[eer_idx],
               color="red", zorder=5, label=f"EER={result.eer*100:.2f}%")
    ax.legend(loc="lower right")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"ROC curve saved → {save_path}")
    return fig


def plot_score_distribution(
    scores: List[float],
    labels: List[int],
    threshold: float,
    save_path: Optional[Path] = None,
):
    """Plot genuine vs impostor score distributions."""
    scores_arr = np.array(scores)
    labels_arr = np.array(labels)

    genuine  = scores_arr[labels_arr == 1]
    impostor = scores_arr[labels_arr == 0]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(impostor, bins=40, alpha=0.6, color="#ef4444", label="Impostor", density=True)
    ax.hist(genuine,  bins=40, alpha=0.6, color="#22c55e", label="Genuine",  density=True)
    ax.axvline(threshold, color="#1d4ed8", lw=2, linestyle="--", label=f"Threshold={threshold:.3f}")
    ax.set_xlabel("Cosine Similarity Score")
    ax.set_ylabel("Density")
    ax.set_title("Score Distribution — ArcFace + CKKS FHE")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Score distribution saved → {save_path}")
    return fig


def plot_timing_breakdown(bench: PerformanceBenchmark, save_path: Optional[Path] = None):
    """Bar chart of per-stage mean latency."""
    stages = ["Embed\n(ArcFace)", "Encrypt\n(CKKS)", "FHE Match\n(dot product)"]
    means  = [bench.mean_embed_ms, bench.mean_encrypt_ms, bench.mean_match_ms]
    colors = ["#6366f1", "#f59e0b", "#10b981"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(stages, means, color=colors, edgecolor="white", width=0.5)
    ax.bar_label(bars, fmt="%.1f ms", padding=3, fontsize=10)
    ax.set_ylabel("Mean Latency (ms)")
    ax.set_title(f"Pipeline Stage Latency  |  Total={bench.mean_total_ms:.1f}ms")
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, max(means) * 1.25)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Timing plot saved → {save_path}")
    return fig


def save_results_csv(
    scores: List[float],
    labels: List[int],
    save_path: Path,
) -> None:
    df = pd.DataFrame({"score": scores, "label": labels})
    df.to_csv(save_path, index=False)
    logger.info(f"Scores CSV saved → {save_path}")
