"""
eval/lfw_eval.py

LFW (Labeled Faces in the Wild) — Deep Funneled variant — evaluation pipeline.

Your pairs.csv format (comma-separated, no section headers):
    Genuine  (3 cols): name,imagenum1,imagenum2       e.g. Abel_Pacheco,1,4
    Impostor (4 cols): name1,imagenum1,name2,imagenum2 e.g. Peter_Gabriel,1,Peter_OToole,1
    Some rows have trailing commas — handled automatically.

Deep Funneled images are already 250x250 aligned crops — no detection needed.
We simply resize to 112x112 for ArcFace input.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm
from loguru import logger

from core.embedder import ArcFaceEmbedder
from core.fhe import FHEContext
from eval.metrics import (
    BiometricEvalResult,
    FHEPrecisionResult,
    evaluate_biometric,
    plot_roc,
    plot_score_distribution,
    save_results_csv,
)
from config import auth_cfg


# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class LFWPair:
    path_a: Path
    path_b: Path
    label:  int    # 1 = genuine, 0 = impostor
    name_a: str
    name_b: str
    fold:   int


@dataclass
class LFWReport:
    biometric:     BiometricEvalResult
    fhe_precision: FHEPrecisionResult
    scores:        List[float]
    labels:        List[int]
    n_pairs:       int
    n_skipped:     int
    total_time_s:  float
    mean_pair_ms:  float

    def summary(self) -> str:
        return "\n".join([
            "\n" + "=" * 60,
            "  LFW DEEP FUNNELED — FULL EVALUATION REPORT",
            "=" * 60,
            f"  Pairs evaluated : {self.n_pairs}",
            f"  Pairs skipped   : {self.n_skipped}",
            f"  Total time      : {self.total_time_s:.1f}s",
            f"  Mean per pair   : {self.mean_pair_ms:.1f}ms",
            "",
            self.biometric.summary(),
            "",
            self.fhe_precision.summary(),
            "=" * 60,
        ])


# ── CSV parser ─────────────────────────────────────────────────────────────────

def _lfw_path(root: Path, name: str, idx: int) -> Path:
    """root/name/name_XXXX.jpg"""
    return root / name / f"{name}_{idx:04d}.jpg"


def _assign_folds(pairs: List[LFWPair], n_folds: int = 10) -> None:
    """
    Assign fold numbers in-place, balanced across genuine and impostor subsets.
    Genuine and impostor are folded independently so every fold has both types.
    """
    for subset in (
        [p for p in pairs if p.label == 1],
        [p for p in pairs if p.label == 0],
    ):
        fold_size = max(1, len(subset) // n_folds)
        for i, p in enumerate(subset):
            p.fold = min((i // fold_size) + 1, n_folds)


def parse_pairs_file(
    pairs_file: str | Path,
    lfw_root: str | Path,
) -> List[LFWPair]:
    """
    Parse the LFW pairs CSV.

    Row shape tells us the pair type:
      3 fields → genuine:  name, idx1, idx2
      4 fields → impostor: name1, idx1, name2, idx2

    Trailing commas and optional header row are handled automatically.
    """
    root       = Path(lfw_root)
    pairs_path = Path(pairs_file)

    if not pairs_path.exists():
        raise FileNotFoundError(f"Pairs file not found: {pairs_path}")
    if not root.is_dir():
        raise FileNotFoundError(f"LFW root not found: {root}")

    with open(pairs_path, "r", newline="") as f:
        raw = list(csv.reader(f))

    # Strip whitespace, drop empty fields caused by trailing commas
    cleaned: List[List[str]] = []
    for row in raw:
        row = [c.strip() for c in row if c.strip() != ""]
        if row:
            cleaned.append(row)

    # Skip header if the second field of the first row is not a digit
    if cleaned and not cleaned[0][1].isdigit():
        logger.debug(f"Skipping header: {cleaned[0]}")
        cleaned = cleaned[1:]

    pairs: List[LFWPair] = []
    n_skipped = 0

    for i, row in enumerate(cleaned):
        try:
            if len(row) == 3:
                name = row[0]
                idx1, idx2 = int(row[1]), int(row[2])
                pairs.append(LFWPair(
                    path_a=_lfw_path(root, name, idx1),
                    path_b=_lfw_path(root, name, idx2),
                    label=1, name_a=name, name_b=name, fold=0,
                ))
            elif len(row) == 4:
                name1, idx1 = row[0], int(row[1])
                name2, idx2 = row[2], int(row[3])
                pairs.append(LFWPair(
                    path_a=_lfw_path(root, name1, idx1),
                    path_b=_lfw_path(root, name2, idx2),
                    label=0, name_a=name1, name_b=name2, fold=0,
                ))
            else:
                logger.warning(f"Row {i+1}: unexpected {len(row)} fields — {row}")
                n_skipped += 1
        except (ValueError, IndexError) as e:
            logger.warning(f"Row {i+1}: malformed ({e}) — {row}")
            n_skipped += 1

    if not pairs:
        raise ValueError(
            "No pairs parsed. Check that pairs.csv uses commas and has "
            "3-column genuine rows and/or 4-column impostor rows."
        )

    _assign_folds(pairs, n_folds=10)

    genuine  = sum(p.label for p in pairs)
    impostor = len(pairs) - genuine
    logger.info(
        f"Parsed {len(pairs)} pairs from '{pairs_path.name}' "
        f"(genuine={genuine}, impostor={impostor}, skipped={n_skipped})"
    )
    return pairs


# ── Image loading ──────────────────────────────────────────────────────────────

def load_deepfunneled_crop(image_path: Path) -> Optional[np.ndarray]:
    """
    Load a Deep Funneled image (250x250, already aligned) and resize to 112x112.
    Detection is skipped entirely — the dataset has already done it.
    Returns BGR uint8 (112, 112, 3) or None on failure.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        logger.warning(f"Cannot load: {image_path}")
        return None
    return cv2.resize(img, (112, 112), interpolation=cv2.INTER_LINEAR)


# ── Evaluator ──────────────────────────────────────────────────────────────────

class LFWEvaluator:
    """
    Runs LFW Deep Funneled evaluation with ArcFace + CKKS FHE.

    Usage:
        ev = LFWEvaluator("lfw-deepfunneled", "pairs.csv", embedder, fhe_ctx)
        report = ev.run(output_dir="results/lfw")
        print(report.summary())
    """

    def __init__(
        self,
        lfw_root:   str | Path,
        pairs_file: str | Path,
        embedder:   ArcFaceEmbedder,
        fhe_ctx:    FHEContext,
        use_fhe:    bool = True,
    ):
        self.lfw_root   = Path(lfw_root)
        self.pairs_file = Path(pairs_file)
        self.embedder   = embedder
        self.fhe        = fhe_ctx
        self.use_fhe    = use_fhe
        self._pairs: Optional[List[LFWPair]] = None

    def load_pairs(self) -> List[LFWPair]:
        if self._pairs is None:
            self._pairs = parse_pairs_file(self.pairs_file, self.lfw_root)
        return self._pairs

    # ── Full evaluation ────────────────────────────────────────────────────────

    def run(
        self,
        output_dir: Optional[str | Path] = None,
        max_pairs:  Optional[int] = None,
        fhe_precision_sample: int = 200,
    ) -> LFWReport:
        """
        Evaluate all (or max_pairs) pairs. Saves plots + CSV if output_dir given.
        """
        pairs = self.load_pairs()
        if max_pairs:
            pairs = pairs[:max_pairs]
            logger.info(f"Quick mode: evaluating {max_pairs} pairs.")

        logger.info(
            f"Starting LFW evaluation — {len(pairs)} pairs, "
            f"FHE={'ON' if self.use_fhe else 'OFF (plaintext)'}"
        )

        scores:          List[float] = []
        labels:          List[int]   = []
        precision_deltas: List[float] = []
        skipped = 0
        t_start = time.perf_counter()

        for pair in tqdm(pairs, desc="LFW pairs", unit="pair"):
            crop_a = load_deepfunneled_crop(pair.path_a)
            crop_b = load_deepfunneled_crop(pair.path_b)

            if crop_a is None or crop_b is None:
                skipped += 1
                continue

            emb_a = self.embedder.embed_aligned(crop_a)
            emb_b = self.embedder.embed_aligned(crop_b)

            if self.use_fhe:
                blob_a = self.fhe.encrypt_to_bytes(emb_a)
                blob_b = self.fhe.encrypt_to_bytes(emb_b)
                score  = self.fhe.encrypted_cosine_from_bytes(blob_a, blob_b)

                if len(precision_deltas) < fhe_precision_sample:
                    pt = float(np.dot(emb_a, emb_b))
                    precision_deltas.append(abs(pt - score))
            else:
                score = float(np.dot(emb_a, emb_b))

            scores.append(score)
            labels.append(pair.label)

        total_time = time.perf_counter() - t_start
        n_evaluated = len(scores)
        mean_ms = (total_time / max(n_evaluated, 1)) * 1000

        logger.info(
            f"Done: {n_evaluated} pairs in {total_time:.1f}s "
            f"({mean_ms:.1f}ms/pair) — skipped={skipped}"
        )

        biometric = evaluate_biometric(scores, labels)

        if self.use_fhe and precision_deltas:
            d = np.array(precision_deltas)
            fhe_precision = FHEPrecisionResult(
                n_pairs=len(d), deltas=d,
                mean_delta=float(d.mean()), max_delta=float(d.max()),
                std_delta=float(d.std()),
                pass_rate=float((d < auth_cfg.fhe_precision_tol).mean()),
                tolerance=auth_cfg.fhe_precision_tol,
            )
        else:
            fhe_precision = FHEPrecisionResult(
                n_pairs=0, deltas=np.array([]),
                mean_delta=0.0, max_delta=0.0, std_delta=0.0,
                pass_rate=1.0, tolerance=auth_cfg.fhe_precision_tol,
            )

        report = LFWReport(
            biometric=biometric, fhe_precision=fhe_precision,
            scores=scores, labels=labels,
            n_pairs=n_evaluated, n_skipped=skipped,
            total_time_s=total_time, mean_pair_ms=mean_ms,
        )

        if output_dir:
            self._save(report, Path(output_dir))

        print(report.summary())
        return report

    # ── 10-fold cross-validation ───────────────────────────────────────────────

    def run_10fold_cv(self, output_dir: Optional[str | Path] = None) -> dict:
        """
        Standard LFW 10-fold cross-validation.
        Reports mean ± std accuracy (1 - EER) and AUC across all folds.
        """
        pairs = self.load_pairs()
        folds = sorted(set(p.fold for p in pairs))
        fold_accs, fold_aucs = [], []

        for fold in folds:
            fold_pairs = [p for p in pairs if p.fold == fold]
            fold_scores, fold_labels = [], []

            for pair in tqdm(fold_pairs, desc=f"Fold {fold:2d}", leave=False):
                crop_a = load_deepfunneled_crop(pair.path_a)
                crop_b = load_deepfunneled_crop(pair.path_b)
                if crop_a is None or crop_b is None:
                    continue

                emb_a = self.embedder.embed_aligned(crop_a)
                emb_b = self.embedder.embed_aligned(crop_b)

                if self.use_fhe:
                    score = self.fhe.encrypted_cosine_from_bytes(
                        self.fhe.encrypt_to_bytes(emb_a),
                        self.fhe.encrypt_to_bytes(emb_b),
                    )
                else:
                    score = float(np.dot(emb_a, emb_b))

                fold_scores.append(score)
                fold_labels.append(pair.label)

            r = evaluate_biometric(fold_scores, fold_labels)
            fold_accs.append(1.0 - r.eer)
            fold_aucs.append(r.auc_roc)
            logger.info(
                f"Fold {fold:2d}: acc={1-r.eer:.4f}  "
                f"AUC={r.auc_roc:.4f}  EER={r.eer*100:.2f}%"
            )

        accs = np.array(fold_accs)
        aucs = np.array(fold_aucs)
        result = {
            "fold_accuracies": fold_accs,
            "fold_aucs":       fold_aucs,
            "mean_accuracy":   float(accs.mean()),
            "std_accuracy":    float(accs.std()),
            "mean_auc":        float(aucs.mean()),
            "std_auc":         float(aucs.std()),
        }

        print("\n" + "=" * 50)
        print("  10-FOLD CV RESULTS")
        print("=" * 50)
        print(f"  Accuracy : {result['mean_accuracy']*100:.2f}% ± {result['std_accuracy']*100:.2f}%")
        print(f"  AUC-ROC  : {result['mean_auc']:.4f} ± {result['std_auc']:.4f}")
        print("=" * 50)

        if output_dir:
            import json
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "lfw_10fold_cv.json").write_text(json.dumps(result, indent=2))

        return result

    # ── Internal ───────────────────────────────────────────────────────────────

    def _save(self, report: LFWReport, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        plot_roc(report.biometric, save_path=output_dir / "lfw_roc_curve.png")
        plot_score_distribution(
            report.scores, report.labels,
            threshold=auth_cfg.verify_threshold,
            save_path=output_dir / "lfw_score_distribution.png",
        )
        save_results_csv(report.scores, report.labels, output_dir / "lfw_scores.csv")
        (output_dir / "lfw_report.txt").write_text(report.summary(), encoding="utf-8")
        logger.info(f"Results saved → {output_dir}/")
