"""
core/detector.py

Face detection + 5-point landmark alignment using InsightFace (RetinaFace).
Returns aligned 112×112 face crops ready for ArcFace embedding.
"""

from __future__ import annotations

import numpy as np
import cv2
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass
from loguru import logger

import insightface
from insightface.app import FaceAnalysis

from config import face_cfg


@dataclass
class DetectedFace:
    """Single detected face with all associated metadata."""
    bbox:       np.ndarray      # [x1, y1, x2, y2]
    kps:        np.ndarray      # 5×2 landmarks (eyes, nose, mouth corners)
    det_score:  float
    aligned:    np.ndarray      # 112×112×3 uint8, aligned crop


class FaceDetector:
    """
    Wraps InsightFace RetinaFace detector + alignment.

    Usage:
        detector = FaceDetector()
        faces = detector.detect(image_path)
        for face in faces:
            emb = embedder.embed(face.aligned)
    """

    def __init__(self):
        logger.info("Loading InsightFace detection model...")
        self._app = FaceAnalysis(
            name=face_cfg.model_pack,
            allowed_modules=["detection"],   # only load detector here
            providers=["CPUExecutionProvider"],
        )
        self._app.prepare(ctx_id=0, det_size=face_cfg.det_size)
        logger.info("FaceDetector ready.")

    # ── Public API ────────────────────────────────────────────────────────────

    def detect_from_path(self, image_path: str | Path) -> List[DetectedFace]:
        """Load image from disk and run detection."""
        img = self._load_image(image_path)
        if img is None:
            raise ValueError(f"Cannot load image: {image_path}")
        return self.detect(img)

    def detect(self, img: np.ndarray) -> List[DetectedFace]:
        """
        Run detection on a BGR numpy array.
        Returns list of DetectedFace, sorted by detection score descending.
        Capped at face_cfg.max_faces.
        """
        faces_raw = self._app.get(img)

        if not faces_raw:
            logger.debug("No faces detected in image.")
            return []

        # Sort by confidence
        faces_raw = sorted(faces_raw, key=lambda f: f.det_score, reverse=True)
        faces_raw = faces_raw[: face_cfg.max_faces]

        results: List[DetectedFace] = []
        for f in faces_raw:
            if f.det_score < face_cfg.det_thresh:
                continue
            aligned = self._align_face(img, f.kps)
            results.append(DetectedFace(
                bbox=f.bbox.astype(int),
                kps=f.kps,
                det_score=float(f.det_score),
                aligned=aligned,
            ))

        logger.debug(f"Detected {len(results)} face(s).")
        return results

    def detect_largest(self, img: np.ndarray) -> Optional[DetectedFace]:
        """Convenience: return the highest-confidence face or None."""
        faces = self.detect(img)
        return faces[0] if faces else None

    # ── Internals ─────────────────────────────────────────────────────────────

    @staticmethod
    def _load_image(path: str | Path) -> Optional[np.ndarray]:
        """Load image as BGR numpy array."""
        img = cv2.imread(str(path))
        return img  # None if path invalid

    @staticmethod
    def _align_face(img: np.ndarray, kps: np.ndarray) -> np.ndarray:
        """
        5-point similarity transform alignment to ArcFace canonical coordinates.
        Output: 112×112 BGR uint8.
        """
        # ArcFace canonical 5-point template (112×112 space)
        ARCFACE_DST = np.array([
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041],
        ], dtype=np.float32)

        src = kps.astype(np.float32)
        tform = _umeyama(src, ARCFACE_DST, estimate_scale=True)
        aligned = cv2.warpAffine(
            img, tform[:2], (112, 112),
            borderValue=0,
            flags=cv2.INTER_LINEAR,
        )
        return aligned

    # ── Visualisation helper ──────────────────────────────────────────────────

    @staticmethod
    def draw_detections(img: np.ndarray, faces: List[DetectedFace]) -> np.ndarray:
        """Return copy of image with bounding boxes drawn."""
        out = img.copy()
        for face in faces:
            x1, y1, x2, y2 = face.bbox
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{face.det_score:.2f}"
            cv2.putText(out, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        return out


# ── Umeyama similarity transform ─────────────────────────────────────────────

def _umeyama(src: np.ndarray, dst: np.ndarray, estimate_scale: bool) -> np.ndarray:
    """
    Least-squares similarity transform (rotation + uniform scale + translation).
    Returns 3×3 homogeneous transform matrix.

    Reference: Umeyama, S. (1991). PAMI.
    """
    num, dim = src.shape
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)

    src_c = src - src_mean
    dst_c = dst - dst_mean

    src_var = (src_c ** 2).sum(axis=1).mean()
    K = dst_c.T @ src_c / num

    U, S, Vt = np.linalg.svd(K)
    det_sign = np.linalg.det(U) * np.linalg.det(Vt)
    D = np.eye(dim)
    if det_sign < 0:
        D[dim - 1, dim - 1] = -1

    R = U @ D @ Vt
    scale = (S @ D).sum() / src_var if estimate_scale else 1.0
    t = dst_mean - scale * R @ src_mean

    T = np.eye(dim + 1)
    T[:dim, :dim] = scale * R
    T[:dim, dim]  = t
    return T.astype(np.float32)
