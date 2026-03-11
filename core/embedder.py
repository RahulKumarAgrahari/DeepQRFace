"""
core/embedder.py

ArcFace embedding extraction using InsightFace iResNet-50.
Produces L2-normalised 512-d float32 vectors.
"""

from __future__ import annotations

import numpy as np
import cv2
from pathlib import Path
from typing import Optional, List
from loguru import logger

import insightface
from insightface.app import FaceAnalysis
import insightface.model_zoo as _insightface_zoo

from config import face_cfg


class ArcFaceEmbedder:
    """
    Extracts L2-normalised 512-d ArcFace embeddings from aligned face crops.

    Two usage patterns:
      1. From aligned crop (112×112 BGR array) — fastest, use after FaceDetector
      2. From raw image — runs detection + alignment internally (convenience)

    All embeddings are L2-normalised so cosine similarity == dot product.
    """

    def __init__(self):
        logger.info("Loading ArcFace recognition model (iResNet-50)...")
        # Load full pipeline — detection + recognition
        self._app = FaceAnalysis(
            name=face_cfg.model_pack,
            allowed_modules=["detection", "recognition"],
            providers=["CPUExecutionProvider"],
        )
        self._app.prepare(ctx_id=0, det_size=face_cfg.det_size)
        logger.info("ArcFaceEmbedder ready.")

    # ── Primary API ───────────────────────────────────────────────────────────

    def embed_aligned(self, aligned_crop: np.ndarray) -> np.ndarray:
        """
        Extract embedding from a pre-aligned 112×112 BGR crop.
        Returns: float32 array of shape (512,), L2-normalised.
        """
        assert aligned_crop.shape == (112, 112, 3), \
            f"Expected (112,112,3), got {aligned_crop.shape}"

        # InsightFace recognition model expects RGB
        rgb = cv2.cvtColor(aligned_crop, cv2.COLOR_BGR2RGB)

        # Direct model inference (bypass detection)
        rec_model = self._get_rec_model()
        embedding = rec_model.get_feat(rgb[np.newaxis])   # (1, 512)
        embedding = embedding[0].astype(np.float32)

        return self._l2_normalize(embedding)

    def embed_from_image(
        self,
        img: np.ndarray,
        return_all: bool = False,
    ) -> Optional[np.ndarray] | List[np.ndarray]:
        """
        Run full pipeline: detect → align → embed on a BGR numpy array.

        Args:
            img:        BGR numpy array
            return_all: if True return list of embeddings for all faces found;
                        if False return embedding for highest-confidence face only

        Returns:
            Single (512,) embedding, list of embeddings, or None if no face found.
        """
        faces = self._app.get(img)
        if not faces:
            logger.warning("No faces found in image.")
            return [] if return_all else None

        faces = sorted(faces, key=lambda f: f.det_score, reverse=True)
        embeddings = [
            self._l2_normalize(f.embedding.astype(np.float32))
            for f in faces
            if f.embedding is not None
        ]

        if not embeddings:
            return [] if return_all else None
        return embeddings if return_all else embeddings[0]

    def embed_from_path(
        self,
        image_path: str | Path,
        return_all: bool = False,
    ) -> Optional[np.ndarray] | List[np.ndarray]:
        """Load image from path and extract embedding(s)."""
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Cannot load image: {image_path}")
        return self.embed_from_image(img, return_all=return_all)

    # ── Batch API ─────────────────────────────────────────────────────────────

    def embed_batch(self, image_paths: List[str | Path]) -> List[Optional[np.ndarray]]:
        """
        Extract embeddings from a list of image paths.
        Returns list of same length; None entries where detection failed.
        """
        results = []
        for path in image_paths:
            try:
                emb = self.embed_from_path(path)
                results.append(emb)
            except Exception as e:
                logger.warning(f"Failed to embed {path}: {e}")
                results.append(None)
        return results

    # ── Static utilities ──────────────────────────────────────────────────────

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """
        Cosine similarity between two L2-normalised embeddings.
        Since both are unit vectors: cosine_sim = dot(a, b).
        Range: [-1, 1], higher = more similar.
        """
        a = a / (np.linalg.norm(a) + 1e-10)
        b = b / (np.linalg.norm(b) + 1e-10)
        return float(np.dot(a, b))

    @staticmethod
    def _l2_normalize(v: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(v)
        if norm < 1e-10:
            logger.warning("Near-zero norm embedding — possible bad crop.")
            return v
        return v / norm

    def _get_rec_model(self):
        """Access the recognition sub-model from the FaceAnalysis app."""
        for model in self._app.models.values():
            if hasattr(model, "get_feat"):
                return model
        raise RuntimeError(
            "Recognition model not found in FaceAnalysis. "
            "Ensure 'recognition' is in allowed_modules."
        )
