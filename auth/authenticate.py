"""
auth/authenticate.py

Authentication pipelines:
  1:1 Verification  — "Is this person Alice?"
  1:N Identification — "Who is this person?"

Both operate entirely on CKKS encrypted embeddings.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field
from loguru import logger

from core.embedder import ArcFaceEmbedder
from core.fhe import FHEContext
from core.matcher import EncryptedMatcher, VerificationResult, IdentificationResult
from db.database import FaceAuthDB
from config import auth_cfg


@dataclass
class AuthTiming:
    """Breakdown of time spent at each pipeline stage (seconds)."""
    embedding_ms:   float = 0.0
    encryption_ms:  float = 0.0
    matching_ms:    float = 0.0
    total_ms:       float = 0.0

    def __str__(self) -> str:
        return (
            f"Timing → embed={self.embedding_ms:.1f}ms  "
            f"encrypt={self.encryption_ms:.1f}ms  "
            f"fhe_match={self.matching_ms:.1f}ms  "
            f"total={self.total_ms:.1f}ms"
        )


class Authenticator:
    """
    Full authentication pipeline combining:
      - ArcFace embedding extraction
      - CKKS encryption
      - Encrypted matching (1:1 or 1:N)
      - DB logging

    Usage:
        auth = Authenticator(embedder, fhe_ctx, db)

        # 1:1 verify
        result, timing = auth.verify("probe.jpg", claimed_user_id=1)
        print(result)   # ✓ ACCEPTED | user_id=1 | score=0.7821

        # 1:N identify
        result, timing = auth.identify("probe.jpg")
        print(result)   # ✓ IDENTIFIED | user_id=3 | score=0.8103
    """

    def __init__(
        self,
        embedder: ArcFaceEmbedder,
        fhe_ctx: FHEContext,
        db: FaceAuthDB,
    ):
        self.embedder = embedder
        self.fhe      = fhe_ctx
        self.db       = db
        self.matcher  = EncryptedMatcher(fhe_ctx)

    # ── 1:1 Verification ──────────────────────────────────────────────────────

    def verify(
        self,
        probe_image: str | Path,
        claimed_user_id: int,
        threshold: Optional[float] = None,
        log: bool = True,
    ) -> tuple[VerificationResult, AuthTiming]:
        """
        Verify claimed identity against enrolled gallery embedding.

        Args:
            probe_image:      Path to probe image
            claimed_user_id:  User ID being claimed
            threshold:        Override default threshold
            log:              Write result to auth_logs table

        Returns:
            (VerificationResult, AuthTiming)
        """
        thr = threshold or auth_cfg.verify_threshold
        timing = AuthTiming()
        t_total_start = time.perf_counter()

        # 1. Extract embedding from probe image
        t0 = time.perf_counter()
        probe_emb = self.embedder.embed_from_path(probe_image)
        timing.embedding_ms = (time.perf_counter() - t0) * 1000

        if probe_emb is None:
            raise ValueError(f"No face detected in probe image: {probe_image}")

        # 2. Encrypt probe
        t0 = time.perf_counter()
        probe_blob = self.fhe.encrypt_to_bytes(probe_emb)
        timing.encryption_ms = (time.perf_counter() - t0) * 1000

        # 3. Load gallery embedding(s) for claimed user
        gallery_records = self.db.get_embeddings_for_user(claimed_user_id)
        if not gallery_records:
            raise ValueError(
                f"No enrolled embeddings for user_id={claimed_user_id}. "
                "Please enrol first."
            )

        # Use most recent enrolled embedding for 1:1
        gallery_blob = gallery_records[-1].ckks_blob

        # 4. Encrypted matching
        t0 = time.perf_counter()
        result = self.matcher.verify(
            probe_blob=probe_blob,
            gallery_blob=gallery_blob,
            claimed_user_id=claimed_user_id,
            threshold=thr,
        )
        timing.matching_ms = (time.perf_counter() - t0) * 1000
        timing.total_ms = (time.perf_counter() - t_total_start) * 1000

        logger.info(f"VERIFY  {result}")
        logger.info(f"        {timing}")

        # 5. Log to DB
        if log:
            self.db.log_attempt(
                mode="verify",
                score=result.score,
                threshold=result.threshold,
                accepted=result.accepted,
                claimed_user_id=claimed_user_id,
                matched_user_id=claimed_user_id if result.accepted else None,
            )

        return result, timing

    # ── 1:N Identification ────────────────────────────────────────────────────

    def identify(
        self,
        probe_image: str | Path,
        threshold: Optional[float] = None,
        use_fusion: bool = False,
        fusion_strategy: str = "max",
        log: bool = True,
    ) -> tuple[IdentificationResult, AuthTiming]:
        """
        Identify probe image against the entire gallery.

        Args:
            probe_image:      Path to probe image
            threshold:        Override default threshold
            use_fusion:       Use multi-sample fusion per user
            fusion_strategy:  'max' or 'mean' (only if use_fusion=True)
            log:              Write result to auth_logs table

        Returns:
            (IdentificationResult, AuthTiming)
        """
        thr = threshold or auth_cfg.identify_threshold
        timing = AuthTiming()
        t_total_start = time.perf_counter()

        # 1. Extract embedding
        t0 = time.perf_counter()
        probe_emb = self.embedder.embed_from_path(probe_image)
        timing.embedding_ms = (time.perf_counter() - t0) * 1000

        if probe_emb is None:
            raise ValueError(f"No face detected in probe image: {probe_image}")

        # 2. Encrypt probe
        t0 = time.perf_counter()
        probe_blob = self.fhe.encrypt_to_bytes(probe_emb)
        timing.encryption_ms = (time.perf_counter() - t0) * 1000

        # 3. Encrypted matching
        t0 = time.perf_counter()
        if use_fusion:
            gallery_multi = self.db.get_all_gallery_multi()
            result = self.matcher.identify_with_fusion(
                probe_blob=probe_blob,
                gallery_by_user=gallery_multi,
                strategy=fusion_strategy,
                threshold=thr,
            )
        else:
            gallery = self.db.get_all_gallery()
            result = self.matcher.identify(
                probe_blob=probe_blob,
                gallery=gallery,
                threshold=thr,
            )
        timing.matching_ms = (time.perf_counter() - t0) * 1000
        timing.total_ms = (time.perf_counter() - t_total_start) * 1000

        # Resolve name for logging
        if result.identified_user_id is not None:
            user = self.db.get_user(result.identified_user_id)
            name = user.name if user else "unknown"
        else:
            name = "unknown"

        logger.info(f"IDENTIFY {result} → '{name}'")
        logger.info(f"         {timing}")

        # 4. Log to DB
        if log:
            self.db.log_attempt(
                mode="identify",
                score=result.best_score,
                threshold=result.threshold,
                accepted=result.accepted,
                matched_user_id=result.identified_user_id,
            )

        return result, timing

    # ── Batch verification (for eval) ─────────────────────────────────────────

    def verify_batch(
        self,
        pairs: list[tuple[str | Path, int]],
        threshold: Optional[float] = None,
        log: bool = False,
    ) -> list[tuple[VerificationResult, AuthTiming]]:
        """
        Run 1:1 verification on a list of (image_path, claimed_user_id) pairs.
        Useful for evaluation / benchmarking.
        """
        results = []
        for i, (path, uid) in enumerate(pairs):
            try:
                r, t = self.verify(path, uid, threshold=threshold, log=log)
                results.append((r, t))
            except Exception as e:
                logger.warning(f"Pair {i} failed: {e}")
        return results
