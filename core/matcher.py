"""
core/matcher.py

Encrypted matching logic for 1:1 verification and 1:N identification.
All comparisons operate on CKKS ciphertexts — no plaintext embeddings involved.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
from loguru import logger

from core.fhe import FHEContext
from config import auth_cfg


@dataclass
class VerificationResult:
    """Result of a 1:1 verification attempt."""
    claimed_user_id:    int
    score:              float       # encrypted cosine similarity (decrypted scalar)
    accepted:           bool
    threshold:          float

    def __str__(self) -> str:
        status = "✓ ACCEPTED" if self.accepted else "✗ REJECTED"
        return (
            f"{status} | user_id={self.claimed_user_id} "
            f"| score={self.score:.4f} (threshold={self.threshold:.4f})"
        )


@dataclass
class IdentificationResult:
    """Result of a 1:N identification attempt."""
    identified_user_id: Optional[int]   # None if no match above threshold
    best_score:         float
    all_scores:         List[Tuple[int, float]]   # [(user_id, score), ...]
    accepted:           bool
    threshold:          float

    def __str__(self) -> str:
        if self.accepted:
            return (
                f"✓ IDENTIFIED | user_id={self.identified_user_id} "
                f"| score={self.best_score:.4f} (threshold={self.threshold:.4f})"
            )
        return (
            f"✗ UNKNOWN | best_score={self.best_score:.4f} "
            f"(threshold={self.threshold:.4f})"
        )


class EncryptedMatcher:
    """
    Performs all face matching in the CKKS encrypted domain.

    The server (this class) only receives ciphertext blobs and returns
    a decrypted scalar score — raw face embeddings are never exposed.
    """

    def __init__(self, fhe_ctx: FHEContext):
        self.fhe = fhe_ctx

    # ── 1:1 Verification ──────────────────────────────────────────────────────

    def verify(
        self,
        probe_blob: bytes,
        gallery_blob: bytes,
        claimed_user_id: int,
        threshold: Optional[float] = None,
    ) -> VerificationResult:
        """
        1:1 verification: is probe the same identity as gallery?

        Args:
            probe_blob:      CKKS-encrypted probe embedding (bytes)
            gallery_blob:    CKKS-encrypted gallery embedding (bytes)
            claimed_user_id: User ID being claimed
            threshold:       Override default verify threshold

        Returns:
            VerificationResult with score and accept/reject decision
        """
        thr = threshold if threshold is not None else auth_cfg.verify_threshold

        logger.debug(f"Running encrypted 1:1 verification for user_id={claimed_user_id}")
        score = self.fhe.encrypted_cosine_from_bytes(probe_blob, gallery_blob)

        return VerificationResult(
            claimed_user_id=claimed_user_id,
            score=score,
            accepted=score >= thr,
            threshold=thr,
        )

    # ── 1:N Identification ────────────────────────────────────────────────────

    def identify(
        self,
        probe_blob: bytes,
        gallery: List[Tuple[int, bytes]],
        threshold: Optional[float] = None,
    ) -> IdentificationResult:
        """
        1:N identification: who is this person?

        Args:
            probe_blob: CKKS-encrypted probe embedding (bytes)
            gallery:    List of (user_id, encrypted_embedding_blob) tuples
            threshold:  Override default identify threshold

        Returns:
            IdentificationResult with best match user_id and all scores
        """
        thr = threshold if threshold is not None else auth_cfg.identify_threshold

        if not gallery:
            logger.warning("Empty gallery — cannot identify.")
            return IdentificationResult(
                identified_user_id=None,
                best_score=-1.0,
                all_scores=[],
                accepted=False,
                threshold=thr,
            )

        logger.debug(f"Running encrypted 1:N identification over {len(gallery)} gallery entries.")

        all_scores: List[Tuple[int, float]] = []

        for user_id, gallery_blob in gallery:
            try:
                score = self.fhe.encrypted_cosine_from_bytes(probe_blob, gallery_blob)
                all_scores.append((user_id, score))
                logger.debug(f"  user_id={user_id} → score={score:.4f}")
            except Exception as e:
                logger.warning(f"  Matching failed for user_id={user_id}: {e}")

        if not all_scores:
            return IdentificationResult(
                identified_user_id=None,
                best_score=-1.0,
                all_scores=[],
                accepted=False,
                threshold=thr,
            )

        # Find best match
        all_scores.sort(key=lambda x: x[1], reverse=True)
        best_user_id, best_score = all_scores[0]

        accepted = best_score >= thr
        identified = best_user_id if accepted else None

        return IdentificationResult(
            identified_user_id=identified,
            best_score=best_score,
            all_scores=all_scores,
            accepted=accepted,
            threshold=thr,
        )

    # ── Multi-sample gallery (average or max fusion) ──────────────────────────

    def identify_with_fusion(
        self,
        probe_blob: bytes,
        gallery_by_user: dict[int, List[bytes]],
        strategy: str = "max",
        threshold: Optional[float] = None,
    ) -> IdentificationResult:
        """
        1:N identification where each user has multiple gallery embeddings.
        Scores are fused per user via 'max' (best match) or 'mean' (average).

        Args:
            probe_blob:      CKKS-encrypted probe
            gallery_by_user: {user_id: [blob1, blob2, ...]}
            strategy:        'max' or 'mean'
            threshold:       Score threshold

        Returns:
            IdentificationResult
        """
        thr = threshold if threshold is not None else auth_cfg.identify_threshold

        fused_scores: List[Tuple[int, float]] = []

        for user_id, blobs in gallery_by_user.items():
            scores_for_user = []
            for blob in blobs:
                try:
                    s = self.fhe.encrypted_cosine_from_bytes(probe_blob, blob)
                    scores_for_user.append(s)
                except Exception as e:
                    logger.warning(f"Fusion: failed for user_id={user_id}: {e}")

            if not scores_for_user:
                continue

            if strategy == "max":
                fused = max(scores_for_user)
            elif strategy == "mean":
                fused = sum(scores_for_user) / len(scores_for_user)
            else:
                raise ValueError(f"Unknown fusion strategy: {strategy}")

            fused_scores.append((user_id, fused))
            logger.debug(f"  user_id={user_id} fused_score={fused:.4f} ({strategy})")

        if not fused_scores:
            return IdentificationResult(
                identified_user_id=None,
                best_score=-1.0,
                all_scores=[],
                accepted=False,
                threshold=thr,
            )

        fused_scores.sort(key=lambda x: x[1], reverse=True)
        best_user_id, best_score = fused_scores[0]
        accepted = best_score >= thr

        return IdentificationResult(
            identified_user_id=best_user_id if accepted else None,
            best_score=best_score,
            all_scores=fused_scores,
            accepted=accepted,
            threshold=thr,
        )
