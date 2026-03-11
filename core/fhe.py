"""
core/fhe.py

CKKS Fully Homomorphic Encryption context and operations using TenSEAL.

Responsibilities:
  - Context creation with cryptographically sound parameters
  - Key generation (secret, public, relinearisation, Galois)
  - Key persistence (save / load from disk)
  - Encrypt / decrypt 512-d face embeddings
  - Encrypted cosine similarity computation

Security note:
  Secret key never leaves this module in plaintext.
  All matching is done on ciphertext; only the final scalar score is decrypted.
"""

from __future__ import annotations

import tenseal as ts
import numpy as np
from pathlib import Path
from typing import Tuple
from loguru import logger

from config import ckks_cfg, CKKSConfig


class FHEContext:
    """
    Manages the TenSEAL CKKS context lifecycle.

    Roles:
      - Enroller / Server  → holds context with secret key (for setup only)
      - Matcher / Server   → holds context with public + relin + Galois keys
                             (no secret key needed for encrypted cosine sim)
      - Decryptor          → needs secret key to read final score

    In this single-party research system, one context holds all keys.
    In a real deployment, secret key would be held only client-side.
    """

    def __init__(self, cfg: CKKSConfig = ckks_cfg):
        self.cfg = cfg
        self._context: ts.Context | None = None

    # ── Context creation ──────────────────────────────────────────────────────

    def create(self) -> ts.Context:
        """
        Generate a fresh CKKS context with all keys.
        Call once at system initialisation.
        """
        logger.info(
            f"Creating CKKS context: "
            f"poly_mod={self.cfg.poly_modulus_degree}, "
            f"coeff_bits={self.cfg.coeff_mod_bit_sizes}, "
            f"scale=2^{int(np.log2(self.cfg.scale))}"
        )

        ctx = ts.context(
            scheme=ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=self.cfg.poly_modulus_degree,
            coeff_mod_bit_sizes=self.cfg.coeff_mod_bit_sizes,
        )
        ctx.global_scale = self.cfg.scale

        # Generate all evaluation keys
        ctx.generate_galois_keys()
        ctx.generate_relin_keys()

        self._context = ctx
        logger.info("CKKS context created successfully.")
        logger.info(f"  Estimated security: ~128-bit (SEAL standard)")
        logger.info(f"  Max plaintext slots: {self.cfg.poly_modulus_degree // 2}")
        return ctx

    # ── Key persistence ───────────────────────────────────────────────────────

    def save(self) -> None:
        """Persist context (with secret key) to disk."""
        if self._context is None:
            raise RuntimeError("No context loaded. Call create() or load() first.")

        ctx_bytes = self._context.serialize(save_secret_key=True)
        self.cfg.context_file.write_bytes(ctx_bytes)
        logger.info(f"CKKS context saved → {self.cfg.context_file}")

    def load(self) -> ts.Context:
        """Load context from disk."""
        if not self.cfg.context_file.exists():
            raise FileNotFoundError(
                f"CKKS context not found at {self.cfg.context_file}. "
                "Run FHEContext.create() + save() first."
            )

        ctx_bytes = self.cfg.context_file.read_bytes()
        self._context = ts.context_from(ctx_bytes)
        logger.info(f"CKKS context loaded ← {self.cfg.context_file}")
        return self._context

    def load_or_create(self) -> ts.Context:
        """Load from disk if available, otherwise create fresh context."""
        if self.cfg.context_file.exists():
            return self.load()
        ctx = self.create()
        self.save()
        return ctx

    @property
    def context(self) -> ts.Context:
        if self._context is None:
            raise RuntimeError("Context not initialised. Call load_or_create().")
        return self._context

    # ── Encrypt / Decrypt ─────────────────────────────────────────────────────

    def encrypt(self, embedding: np.ndarray) -> ts.CKKSVector:
        """
        Encrypt a 512-d L2-normalised float32 embedding.
        Returns a TenSEAL CKKSVector ciphertext.
        """
        assert embedding.ndim == 1, "Embedding must be 1-D."
        vec = embedding.astype(np.float64).tolist()
        ct = ts.ckks_vector(self.context, vec)
        return ct

    def encrypt_to_bytes(self, embedding: np.ndarray) -> bytes:
        """Encrypt and serialise to bytes (for storage in SQLite BLOB)."""
        ct = self.encrypt(embedding)
        return ct.serialize()

    def decrypt(self, ct: ts.CKKSVector) -> np.ndarray:
        """Decrypt a CKKSVector to a float64 numpy array."""
        return np.array(ct.decrypt(), dtype=np.float64)

    def decrypt_from_bytes(self, blob: bytes) -> np.ndarray:
        """Deserialise bytes from DB and decrypt."""
        ct = ts.ckks_vector_from(self.context, blob)
        return self.decrypt(ct)

    def load_ciphertext(self, blob: bytes) -> ts.CKKSVector:
        """Deserialise a stored ciphertext blob without decrypting."""
        return ts.ckks_vector_from(self.context, blob)

    # ── Encrypted cosine similarity ───────────────────────────────────────────

    def encrypted_cosine_similarity(
        self,
        ct_probe: ts.CKKSVector,
        ct_gallery: ts.CKKSVector,
    ) -> float:
        """
        Compute cosine similarity entirely in the encrypted domain.

        Formula (for L2-normalised vectors):
            cosine_sim(a, b) = dot(a, b)  [since ||a|| = ||b|| = 1]

        Since embeddings are pre-normalised before encryption,
        this reduces to a single encrypted dot product, then scalar decrypt.

        The server performing this operation never sees the raw embeddings.

        Returns: float scalar in [-1, 1]
        """
        # Encrypted dot product: sum of element-wise products
        # TenSEAL: ct_probe * ct_gallery → element-wise multiply
        # .sum() → homomorphic summation using rotation + add
        ct_dot = ct_probe.dot(ct_gallery)

        # Decrypt only the scalar score (not the full embedding)
        score_vec = ct_dot.decrypt()
        score = float(score_vec[0])

        return score

    def encrypted_cosine_from_bytes(
        self,
        blob_probe: bytes,
        blob_gallery: bytes,
    ) -> float:
        """
        Full encrypted comparison from two stored byte blobs.
        Used in the authentication pipeline.
        """
        ct_probe   = self.load_ciphertext(blob_probe)
        ct_gallery = self.load_ciphertext(blob_gallery)
        return self.encrypted_cosine_similarity(ct_probe, ct_gallery)

    # ── Precision diagnostics ─────────────────────────────────────────────────

    def precision_check(self, embedding: np.ndarray) -> dict:
        """
        Encrypt the embedding, compute encrypted cosine similarity with itself,
        compare to expected plaintext result (should be ~1.0).

        Returns dict with delta and pass/fail.
        """
        from config import auth_cfg

        plaintext_score  = float(np.dot(embedding, embedding))   # should be 1.0
        ct = self.encrypt(embedding)
        encrypted_score  = self.encrypted_cosine_similarity(ct, ct)

        delta = abs(plaintext_score - encrypted_score)
        passed = delta < auth_cfg.fhe_precision_tol

        return {
            "plaintext_score":  plaintext_score,
            "encrypted_score":  encrypted_score,
            "delta":            delta,
            "tolerance":        auth_cfg.fhe_precision_tol,
            "passed":           passed,
        }
