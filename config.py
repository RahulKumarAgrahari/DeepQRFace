"""
Central configuration for Face Biometric Auth with FHE (CKKS).
All tunable parameters live here.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


# ── Project root ──────────────────────────────────────────────────────────────
ROOT_DIR   = Path(__file__).parent
KEYS_DIR   = ROOT_DIR / "keys"
DB_PATH    = ROOT_DIR / "face_auth.db"
LOG_PATH   = ROOT_DIR / "logs" / "auth.log"

KEYS_DIR.mkdir(exist_ok=True)
(ROOT_DIR / "logs").mkdir(exist_ok=True)


# ── ArcFace / Face Detection ──────────────────────────────────────────────────
@dataclass
class FaceConfig:
    # InsightFace model pack  ('buffalo_l' = iResNet-50 ArcFace, best accuracy)
    model_pack: str         = "buffalo_sc"
    embedding_dim: int      = 512
    det_size: tuple         = (640, 640)       # detection input resolution
    det_thresh: float       = 0.5              # face detection confidence
    align: bool             = True             # 5-point landmark alignment

    # For 1:N search — max faces per image to process
    max_faces: int          = 1


# ── CKKS / TenSEAL Parameters ─────────────────────────────────────────────────
@dataclass
class CKKSConfig:
    """
    Security level: 128-bit post-quantum safe.

    poly_modulus_degree = 8192
        → max plaintext slots = 4096 (> 512-d embedding ✓)
        → 128-bit security with chosen coeff_mod

    coeff_mod_bit_sizes = [60, 40, 40, 60]
        → 3 multiplication levels — sufficient for:
           dot_product (1 mul) + norm (1 mul) = 2 muls
        → total bits = 200 (≤ 218 max for degree 8192) ✓

    scale = 2^40
        → ~12 decimal digits of precision
        → face embedding values are in [-1, 1] after L2-norm, so this is ample
    """
    poly_modulus_degree: int        = 8192
    coeff_mod_bit_sizes: List[int]  = field(default_factory=lambda: [60, 40, 40, 60])
    scale: float                    = 2 ** 40

    # Key files
    secret_key_file: Path  = KEYS_DIR / "secret.key"
    public_key_file: Path  = KEYS_DIR / "public.key"
    relin_key_file:  Path  = KEYS_DIR / "relin.key"
    galois_key_file: Path  = KEYS_DIR / "galois.key"
    context_file:    Path  = KEYS_DIR / "context.ctx"


# ── Authentication Thresholds ─────────────────────────────────────────────────
@dataclass
class AuthConfig:
    # Cosine similarity thresholds (post-L2-normalisation)
    # ArcFace iResNet-50 empirical values on LFW / IJB-C
    verify_threshold: float     = 0.40    # 1:1 — accept if score ≥ this
    identify_threshold: float   = 0.40    # 1:N — reject if best score < this

    # Precision tolerance: encrypted vs plaintext cosine sim diff
    fhe_precision_tol: float    = 1e-3


# ── Evaluation ────────────────────────────────────────────────────────────────
@dataclass
class EvalConfig:
    far_operating_points: List[float] = field(
        default_factory=lambda: [0.1, 0.01, 0.001, 0.0001]
    )
    roc_points: int = 1000


# ── Master config (import this) ───────────────────────────────────────────────
face_cfg  = FaceConfig()
ckks_cfg  = CKKSConfig()
auth_cfg  = AuthConfig()
eval_cfg  = EvalConfig()
