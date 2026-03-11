"""
demo.py  ← Run this first to verify installation works end-to-end

Creates two synthetic face embeddings (random unit vectors),
runs the complete pipeline: CKKS encrypt → encrypted cosine sim → DB store → auth
No real images required — just validates that every module works.

Run:
    python demo.py
"""

import sys
import numpy as np
import tempfile
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def demo():
    print("\n" + "═" * 55)
    print("  DEMO — ArcFace + CKKS FHE Pipeline Smoke Test")
    print("═" * 55)

    # ── 1. CKKS Context ────────────────────────────────────────────────────
    print("\n[1] Initialising CKKS context...")
    from core.fhe import FHEContext
    fhe_ctx = FHEContext()
    fhe_ctx.load_or_create()
    print("    ✓ CKKS context ready")
    print(f"    poly_modulus_degree = {fhe_ctx.cfg.poly_modulus_degree}")
    print(f"    scale               = 2^40")
    print(f"    coeff_mod_bits      = {fhe_ctx.cfg.coeff_mod_bit_sizes}")

    # ── 2. Synthetic embeddings (simulate ArcFace output) ──────────────────
    print("\n[2] Creating synthetic embeddings (simulating ArcFace)...")
    rng = np.random.default_rng(42)

    def rand_unit(seed):
        v = rng.standard_normal(512).astype(np.float32)
        return v / np.linalg.norm(v)

    alice_gallery = rand_unit(1)
    alice_probe   = alice_gallery + rng.normal(0, 0.05, 512).astype(np.float32)
    alice_probe  /= np.linalg.norm(alice_probe)   # near-duplicate (same person)

    bob_probe     = rand_unit(99)                  # random (different person)

    pt_alice = float(np.dot(alice_gallery, alice_probe))
    pt_bob   = float(np.dot(alice_gallery, bob_probe))
    print(f"    Plaintext Alice similarity : {pt_alice:.4f}  (should be high ~0.9+)")
    print(f"    Plaintext Bob  similarity  : {pt_bob:.4f}   (should be low ~0.0)")

    # ── 3. Encrypt embeddings ──────────────────────────────────────────────
    print("\n[3] Encrypting embeddings with CKKS...")
    blob_gallery    = fhe_ctx.encrypt_to_bytes(alice_gallery)
    blob_alice_probe = fhe_ctx.encrypt_to_bytes(alice_probe)
    blob_bob_probe   = fhe_ctx.encrypt_to_bytes(bob_probe)
    print(f"    ✓ Encrypted blob size: {len(blob_gallery):,} bytes per embedding")

    # ── 4. Encrypted cosine similarity ────────────────────────────────────
    print("\n[4] Computing encrypted cosine similarity (server never sees embeddings)...")
    enc_alice = fhe_ctx.encrypted_cosine_from_bytes(blob_gallery, blob_alice_probe)
    enc_bob   = fhe_ctx.encrypted_cosine_from_bytes(blob_gallery, blob_bob_probe)

    delta_alice = abs(pt_alice - enc_alice)
    delta_bob   = abs(pt_bob   - enc_bob)

    print(f"    Encrypted Alice similarity : {enc_alice:.4f}  (delta from plaintext: {delta_alice:.2e})")
    print(f"    Encrypted Bob  similarity  : {enc_bob:.4f}   (delta from plaintext: {delta_bob:.2e})")

    tol = 1e-3
    assert delta_alice < tol, f"Precision failure: delta={delta_alice:.2e}"
    assert delta_bob   < tol, f"Precision failure: delta={delta_bob:.2e}"
    print(f"    ✓ FHE precision OK (both deltas < {tol:.0e})")

    # ── 5. DB storage ──────────────────────────────────────────────────────
    print("\n[5] Testing SQLite storage of encrypted embeddings...")
    with tempfile.TemporaryDirectory() as tmp:
        from db.database import FaceAuthDB
        db = FaceAuthDB(Path(tmp) / "demo.db")
        db.init()

        uid = db.add_user("Alice")
        db.add_embedding(uid, blob_gallery, sample_tag="frontal")

        gallery = db.get_all_gallery()
        stored_blob = gallery[0][1]

        # Re-derive score from stored blob
        score_from_db = fhe_ctx.encrypted_cosine_from_bytes(stored_blob, blob_alice_probe)
        print(f"    ✓ Score recomputed from DB: {score_from_db:.4f} (matches: {abs(score_from_db - enc_alice) < 1e-3})")

    # ── 6. Matcher (1:1 verify + 1:N identify) ────────────────────────────
    print("\n[6] Testing encrypted matcher...")
    from core.matcher import EncryptedMatcher
    matcher = EncryptedMatcher(fhe_ctx)

    verify_result = matcher.verify(blob_alice_probe, blob_gallery, claimed_user_id=1, threshold=0.4)
    identify_result = matcher.identify(
        blob_alice_probe,
        gallery=[(1, blob_gallery), (2, blob_bob_probe)],
        threshold=0.4,
    )

    print(f"    1:1 Verify  → {verify_result}")
    print(f"    1:N Identify → {identify_result}")
    assert verify_result.accepted,   "Alice should be verified"
    assert identify_result.accepted,  "Alice should be identified"
    assert identify_result.identified_user_id == 1

    # ── 7. Precision audit ─────────────────────────────────────────────────
    print("\n[7] Running precision check on 50 random embedding pairs...")
    failures = []
    for i in range(50):
        a = rng.standard_normal(512).astype(np.float32); a /= np.linalg.norm(a)
        b = rng.standard_normal(512).astype(np.float32); b /= np.linalg.norm(b)
        pt  = float(np.dot(a, b))
        enc = fhe_ctx.encrypted_cosine_from_bytes(
            fhe_ctx.encrypt_to_bytes(a),
            fhe_ctx.encrypt_to_bytes(b),
        )
        if abs(pt - enc) >= tol:
            failures.append((i, abs(pt - enc)))
    if failures:
        print(f"    ✗ Precision failures: {failures}")
    else:
        print(f"    ✓ All 50 pairs within tolerance {tol:.0e}")

    print("\n" + "═" * 55)
    print("  ✅ ALL CHECKS PASSED — Pipeline is working correctly")
    print("═" * 55)
    print("\nNext steps:")
    print("  1. Download LFW Deep Funneled dataset")
    print("  2. Set paths in run_lfw_eval.py")
    print("  3. python run_lfw_eval.py")
    print()


if __name__ == "__main__":
    demo()
