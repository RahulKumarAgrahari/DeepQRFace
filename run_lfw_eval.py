"""
run_lfw_eval.py  ← RUN THIS FILE IN VS CODE

Full LFW Deep Funneled evaluation: ArcFace iResNet-50 + CKKS FHE (TenSEAL)
"""

import sys
import time
from pathlib import Path

# ── Fix import paths — must come before any project imports ───────────────────
# Adds the project root to sys.path so 'core', 'eval', 'db', 'auth' are found
# regardless of which directory you launch the script from.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ═════════════════════════════════════════════════════════════════════════════
# ▶ USER CONFIG — edit these paths before running
# ═════════════════════════════════════════════════════════════════════════════

LFW_ROOT   = PROJECT_ROOT / "lfw-deepfunneled"   # folder containing identity subfolders
PAIRS_FILE = PROJECT_ROOT / "pairs.csv"           # your comma-separated pairs file

OUTPUT_DIR = PROJECT_ROOT / "results" / "lfw"    # where to save plots + CSV

USE_FHE           = True    # True  = encrypted cosine sim (full pipeline)
                             # False = plaintext only (fast baseline, ~10x faster)

RUN_10FOLD_CV     = True    # run standard 10-fold cross-validation after main eval
QUICK_TEST        = False   # True = only 100 pairs (fast sanity check)
MAX_PAIRS         = 100 if QUICK_TEST else None

FHE_PRECISION_SAMPLE = 200  # pairs to use for encrypted-vs-plaintext precision audit

# ═════════════════════════════════════════════════════════════════════════════


def check_dataset():
    """Verify dataset and pairs file exist before loading heavy models."""
    errors = []

    if not LFW_ROOT.exists():
        errors.append(
            f"  ✗ LFW root not found: {LFW_ROOT}\n"
            f"    Download: http://vis-www.cs.umass.edu/lfw/lfw-deepfunneled.tgz"
        )
    if not PAIRS_FILE.exists():
        errors.append(
            f"  ✗ Pairs file not found: {PAIRS_FILE}\n"
            f"    Expected a .csv file with genuine (3-col) and impostor (4-col) rows."
        )

    if errors:
        print("\n" + "=" * 60)
        print("  DATASET NOT FOUND — fix these before running:")
        print("=" * 60)
        for e in errors:
            print(e)
        print("=" * 60)
        sys.exit(1)

    n_ids  = sum(1 for p in LFW_ROOT.iterdir() if p.is_dir())
    n_imgs = sum(1 for p in LFW_ROOT.rglob("*.jpg"))
    print(f"  ✓ Dataset: {n_ids} identities, {n_imgs} images  ({LFW_ROOT.name})")
    print(f"  ✓ Pairs file: {PAIRS_FILE.name}")


def main():
    print("\n" + "=" * 60)
    print("  LFW DEEP FUNNELED — ArcFace + CKKS FHE Evaluation")
    print("=" * 60)
    print(f"  Project root : {PROJECT_ROOT}")

    # ── 1. Validate dataset ────────────────────────────────────────────────
    print("\n[1/5] Checking dataset...")
    check_dataset()

    # ── 2. Initialise CKKS context ─────────────────────────────────────────
    print("\n[2/5] Initialising CKKS context...")
    t0 = time.perf_counter()
    from core.fhe import FHEContext
    fhe_ctx = FHEContext()
    fhe_ctx.load_or_create()
    print(f"      Done in {time.perf_counter()-t0:.1f}s")

    # ── 3. Load ArcFace model ──────────────────────────────────────────────
    print("\n[3/5] Loading ArcFace model (downloads ~300MB on first run)...")
    t0 = time.perf_counter()
    from core.embedder import ArcFaceEmbedder
    embedder = ArcFaceEmbedder()
    print(f"      Done in {time.perf_counter()-t0:.1f}s")

    # ── 4. Run evaluation ──────────────────────────────────────────────────
    print(f"\n[4/5] Running evaluation (FHE={'ON' if USE_FHE else 'OFF — plaintext baseline'})...")
    if QUICK_TEST:
        print(f"      Quick test: {MAX_PAIRS} pairs only")
    if USE_FHE:
        print("      Note: FHE matching adds ~50-200ms/pair on CPU.")
        print("      Full 6000-pair run ≈ 10-20 min. Use USE_FHE=False first to verify ArcFace accuracy.")

    from eval.lfw_eval import LFWEvaluator
    evaluator = LFWEvaluator(
        lfw_root=LFW_ROOT,
        pairs_file=PAIRS_FILE,
        embedder=embedder,
        fhe_ctx=fhe_ctx,
        use_fhe=USE_FHE,
    )

    report = evaluator.run(
        output_dir=OUTPUT_DIR,
        max_pairs=MAX_PAIRS,
        fhe_precision_sample=FHE_PRECISION_SAMPLE,
    )

    # ── 5. 10-fold cross-validation ────────────────────────────────────────
    if RUN_10FOLD_CV and not QUICK_TEST:
        print("\n[5/5] Running 10-fold cross-validation...")
        import json
        cv = evaluator.run_10fold_cv(output_dir=OUTPUT_DIR)
        cv_path = OUTPUT_DIR / "lfw_10fold_cv.json"
        print(f"      CV results saved → {cv_path}")
    else:
        print("\n[5/5] Skipping 10-fold CV (QUICK_TEST=True or RUN_10FOLD_CV=False)")

    # ── Done ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"  Results saved to: {OUTPUT_DIR}")
    if OUTPUT_DIR.exists():
        for f in sorted(OUTPUT_DIR.iterdir()):
            print(f"    {f.name}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
