"""
run_lfw_eval.py

Full LFW Deep Funneled evaluation: ArcFace (buffalo_sc) + CKKS FHE (TenSEAL)

Each run automatically creates a uniquely named results folder:
  results/lfw/
    2026-03-18_14-30_FHE-ON_6000pairs/
    2026-03-18_15-00_FHE-OFF_100pairs_quicktest/
    2026-03-18_15-30_FHE-ON_200pairs_precision200/
    ...
"""

import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# =============================================================================
# USER CONFIG
# =============================================================================

LFW_ROOT   = PROJECT_ROOT / "lfw-deepfunneled"
PAIRS_FILE = PROJECT_ROOT / "pairs.csv"

USE_FHE           = False    # True = full CKKS encrypted pipeline
                             # False = plaintext baseline (~10x faster)

RUN_10FOLD_CV     = True    # standard 10-fold cross-validation
QUICK_TEST        = False   # True = only 100 pairs (sanity check)
MAX_PAIRS         = 100 if QUICK_TEST else None

FHE_PRECISION_SAMPLE = 200  # pairs used for encrypted-vs-plaintext precision audit

# =============================================================================


def make_run_folder() -> Path:
    """
    Auto-generate a descriptive, timestamped output folder name.
    Examples:
      2026-03-18_14-30_FHE-ON_6000pairs
      2026-03-18_14-30_FHE-OFF_100pairs_quicktest
    """
    ts       = datetime.now().strftime("%Y-%m-%d_%H-%M")
    fhe_tag  = "FHE-ON" if USE_FHE else "FHE-OFF"
    n_tag    = f"{MAX_PAIRS}pairs" if QUICK_TEST else "6000pairs"
    qt_tag   = "_quicktest" if QUICK_TEST else ""
    cv_tag   = "_10foldCV" if (RUN_10FOLD_CV and not QUICK_TEST) else ""

    folder_name = f"{ts}_{fhe_tag}_{n_tag}{qt_tag}{cv_tag}"
    run_dir = PROJECT_ROOT / "results" / "lfw" / folder_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def check_dataset():
    errors = []
    if not LFW_ROOT.exists():
        errors.append(f"  x LFW root not found: {LFW_ROOT}")
    if not PAIRS_FILE.exists():
        errors.append(f"  x Pairs file not found: {PAIRS_FILE}")
    if errors:
        print("\n" + "=" * 60)
        print("  DATASET NOT FOUND")
        print("=" * 60)
        for e in errors:
            print(e)
        print("=" * 60)
        sys.exit(1)

    n_ids  = sum(1 for p in LFW_ROOT.iterdir() if p.is_dir())
    n_imgs = sum(1 for p in LFW_ROOT.rglob("*.jpg"))
    print(f"  OK Dataset : {n_ids} identities, {n_imgs} images")
    print(f"  OK Pairs   : {PAIRS_FILE.name}")


def main():
    output_dir = make_run_folder()

    print("\n" + "=" * 65)
    print("  LFW DEEP FUNNELED — ArcFace + CKKS FHE Evaluation")
    print("=" * 65)
    print(f"  Project root : {PROJECT_ROOT}")
    print(f"  Results dir  : {output_dir}")
    print(f"  FHE          : {'ON' if USE_FHE else 'OFF (plaintext baseline)'}")
    print(f"  Pairs        : {'ALL 6000' if not QUICK_TEST else str(MAX_PAIRS) + ' (quick test)'}")
    print(f"  10-fold CV   : {'YES' if RUN_10FOLD_CV and not QUICK_TEST else 'NO'}")
    print(f"  Plots        : 300 DPI")

    # ── 1. Dataset check ───────────────────────────────────────────────────
    print("\n[1/5] Checking dataset...")
    check_dataset()

    # ── 2. CKKS context ────────────────────────────────────────────────────
    print("\n[2/5] Initialising CKKS context...")
    t0 = time.perf_counter()
    from core.fhe import FHEContext
    fhe_ctx = FHEContext()
    fhe_ctx.load_or_create()
    print(f"      Done in {time.perf_counter()-t0:.1f}s")

    # ── 3. ArcFace model ───────────────────────────────────────────────────
    print("\n[3/5] Loading ArcFace model...")
    t0 = time.perf_counter()
    from core.embedder import ArcFaceEmbedder
    embedder = ArcFaceEmbedder()
    print(f"      Done in {time.perf_counter()-t0:.1f}s")

    # ── 4. Evaluation ──────────────────────────────────────────────────────
    print(f"\n[4/5] Running evaluation...")
    if QUICK_TEST:
        print(f"      Quick test: {MAX_PAIRS} pairs only")
    if USE_FHE:
        print("      FHE ON: ~40-200ms/pair on CPU. Full 6000-pair run ~4-20 min.")

    from eval.lfw_eval import LFWEvaluator
    evaluator = LFWEvaluator(
        lfw_root=LFW_ROOT,
        pairs_file=PAIRS_FILE,
        embedder=embedder,
        fhe_ctx=fhe_ctx,
        use_fhe=USE_FHE,
    )

    report = evaluator.run(
        output_dir=output_dir,
        max_pairs=MAX_PAIRS,
        fhe_precision_sample=FHE_PRECISION_SAMPLE,
    )

    # ── 5. 10-fold CV ──────────────────────────────────────────────────────
    if RUN_10FOLD_CV and not QUICK_TEST:
        print("\n[5/5] Running 10-fold cross-validation...")
        import json
        cv = evaluator.run_10fold_cv(output_dir=output_dir)
        cv_path = output_dir / "lfw_10fold_cv.json"
        cv_path.write_text(json.dumps(cv, indent=2), encoding="utf-8")
        print(f"      Saved -> {cv_path}")
    else:
        print("\n[5/5] Skipping 10-fold CV")

    # ── Save run config ────────────────────────────────────────────────────
    config_txt = "\n".join([
        "RUN CONFIGURATION",
        "=" * 40,
        f"Timestamp    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"FHE          : {'ON' if USE_FHE else 'OFF'}",
        f"Pairs        : {'ALL 6000' if not QUICK_TEST else str(MAX_PAIRS)}",
        f"Quick test   : {QUICK_TEST}",
        f"10-fold CV   : {RUN_10FOLD_CV and not QUICK_TEST}",
        f"FHE precision sample : {FHE_PRECISION_SAMPLE}",
        f"LFW root     : {LFW_ROOT}",
        f"Pairs file   : {PAIRS_FILE}",
        f"Output dir   : {output_dir}",
    ])
    (output_dir / "run_config.txt").write_text(config_txt, encoding="utf-8")

    # ── Done ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print(f"  Results saved to:")
    print(f"    {output_dir}")
    print()
    if output_dir.exists():
        for f in sorted(output_dir.iterdir()):
            size = f.stat().st_size
            size_str = f"{size/1024:.1f} KB" if size < 1e6 else f"{size/1e6:.1f} MB"
            print(f"    {f.name:<45} {size_str}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
