# Face Biometric Authentication — ArcFace + CKKS FHE

Secure face authentication using **ArcFace (iResNet-50)** embeddings protected
by **CKKS Fully Homomorphic Encryption** (TenSEAL / Microsoft SEAL).

All matching is done entirely in the encrypted domain — the server never sees
raw face embeddings, only ciphertexts and a decrypted scalar score.

---

## Installation (copy-paste in order)

### Step 1 — Python environment

```bash
# Python 3.10 or 3.11 recommended (TenSEAL wheels are available for these)
python --version   # check you have 3.10 or 3.11

# Create virtual environment
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate
```

### Step 2 — Core packages

```bash
pip install --upgrade pip

# PyTorch (CPU — works fine for inference on iResNet-50)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# If you have a CUDA GPU (optional, faster embedding extraction):
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Step 3 — TenSEAL (CKKS FHE)

```bash
pip install tenseal
```

> TenSEAL has prebuilt wheels for Python 3.10 and 3.11 on Windows/macOS/Linux.
> If it fails, try: `pip install tenseal==0.3.14`

### Step 4 — InsightFace (ArcFace model)

```bash
pip install insightface onnxruntime

# On Windows you may need the Visual C++ build tools if there's no wheel:
# https://visualstudio.microsoft.com/visual-cpp-build-tools/
```

### Step 5 — Remaining dependencies

```bash
pip install opencv-python numpy scipy scikit-learn matplotlib seaborn pandas tqdm loguru pydantic rich
```

### Full one-liner (after activating venv)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install tenseal insightface onnxruntime opencv-python numpy scipy scikit-learn matplotlib seaborn pandas tqdm loguru pydantic rich
```

---

## Dataset Setup

### Download LFW Deep Funneled

```bash
# Option A — wget (Linux/macOS)
wget http://vis-www.cs.umass.edu/lfw/lfw-deepfunneled.tgz
tar -xzf lfw-deepfunneled.tgz

# Option B — curl
curl -O http://vis-www.cs.umass.edu/lfw/lfw-deepfunneled.tgz
tar -xzf lfw-deepfunneled.tgz

# Option C — Windows PowerShell
Invoke-WebRequest -Uri "http://vis-www.cs.umass.edu/lfw/lfw-deepfunneled.tgz" -OutFile "lfw-deepfunneled.tgz"
# Then extract with 7-Zip or WinRAR

# Download the pairs file
wget http://vis-www.cs.umass.edu/lfw/pairs.txt
# or:
curl -O http://vis-www.cs.umass.edu/lfw/pairs.txt
```

### Expected directory structure

```
face_auth_fhe/           ← project root
├── lfw-deepfunneled/    ← extracted dataset
│   ├── Aaron_Eckhart/
│   │   └── Aaron_Eckhart_0001.jpg
│   ├── Aaron_Peirsol/
│   │   ├── Aaron_Peirsol_0001.jpg
│   │   └── Aaron_Peirsol_0002.jpg
│   └── ... (5749 identities, 13,233 images total)
├── pairs.txt            ← standard LFW 6000-pair evaluation protocol
├── run_lfw_eval.py      ← main evaluation script
├── demo.py              ← quick smoke test (no images needed)
└── ...
```

---

## Running in VS Code

### Step 1 — Verify installation

```bash
python demo.py
```

Expected output:
```
[1] Initialising CKKS context...        ✓ CKKS context ready
[2] Creating synthetic embeddings...    plaintext scores printed
[3] Encrypting embeddings...            ✓ blob size shown
[4] Encrypted cosine similarity...      ✓ FHE precision OK
[5] DB storage...                       ✓ Score recomputed from DB
[6] Matcher...                          ✓ ACCEPTED / IDENTIFIED
[7] Precision audit 50 pairs...         ✓ All within tolerance
✅ ALL CHECKS PASSED
```

### Step 2 — Quick LFW test (100 pairs)

Open `run_lfw_eval.py` and set:

```python
LFW_ROOT   = Path("lfw-deepfunneled")
PAIRS_FILE = Path("pairs.txt")
QUICK_TEST = True   # only 100 pairs, fast
USE_FHE    = False  # plaintext first to verify ArcFace accuracy
```

```bash
python run_lfw_eval.py
```

### Step 3 — Full LFW evaluation with FHE

```python
QUICK_TEST = False
USE_FHE    = True   # full encrypted pipeline
```

```bash
python run_lfw_eval.py
```

> ⚠️  With `USE_FHE=True`, each pair takes ~50–200ms on CPU.
> Full 6000 pairs ≈ **10–20 minutes**.
> Start with `QUICK_TEST=True` and `USE_FHE=False` to confirm ArcFace is working (~30 seconds).

---

## VS Code setup tips

1. Open the `face_auth_fhe/` folder as your workspace root
2. Select the venv interpreter: `Ctrl+Shift+P` → "Python: Select Interpreter" → choose `venv`
3. Set `run_lfw_eval.py` as the run target
4. The `results/lfw/` folder will appear after running with plots + CSV

---

## Expected Results (ArcFace iResNet-50 on LFW)

| Metric           | Expected (plaintext) | With CKKS FHE |
|------------------|---------------------|---------------|
| AUC-ROC          | ≥ 0.995             | same ± 1e-3   |
| EER              | ~0.5%               | same ± 1e-3   |
| TAR @ FAR=0.001  | ~98%                | same          |
| FHE Δ (mean)     | N/A                 | < 1e-4        |
| FHE Δ (max)      | N/A                 | < 1e-3        |

---

## Project structure

```
face_auth_fhe/
├── config.py              — CKKS parameters, thresholds, paths
├── core/
│   ├── detector.py        — RetinaFace detection + Umeyama alignment
│   ├── embedder.py        — ArcFace embedding extraction
│   ├── fhe.py             — CKKS context, encrypt, decrypt, encrypted cosine sim
│   └── matcher.py         — Encrypted 1:1 verify + 1:N identify
├── db/database.py         — SQLite with encrypted BLOB storage
├── auth/
│   ├── enroll.py          — Enrollment pipeline
│   └── authenticate.py    — Full auth pipeline with timing
├── eval/
│   ├── metrics.py         — TAR@FAR, EER, AUC-ROC, FHE precision, plots
│   └── lfw_eval.py        — LFW Deep Funneled evaluation + 10-fold CV
├── keys/                  — CKKS keys (auto-created, keep secret)
├── demo.py                — Smoke test, no images needed
├── run_lfw_eval.py        — Main LFW evaluation entry point
└── requirements.txt
```

---

## API usage

```python
from face_auth_fhe import FaceAuthSystem

# Initialise (loads models, creates CKKS keys on first run)
sys = FaceAuthSystem()

# Enrol
sys.enroll("Alice", ["alice1.jpg", "alice2.jpg"])

# 1:1 Verify
result, timing = sys.verify("probe.jpg", claimed_user_id=1)
print(result)   # ✓ ACCEPTED | user_id=1 | score=0.7821

# 1:N Identify
result, timing = sys.identify("probe.jpg")
print(result)   # ✓ IDENTIFIED | user_id=1 | score=0.7821

# Batch enrol from directory
sys.enroll_directory("dataset/")   # subfolders = identity names

# Evaluate on custom score list
report = sys.evaluate(scores, labels, output_dir="results/")

# Benchmark
bench = sys.benchmark(image_list, user_id=1, n=20)
```
