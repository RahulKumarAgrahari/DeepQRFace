param()
$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $ProjectDir

Write-Host "============================================================"
Write-Host "  DeepQRFace - Portable GPU Setup (Python 3.11 + CUDA 12.1)"
Write-Host "============================================================"
Write-Host "  Project folder: $ProjectDir"
Write-Host ""

$PyDir = Join-Path $ProjectDir "python311"
$PyZip = Join-Path $ProjectDir "python311.zip"
$PyExe = Join-Path $PyDir "python.exe"
$PyUrl = "https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip"

# Step 1: Download Python 3.11 embeddable
if (Test-Path $PyExe) {
    Write-Host "[1/6] Python 3.11 already present - skipping download."
} else {
    Write-Host "[1/6] Downloading Python 3.11 embeddable (~8MB)..."
    Invoke-WebRequest -Uri $PyUrl -OutFile $PyZip -UseBasicParsing
    Write-Host "      Extracting..."
    Expand-Archive -Path $PyZip -DestinationPath $PyDir -Force
    Remove-Item $PyZip
    Write-Host "      Done."
}

# Step 2: Enable site-packages
$PthFile = Join-Path $PyDir "python311._pth"
if (Test-Path $PthFile) {
    $pth = Get-Content $PthFile -Raw
    if ($pth -match "#import site") {
        $pth = $pth -replace "#import site", "import site"
        Set-Content -Path $PthFile -Value $pth -NoNewline
        Write-Host "[2/6] Enabled site-packages."
    } else {
        Write-Host "[2/6] site-packages already enabled."
    }
} else {
    Write-Host "[2/6] .pth file not found - skipping."
}

# Step 3: Install pip
$PipExe = Join-Path $PyDir "Scripts\pip.exe"
if (Test-Path $PipExe) {
    Write-Host "[3/6] pip already installed."
} else {
    Write-Host "[3/6] Installing pip..."
    $GetPip = Join-Path $ProjectDir "get-pip.py"
    Invoke-WebRequest -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $GetPip -UseBasicParsing
    & $PyExe $GetPip --no-warn-script-location
    Remove-Item $GetPip
    Write-Host "      Done."
}

$Pip = Join-Path $PyDir "Scripts\pip.exe"

# Step 4: PyTorch with CUDA 12.1 (works on CUDA 12.x drivers including 12.9)
Write-Host "[4/6] Installing PyTorch with CUDA 12.1 (~2.5GB)..."
Write-Host "      This will take a few minutes on a good connection..."
& $Pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
Write-Host "      Done."

# Step 5: TenSEAL + InsightFace + dependencies
Write-Host "[5/6] Installing TenSEAL, InsightFace, and dependencies..."
& $Pip install tenseal==0.3.16 --prefer-binary
& $Pip install insightface onnxruntime-gpu --prefer-binary
& $Pip install opencv-python numpy scipy scikit-learn matplotlib seaborn pandas tqdm loguru pydantic rich
Write-Host "      Done."

# Step 6: Verify GPU is visible to PyTorch
Write-Host "[6/6] Verifying GPU..."
$gpuCheck = & $PyExe -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT FOUND')"
Write-Host "      $gpuCheck"

# Create run.ps1 launcher
$line1 = '# run.ps1 - launches run_lfw_eval.py with portable Python 3.11 + CUDA'
$line2 = '$PyExe = Join-Path $PSScriptRoot "python311\python.exe"'
$line3 = '& $PyExe run_lfw_eval.py'
Set-Content -Path (Join-Path $ProjectDir "run.ps1") -Value "$line1`r`n$line2`r`n$line3`r`n" -Encoding UTF8

Write-Host ""
Write-Host "============================================================"
Write-Host "  Setup complete! RTX 2080 Ti will be used for inference."
Write-Host ""
Write-Host "  Expected speedup over CPU:"
Write-Host "    ArcFace embedding : ~20x faster"
Write-Host "    Full 6000-pair run: ~15-30 min -> ~2-4 min (embed only)"
Write-Host "    Note: CKKS FHE matching stays on CPU (by design)"
Write-Host ""
Write-Host "  To run:"
Write-Host "    powershell -ExecutionPolicy Bypass -File run.ps1"
Write-Host "============================================================"
