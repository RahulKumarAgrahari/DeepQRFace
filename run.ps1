# run.ps1 - launches run_lfw_eval.py with portable Python 3.11 + CUDA
$PyExe = Join-Path $PSScriptRoot "python311\python.exe"
& $PyExe run_lfw_eval.py

