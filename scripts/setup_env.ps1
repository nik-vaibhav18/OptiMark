# Create the dev conda environment `optimark` and install everything (needs internet; dev machine only).
#   powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (conda env list | Select-String -Pattern "^optimark\s")) {
    conda create -n optimark python=3.11 -y
}
# onnxruntime-gpu 1.22.x is the last line built for CUDA 12 (newer ones target CUDA 13, which needs a newer driver).
# The nvidia-*-cu12 wheels bring CUDA + cuDNN along, so no system CUDA install is required.
conda run -n optimark python -m pip install -r requirements.lock
conda run -n optimark python -m pip install -e . --no-deps
conda run -n optimark python -m pip install pytest ruff gdown conda-pack

Write-Host "`nNext:"
Write-Host "  conda activate optimark"
Write-Host "  python scripts/assets.py download-models      # YuNet + SFace + RetinaFace weights (needs internet)"
Write-Host "  # RetinaFace -> ONNX needs torch once, in a throwaway env (see README: Setup)"
Write-Host "  python scripts/assets.py prepare-chokepoint --enroll"
Write-Host "  optimark eval --apply"
