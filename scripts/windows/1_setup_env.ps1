# One-time setup for the Lenovo LOQ (RTX 5050, 8 GB).
# Run from the project folder in "Anaconda PowerShell Prompt":
#   powershell -ExecutionPolicy Bypass -File scripts\windows\1_setup_env.ps1

$ErrorActionPreference = "Stop"
$env_name = "oral"

$exists = (conda env list) -match "^\s*$env_name\s"
if ($exists) {
    Write-Host "`n[1/4] Env '$env_name' already exists; reusing it (nothing re-downloaded)." -ForegroundColor Green
} else {
    Write-Host "`n[1/4] Creating conda env '$env_name' (Python 3.11)..." -ForegroundColor Cyan
    conda create -n $env_name python=3.11 -y
}

# PowerShell 5.1 turns a native command's stderr into an error under "Stop", so relax it for this check
$ErrorActionPreference = "Continue"
conda run -n $env_name python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" *> $null
$cuda_ok = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = "Stop"
if ($cuda_ok) {
    Write-Host "`n[2/4] PyTorch with CUDA already installed; skipping the 2.8 GB download." -ForegroundColor Green
} else {
    Write-Host "`n[2/4] Installing PyTorch with CUDA 12.8 (one time, about 2.8 GB)..." -ForegroundColor Cyan
    conda run -n $env_name --no-capture-output pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
}

Write-Host "`n[3/4] Installing project requirements..." -ForegroundColor Cyan
conda run -n $env_name --no-capture-output pip install -r requirements.txt

Write-Host "`n[4/4] Checking the GPU..." -ForegroundColor Cyan
conda run -n $env_name --no-capture-output python -c @"
import torch
ok = torch.cuda.is_available()
print('CUDA available:', ok)
if ok:
    print('GPU:', torch.cuda.get_device_name(0))
    print('VRAM: %.1f GB' % (torch.cuda.get_device_properties(0).total_memory / 1e9))
    x = torch.randn(2048, 2048, device='cuda', dtype=torch.float16)
    print('Test matmul OK:', (x @ x).shape)
else:
    print('No GPU. Check the NVIDIA driver is up to date, then re-run this script.')
"@

Write-Host "`nDone. Next: scripts\windows\2_run_caries.ps1" -ForegroundColor Green
