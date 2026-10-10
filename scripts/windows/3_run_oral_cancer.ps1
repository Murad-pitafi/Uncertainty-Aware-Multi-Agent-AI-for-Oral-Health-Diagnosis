# Oral cancer agent on the laptop: download, check, prepare, train, evaluate.
#   powershell -ExecutionPolicy Bypass -File scripts\windows\3_run_oral_cancer.ps1 -Token "<token from Zenodo email>"
# Interrupted? Same command plus -Resume (download and training both pick up where they stopped).
# Already have the cache (e.g. made on Kaggle)? Put it in data\oral_cancer_cache and skip -Token.

param([string]$Token = "", [switch]$Resume, [int]$Epochs = 30, [int]$Batch = 8)
$ErrorActionPreference = "Stop"
function Run($cmd) {
    Write-Host "`n> $cmd" -ForegroundColor Cyan
    conda run -n ai --no-capture-output cmd /c $cmd
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $cmd" }
}
$r = if ($Resume) { "--resume" } else { "" }

if (-not (Test-Path "data\oral_cancer_cache")) {
    if ($Token -eq "") { throw "No cache found. Pass -Token so the dataset can be downloaded." }
    $env:ZENODO_TOKEN = $Token
    # 5.9 GB; resumes on failure and checks MD5s. Never print or commit the token.
    Run "python data/download_oral_cancer_dataset.py --out data/oral_cancer_raw --delete-zip"
    Run "python src/oral_cancer_agent/inspect_dataset.py --raw-dir data/oral_cancer_raw"
    Write-Host "`nCheck the 'Detected ->' line above: image / patient / label columns." -ForegroundColor Yellow
    Read-Host "Press Enter if they look right (Ctrl+C to stop)"
    Run "python src/oral_cancer_agent/train.py --prepare-only --num-workers 2"
}

# Batch 8 fits 8 GB with mixed precision. Out-of-memory? Re-run with -Batch 6.
Run "python src/oral_cancer_agent/train.py --epochs $Epochs --batch-size $Batch --num-workers 2 $r"
Run "python src/oral_cancer_agent/evaluate.py --num-workers 2"

Write-Host "`nDone. Metrics and figures: checkpoints\oral_cancer\eval\" -ForegroundColor Green
