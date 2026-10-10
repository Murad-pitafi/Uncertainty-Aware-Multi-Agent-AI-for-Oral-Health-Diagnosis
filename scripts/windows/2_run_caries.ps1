# Caries agent on the laptop, using the dataset authors' official split
# (6,312 images: 5,050 train / 631 valid / 631 test).
#
#   powershell -ExecutionPolicy Bypass -File scripts\windows\2_run_caries.ps1 -Job yolo-paper
#
# Jobs (run one at a time, in this order):
#   yolo-paper     YOLOv8s, 640 px, 100 epochs, default settings   ~3 h   reproduces the paper's 0.841
#   yolo-improved  YOLO11s, 1024 px, 150 epochs, cosine LR         ~10 h  overnight; aims above the paper
#   unet           U-Net + Dice loss, 15 epochs, then test-set eval ~1-2 h
#   all            the three above in sequence
# Interrupted? Same command plus -Resume.

param([ValidateSet("yolo-paper", "yolo-improved", "unet", "all")][string]$Job = "yolo-paper",
      [switch]$Resume, [string]$CondaEnv = "ai")
$ErrorActionPreference = "Stop"
function Run($cmd) {
    Write-Host "`n> $cmd" -ForegroundColor Cyan
    conda run -n $CondaEnv --no-capture-output cmd /c $cmd
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $cmd" }
}
$r = if ($Resume) { "--resume" } else { "" }

# Data: fetches only "Benchmarking Dataset.zip" (1.6 GB); resumes after drops; skips if done
Run "python data/download_caries_dataset.py --out data/caries_raw"

if ($Job -in @("yolo-paper", "all")) {
    Run "python src/caries_agent/train_yolov8.py --data-root data/caries_raw --preset paper --batch 16 --workers 2 $r"
}
if ($Job -in @("yolo-improved", "all")) {
    # batch -1 = Ultralytics picks the largest batch that fits ~60% of the 8 GB
    Run "python src/caries_agent/train_yolov8.py --data-root data/caries_raw --preset improved --batch -1 --workers 2 $r"
}
if ($Job -in @("unet", "all")) {
    Run "python src/caries_agent/train_unet.py --data-root data/caries_raw --epochs 15 --batch-size 8 --num-workers 2 $r"
    Run "python src/caries_agent/evaluate.py --data-root data/caries_raw --checkpoint checkpoints/unet_caries.pt --split test"
}

Write-Host "`nDone. Numbers to report are the TEST lines. Paper tables: python tools/collect_results.py" -ForegroundColor Green
