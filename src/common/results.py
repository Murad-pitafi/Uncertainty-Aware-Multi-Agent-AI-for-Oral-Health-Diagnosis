"""
One results format for every agent, on every machine.

Each evaluation calls save_result(), which writes

    results/<agent>/<model>/<timestamp>_<host>/result.json   (+ copies of its figures)

result.json holds the metrics and everything needed to report the run: hardware,
software versions, git commit, seed and arguments. Runs from the laptop, Kaggle or a
rented GPU look identical. Copy each machine's results/ folder into the repo's
results/ folder and run tools/collect_results.py to build the paper tables.
"""
import datetime as dt
import json
import os
import platform
import shutil
import socket
import subprocess

RESULTS_ROOT = os.environ.get("RESULTS_ROOT", "results")


def _machine():
    info = {"host": socket.gethostname(), "os": platform.platform(), "python": platform.python_version()}
    if os.path.exists("/kaggle"):
        info["platform"] = "kaggle"
    elif platform.system() == "Windows":
        info["platform"] = "laptop"
    else:
        info["platform"] = "linux"
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_vram_gb"] = round(p.total_memory / 1e9, 1)
        else:
            info["gpu"] = "cpu"
    except ImportError:
        pass
    return info


def _git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _code_hash():
    """sha256 over every .py file under src/ and tools/, in path order."""
    import hashlib
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    h = hashlib.sha256()
    for sub in ("src", "tools"):
        for dirpath, _, files in sorted(os.walk(os.path.join(root, sub))):
            for fn in sorted(files):
                if fn.endswith(".py"):
                    p = os.path.join(dirpath, fn)
                    h.update(os.path.relpath(p, root).encode())
                    h.update(open(p, "rb").read())
    return h.hexdigest()


def save_result(agent, model, metrics, args=None, extra=None, files=(), eval_split="test", notes=""):
    """
    agent:   "caries" | "oral_cancer" | "gingivitis" | "llm" | "vlm" | "self_awareness"
    model:   short model name, e.g. "unet", "yolov8s", "efficientnet_b4_cbam"
    metrics: flat dict of headline numbers (accuracy, f1, iou, auc, map50, ...)
    extra:   anything else worth keeping (per-class report, confusion matrix, calibration)
    files:   figure/CSV paths to copy next to result.json
    """
    machine = _machine()
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = os.path.join(RESULTS_ROOT, agent, model, f"{stamp}_{machine['platform']}")
    n = 1
    while os.path.exists(run_dir):  # several results in the same second (fast baselines)
        n += 1
        run_dir = os.path.join(RESULTS_ROOT, agent, model, f"{stamp}_{machine['platform']}_{n}")
    os.makedirs(run_dir)

    record = {
        "agent": agent,
        "model": model,
        "eval_split": eval_split,
        "timestamp_utc": stamp,
        "metrics": {k: (None if v is None else float(v)) for k, v in metrics.items()},
        "machine": machine,
        "git_commit": _git_commit(),
        "code_sha256": _code_hash(),  # stands in for the commit where there is no git checkout (Kaggle)
        "args": {k: v for k, v in (vars(args).items() if args is not None else {}) if "token" not in k.lower()},
        "extra": extra or {},
        "notes": notes,
    }
    with open(os.path.join(run_dir, "result.json"), "w") as f:
        json.dump(record, f, indent=2, default=str)
    for path in files:
        if path and os.path.exists(path):
            shutil.copy2(path, run_dir)
    print(f"Result recorded: {run_dir}")
    return run_dir
