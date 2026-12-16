"""
Unattended overnight driver (Kaggle or any Linux GPU box). Every stage has a fallback,
and a failure in one stage never stops the next.

  A. Oral cancer data
       1. CSV/JSON from Zenodo (small; needs ZENODO_ACCESS_TOKEN or ZENODO_TOKEN)
       2. image cache: attached folder -> attached zip -> full 5.9 GB download + rebuild
          (each candidate is validated: all 3,000 images readable via prepared.csv)
       3. patient-ID check; if IDs can't be recovered, oral cancer is skipped (no leaky split)
  B. Oral cancer 5-fold patient-level CV, for each experiment in --experiments,
       two folds at a time on Kaggle's T4 x2 (one per GPU; a fold that fails in parallel
       is retried alone)
       (E0 image only, E1 + metadata, E2 + metadata at 448 px, E3 ConvNeXt-T + metadata),
       after a metadata-only baseline (CPU, ~1 min)
       each fold: train -> out of memory? fresh at batch 8 : retry once with --resume -> evaluate
       paper tables (tools/cv_summary.py) are refreshed after every experiment
  C. Caries: --caries diagnose (download + image counts per split, no training),
       or paper / improved YOLO: both GPUs -> on failure, single GPU at half batch
  Budget guard: stops starting new work once --budget-hours is used, so the GPU quota
  and Kaggle's 12 h limit are never blown. Results + logs are re-zipped after every
  step, so even a killed session leaves usable output.

Usage (from the repo root):
    python tools/overnight.py --budget-hours 9
    python tools/overnight.py --experiments E0,E1,E2,E3 --caries none
    python tools/overnight.py --skip-caries      # oral cancer only
    python tools/overnight.py --dry-run          # print the plan, run nothing
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

RAW = "data/oral_cancer_raw"
CACHE = "data/oral_cancer_cache"
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
FILES = {"Annotation.json": "b42197d2fb8b5b0ac25ede217cc4e47e",
         "Imagewise_Data.csv": "e846f36f4cb65b890a0fabfcef09f9d8",
         "Patientwise_Data.csv": "659bdd55b9b823befdbeec3ddd750e32",
         "Images.zip": "7368370e5e49d298c1c3dba565d9fdb4"}

T0 = time.time()
STATUS = {}
import threading  # noqa: E402
LOCK = threading.Lock()


def log(msg):
    stamp = time.strftime("%H:%M:%S")
    line = f"[{stamp} +{(time.time() - T0) / 3600:.2f}h] {msg}"
    with LOCK:
        print(line, flush=True)
        with open("logs/overnight.log", "a") as f:
            f.write(line + "\n")


def hours_used():
    return (time.time() - T0) / 3600


def run(cmd, logname, timeout_h=None, dry=False):
    """Run a shell command, log everything, return the exit code. Never raises."""
    log(f"RUN {cmd}")
    if dry:
        return 0
    import signal
    with open(f"logs/{logname}", "a") as f:
        # own process group, so a timeout also stops DDP workers and data loaders, freeing the GPU
        p = subprocess.Popen(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = p.wait(timeout=None if timeout_h is None else max(60, timeout_h * 3600))
        except subprocess.TimeoutExpired:
            rc = 124
            log(f"TIMEOUT after {timeout_h:.2f} h: {cmd}")
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(p.pid, sig)
                    p.wait(timeout=60)
                    break
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    continue
    tail = open(f"logs/{logname}", errors="replace").read().replace("\r", "\n").splitlines()
    tail = [l for l in tail if "it/s" not in l and "s/it" not in l][-12:]
    print("\n".join("    " + l for l in tail), flush=True)
    log(f"exit {rc}")
    return rc


def snapshot():
    """Re-zip results + logs (small) so partial progress always survives."""
    path = os.path.join(OUT_DIR, "results_overnight.zip")
    tmp = path + f".{threading.get_ident()}.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for top in ("results", "logs"):
            for dp, _, fns in os.walk(top):
                for fn in fns:
                    z.write(os.path.join(dp, fn))
        z.writestr("STATUS.json", json.dumps(STATUS, indent=2))
    os.replace(tmp, path)


# ---------------------------------------------------------------- A. oral cancer data
def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def fetch(name, token):
    import requests
    dest, want = os.path.join(RAW, name), FILES[name]
    if os.path.exists(dest) and md5(dest) == want:
        return True
    url = f"https://zenodo.org/api/records/10664056/files/{name}/content"
    for attempt in range(40):
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        h = {"Authorization": f"Bearer {token}", **({"Range": f"bytes={have}-"} if have else {})}
        try:
            with requests.get(url, headers=h, stream=True, timeout=(30, 120)) as r:
                if r.status_code == 416:
                    break
                if "text/html" in r.headers.get("content-type", "") or r.status_code not in (200, 206):
                    log(f"Zenodo refused {name}: HTTP {r.status_code}")
                    return False
                with open(dest, "ab" if r.status_code == 206 else "wb") as f:
                    for b in r.iter_content(1 << 20):
                        f.write(b)
            if md5(dest) == want:
                break
        except Exception as e:  # network drops, timeouts
            log(f"drop on {name} ({type(e).__name__}); resuming at {have / 1e6:.0f} MB")
            time.sleep(min(60, 5 * (attempt + 1)))
    ok = os.path.exists(dest) and md5(dest) == want
    log(f"{name}: {'MD5 OK' if ok else 'FAILED'}")
    return ok


def cache_valid(path, min_images=2900, size=512):
    from oral_cancer_agent.data import load_prepared
    try:
        t = load_prepared(path, size)
        return t is not None and len(t) >= min_images
    except Exception as e:
        log(f"cache at {path} unreadable: {type(e).__name__}: {e}")
        return False


def use_cache(src):
    if os.path.islink(CACHE) or os.path.exists(CACHE):
        if os.path.islink(CACHE):
            os.unlink(CACHE)
        else:
            shutil.rmtree(CACHE)
    os.makedirs("data", exist_ok=True)
    os.symlink(os.path.abspath(src), CACHE)


def prepare_oral_cancer_data(args):
    token = os.environ.get("ZENODO_ACCESS_TOKEN") or os.environ.get("ZENODO_TOKEN")
    os.makedirs(RAW, exist_ok=True)
    if not token:
        log("No Zenodo token in the environment: oral cancer skipped")
        return False
    if args.dry_run:
        log("DRY: would fetch CSV/JSON, look for a cache, else download images")
        return True
    for n in ("Annotation.json", "Imagewise_Data.csv", "Patientwise_Data.csv"):
        if not fetch(n, token):
            return False

    # 1) local cache from an earlier run in this session
    if cache_valid(CACHE, args.min_images, args.cache_size):
        log("Using existing local cache")
        return True
    # 2) attached cache folder(s)
    for p in sorted(glob.glob(f"{args.input_root}/**/{args.cache_size}_crop/prepared.csv", recursive=True)):
        cand = os.path.dirname(os.path.dirname(p))
        if cache_valid(cand, args.min_images, args.cache_size):
            use_cache(cand)
            log(f"Using attached cache folder {cand}")
            return True
        log(f"Attached cache {cand} is incomplete; trying next option")
    # 3) attached cache zip(s)
    for z in sorted(glob.glob(f"{args.input_root}/**/*oral_cancer_cache*.zip", recursive=True)):
        try:
            tgt = "data/_cache_unzip"
            shutil.rmtree(tgt, ignore_errors=True)
            zipfile.ZipFile(z).extractall(tgt)
            for p in glob.glob(f"{tgt}/**/{args.cache_size}_crop/prepared.csv", recursive=True):
                cand = os.path.dirname(os.path.dirname(p))
                if cache_valid(cand, args.min_images, args.cache_size):
                    use_cache(cand)
                    log(f"Using cache extracted from {z}")
                    return True
        except Exception as e:
            log(f"cache zip {z} failed: {type(e).__name__}: {e}")
    # 4) rebuild from Zenodo
    log("No valid cache: downloading the 5.9 GB of images and rebuilding (~90 min)")
    if os.path.islink(CACHE):
        os.unlink(CACHE)
    if not fetch("Images.zip", token):
        return False
    try:
        zipfile.ZipFile(os.path.join(RAW, "Images.zip")).extractall(os.path.join(RAW, "images"))
        os.remove(os.path.join(RAW, "Images.zip"))
    except Exception as e:
        log(f"extracting Images.zip failed: {e}")
        return False
    rc = run(f"python src/oral_cancer_agent/train.py --prepare-only --num-workers 2 --cache-size {args.cache_size}",
             "prepare.log")
    shutil.rmtree(os.path.join(RAW, "images"), ignore_errors=True)
    return rc == 0 and cache_valid(CACHE, args.min_images, args.cache_size)


def patient_ids_ok(args):
    from oral_cancer_agent.data import attach_metadata, load_prepared, refresh_patient_ids
    try:
        t = refresh_patient_ids(load_prepared(CACHE, args.cache_size), RAW)
        n = int(t.patient_id.nunique())
        STATUS["oral_cancer_patients"] = n
        log(f"Patient IDs OK: {n} patients, {len(t)} images")
    except Exception as e:
        log(f"Patient IDs not recoverable -> oral cancer CV skipped. {e}")
        return False
    try:
        attach_metadata(t, RAW)
        STATUS["metadata"] = "ok"
    except Exception as e:
        kept = [x for x in args.experiments.split(",") if "--meta" not in EXPERIMENTS.get(x.strip(), ("", ""))[1]]
        log(f"Metadata unavailable ({e}); running only {kept}")
        STATUS["metadata"] = f"unavailable: {e}"
        args.experiments = ",".join(kept)
    return True


# ---------------------------------------------------------------- B. oral cancer CV
# Run in this order; the budget guard stops before a fold that would not finish, so the
# early experiments (the main comparison) are always complete first.
EXPERIMENTS = {
    "E0": ("image only, EfficientNet-B4 380 px", "--img-size 380"),
    "E1": ("+ patient metadata, 380 px", "--img-size 380 --meta"),
    "E2": ("+ patient metadata, 448 px", "--img-size 448 --meta"),
    "E3": ("ConvNeXt-T + metadata, 384 px", "--img-size 384 --meta --backbone convnext_tiny"),
    # ---- new experiments: pretrained foundation backbones + LoRA, single models, picked by validation accuracy
    "C1": ("DINOv2-B + LoRA + metadata, 448 px",
           "--meta --backbone dinov2_b --img-size 448 --adapter lora --lora-rank 16 --select acc "
           "--sampler-power 0.25 --epochs 40 --patience 12 --lr 2e-4 --batch-size 16"),
    "C2": ("DINOv2-L + LoRA + metadata, 448 px",
           "--meta --backbone dinov2_l --img-size 448 --adapter lora --lora-rank 16 --select acc "
           "--sampler-power 0.25 --epochs 40 --patience 12 --lr 2e-4 --batch-size 8 --grad-ckpt"),
    "C3": ("BiomedCLIP ViT-B/16 + LoRA + metadata, 224 px",
           "--meta --backbone biomedclip --img-size 224 --adapter lora --lora-rank 16 --select acc "
           "--sampler-power 0.25 --epochs 40 --patience 12 --lr 2e-4 --batch-size 32"),
    "C4": ("MedSigLIP-448 + LoRA + metadata, 448 px",
           "--meta --backbone medsiglip --img-size 448 --adapter lora --lora-rank 16 --select acc "
           "--sampler-power 0.25 --epochs 40 --patience 12 --lr 2e-4 --batch-size 8 --grad-ckpt"),
    "C5": ("Supervised ViT-B/16 (IN-21k) + LoRA + metadata, 384 px",
           "--meta --backbone vit_b --img-size 384 --adapter lora --lora-rank 16 --select acc "
           "--sampler-power 0.25 --epochs 40 --patience 12 --lr 2e-4 --batch-size 16"),
    # ---- full fine-tuning: every backbone weight trains, layer-wise LR decay 0.75, stochastic depth 0.1
    "C6": ("DINOv2-B full fine-tune + metadata, 448 px",
           "--meta --backbone dinov2_b --img-size 448 --adapter full --layer-decay 0.75 --drop-path 0.1 "
           "--select acc --sampler-power 0.25 --epochs 30 --patience 10 --lr 4e-5 --batch-size 16 --grad-ckpt"),
    "C7": ("Supervised ViT-B/16 full fine-tune + metadata, 384 px",
           "--meta --backbone vit_b --img-size 384 --adapter full --layer-decay 0.75 --drop-path 0.1 "
           "--select acc --sampler-power 0.25 --epochs 30 --patience 10 --lr 4e-5 --batch-size 16 --grad-ckpt"),
    # ---- data-side experiments on the C1 recipe (DINOv2-B + LoRA, 448 px); flip TTA at test as before
    "D1": ("C1 + colour-safe augmentation + colour constancy",
           "--meta --backbone dinov2_b --img-size 448 --adapter lora --lora-rank 16 --select acc "
           "--sampler-power 0.25 --epochs 40 --patience 12 --lr 2e-4 --batch-size 16 "
           "--aug colorsafe --color-constancy --mix-mode mixup --name-suffix _cs"),
    "D2": ("D1 + noise-robust loss (generalized cross-entropy)",
           "--meta --backbone dinov2_b --img-size 448 --adapter lora --lora-rank 16 --select acc "
           "--sampler-power 0.25 --epochs 40 --patience 12 --lr 2e-4 --batch-size 16 "
           "--aug colorsafe --color-constancy --mix-mode mixup --loss gce --name-suffix _cs_gce"),
    "D3": ("D1 + lesion-mask auxiliary loss (training only)",
           "--meta --backbone dinov2_b --img-size 448 --adapter lora --lora-rank 16 --select acc "
           "--sampler-power 0.25 --epochs 40 --patience 12 --lr 2e-4 --batch-size 16 "
           "--aug colorsafe --color-constancy --mix-mode mixup --lesion-aux 0.5 --name-suffix _cs_lesion"),
    # ---- C1 repeated with other initialisation seeds; patient folds unchanged, so results pair with C1
    "C1s7": ("C1, init seed 7", "--meta --backbone dinov2_b --img-size 448 --adapter lora --lora-rank 16 --select acc "
           "--sampler-power 0.25 --epochs 40 --patience 12 --lr 2e-4 --batch-size 16 ""--init-seed 7 --name-suffix _s7"),
    # ---- session 6: the modern CNN reference and the successor of DINOv2
    "C8": ("ConvNeXt-V2-B full fine-tune + metadata, 384 px",
           "--meta --backbone convnextv2_b --img-size 384 --adapter full --layer-decay 0.75 --drop-path 0.2 "
           "--select acc --sampler-power 0.25 --epochs 30 --patience 10 --lr 6e-5 --batch-size 16 --grad-ckpt"),
    "C9": ("DINOv3-B + LoRA + metadata, 448 px",
           "--meta --backbone dinov3_b --img-size 448 --adapter lora --lora-rank 16 --select acc "
           "--sampler-power 0.25 --epochs 40 --patience 12 --lr 2e-4 --batch-size 16"),
    "C1s123": ("C1, init seed 123", "--meta --backbone dinov2_b --img-size 448 --adapter lora --lora-rank 16 --select acc "
           "--sampler-power 0.25 --epochs 40 --patience 12 --lr 2e-4 --batch-size 16 ""--init-seed 123 --name-suffix _s123"),
}
# the winner of C1-C7 is re-run as W-DORA / W-ADALORA / W-SEED7 / W-SEED123 by tools/new_experiments.py


def metadata_baseline(args):
    rc = run(f"python tools/metadata_baseline.py --cv-folds {args.folds} --cache-size {args.cache_size}",
             "metadata_baseline.log", timeout_h=0.3, dry=args.dry_run)
    STATUS["metadata_baseline"] = "ok" if rc == 0 else f"failed ({rc})"


def oom_in(logname):
    try:
        return "out of memory" in open(f"logs/{logname}", errors="replace").read()[-20000:].lower()
    except OSError:
        return False


def run_fold(args, exp, flags, k, gpu, fold_h):
    """train -> (OOM: fresh at batch 8 | other failure: resume once) -> evaluate. Returns 'ok' or a reason."""
    if hours_used() > args.budget_hours - fold_h:
        log(f"Budget: not starting {exp} fold {k + 1} ({hours_used():.1f} h used)")
        return "skipped (budget)"
    pin = f"CUDA_VISIBLE_DEVICES={gpu} " if gpu is not None else ""
    out = f"checkpoints/oral_cancer_cv/{exp}/fold{k}"
    common = (f"--cv-folds {args.folds} --fold {k} --out-dir {out} --num-workers {args.workers} "
              f"--cache-size {args.cache_size}" + (" --meta" if "--meta" in flags else ""))
    train_flags = flags.replace("--meta", "").strip()
    # defaults first, the experiment's own flags after them (argparse keeps the last value)
    train = (f"{pin}python src/oral_cancer_agent/train.py {common} --epochs 40 --batch-size 16 {train_flags} "
             f"{args.train_extra}").strip()
    logname = f"{exp}_fold{k}_train.log"
    rc = run(train, logname, timeout_h=fold_h, dry=args.dry_run)
    if rc != 0 and oom_in(logname):
        log(f"{exp} fold {k + 1}: out of GPU memory -> fresh start at half the batch size")
        shutil.rmtree(out, ignore_errors=True)
        bs = int(train.rsplit("--batch-size", 1)[1].split()[0])
        rc = run(f"{train} --batch-size {max(2, bs // 2)}", logname, timeout_h=fold_h, dry=args.dry_run)
    elif rc != 0:
        log(f"{exp} fold {k + 1}: retrying once with --resume")
        rc = run(train + " --resume", logname, timeout_h=fold_h, dry=args.dry_run)
    if rc != 0 and not os.path.exists(f"{out}/best.pt") and not args.dry_run:
        return f"training failed ({rc})"
    ev = run(f"{pin}python src/oral_cancer_agent/evaluate.py {common}", f"{exp}_fold{k}_eval.log",
             timeout_h=0.5, dry=args.dry_run)
    if ev == 0 and os.path.exists(f"{out}/last.pt"):
        os.remove(f"{out}/last.pt")  # optimizer state, ~250 MB a fold; best.pt is all that's needed now
    return "ok" if ev == 0 else f"trained but evaluation failed ({ev})"


def lesion_masks_ready(args):
    """Masks for --lesion-aux runs, built once from Annotation.json (no raw photos needed)."""
    out = "data/lesion_masks"
    if os.path.isdir(out) and len(os.listdir(out)) >= args.min_images:
        return True
    rc = run(f"PYTHONPATH=src python -m oral_cancer_agent.lesion_masks --raw-dir {RAW} --cache-dir {CACHE} "
             f"--out {out} --size {args.cache_size}", "lesion_masks.log", timeout_h=0.5, dry=args.dry_run)
    return rc == 0


def oral_cancer_cv(args):
    """
    Folds of one experiment run in parallel, one per GPU (Kaggle T4 x2 -> two folds at a
    time). If a parallel fold fails it is retried alone on GPU 0 before giving up.
    """
    from concurrent.futures import ThreadPoolExecutor
    ngpu = args.parallel_gpus
    if ngpu <= 0:
        try:
            import torch
            ngpu = max(1, torch.cuda.device_count()) if not args.dry_run else 2
        except Exception:
            ngpu = 1
    log(f"Running {ngpu} fold(s) at a time")
    total = 0
    for exp in [e.strip() for e in args.experiments.split(",") if e.strip()]:
        if exp not in EXPERIMENTS:
            log(f"Unknown experiment {exp}; skipped")
            continue
        desc, flags = EXPERIMENTS[exp]
        if "--lesion-aux" in flags and not lesion_masks_ready(args):
            log(f"{exp}: no lesion masks (see logs/lesion_masks.log); skipped")
            STATUS[exp] = "skipped (no lesion masks)"
            continue
        fold_h = args.fold_hours * (2.0 if ("dinov2_l" in flags or "medsiglip" in flags) else
                                    1.5 if "448" in flags or "convnext" in flags else 1.0)
        if hours_used() > args.budget_hours - fold_h:
            log(f"Budget: {exp} not started ({hours_used():.1f} h used)")
            STATUS[exp] = "skipped (budget)"
            continue
        log(f"=== {exp}: {desc} ===")
        results = {}
        import queue
        free = queue.Queue()
        for g in range(ngpu):
            free.put(g if ngpu > 1 else None)

        def on_free_gpu(k):
            gpu = free.get()  # a fold only starts when a GPU is actually idle
            try:
                return run_fold(args, exp, flags, k, gpu, fold_h)
            finally:
                free.put(gpu)

        with ThreadPoolExecutor(ngpu) as ex:
            futs = {}
            only = {int(x) for x in args.folds_only.split(",") if x.strip()}
            for k in range(args.folds):
                if only and k not in only:
                    continue
                futs[k] = ex.submit(on_free_gpu, k)
                if ngpu > 1 and k < ngpu - 1:
                    time.sleep(20)  # stagger start-up so two jobs don't hit the cache at the same second
            for k, f in futs.items():
                try:
                    results[k] = f.result()
                except Exception as e:
                    results[k] = f"crashed: {e}"
        for k in list(results):  # sequential second chance for folds that failed in parallel
            if ngpu > 1 and results[k] not in ("ok", "skipped (budget)"):
                log(f"{exp} fold {k + 1} failed in parallel ({results[k]}); retrying alone")
                results[k] = run_fold(args, exp, flags, k, 0, fold_h)
        done = 0
        for k in sorted(results):
            STATUS[f"{exp}_fold{k + 1}"] = results[k]
            done += results[k] == "ok"
        STATUS[f"{exp}_folds_completed"] = done
        total += done
        if done:  # refresh the paper tables after every experiment, so a killed session still has them
            run(f"python tools/cv_summary.py --boot {args.boot}", "cv_summary.log", timeout_h=0.5, dry=args.dry_run)
        if not args.dry_run:
            snapshot()
    STATUS["cv_folds_completed"] = total


# ---------------------------------------------------------------- C. caries
def caries(args):
    if args.caries == "none":
        STATUS["caries"] = "not requested"
        return
    need = 0.3 if args.caries == "diagnose" else 1.0
    if hours_used() > args.budget_hours - need:
        log("Budget: not enough time left for caries")
        STATUS["caries"] = "skipped (budget)"
        return
    ok = False
    for attempt in range(3):
        if run("python data/download_caries_dataset.py --out data/caries_raw", "caries_download.log",
               timeout_h=1, dry=args.dry_run) == 0:
            ok = True
            break
        time.sleep(60)
    if not ok:
        STATUS["caries"] = "download failed"
        return
    rc = run("python tools/caries_diagnose.py --data-root data/caries_raw", "caries_diagnose.log",
             timeout_h=0.2, dry=args.dry_run)
    STATUS["caries_diagnose"] = "ok" if rc == 0 else f"failed ({rc})"
    if args.caries == "diagnose":
        STATUS["caries"] = "diagnosed only"
        return
    presets = [p.strip() for p in args.caries.split(",") if p.strip() and p.strip() != "diagnose"]
    for preset in presets:
        rc = caries_preset(args, preset)
        STATUS[f"caries_{preset}"] = rc if isinstance(rc, str) else "ok" if rc == 0 else f"failed ({rc})"
        if not args.dry_run:
            snapshot()
    STATUS["caries"] = "done"


def caries_preset(args, preset):
    if hours_used() > args.budget_hours - 1.0:
        log(f"Budget: caries {preset} not started")
        return "skipped (budget)"
    import torch
    ngpu = torch.cuda.device_count() if not args.dry_run else 2
    base = (f"python src/caries_agent/train_yolov8.py --data-root data/caries_raw --preset {preset} "
            "--workers 4")
    batch = 32 if preset == "paper" else 16
    rc = 1
    left = args.budget_hours - hours_used() - 0.4   # keep time to evaluate whatever was trained
    if ngpu >= 2:
        rc = run(f"{base} --batch {batch} --device 0,1", f"caries_yolo_{preset}.log", timeout_h=left,
                 dry=args.dry_run)
    best = glob.glob(f"checkpoints/yolo_caries/{preset}_*/weights/best.pt")
    if rc != 0 and not best:
        log("Caries: falling back to a single GPU")
        left = args.budget_hours - hours_used() - 0.4
        rc = run(f"{base} --batch {batch // 2} --device 0", f"caries_yolo_{preset}_1gpu.log", timeout_h=left,
                 dry=args.dry_run)
        best = glob.glob(f"checkpoints/yolo_caries/{preset}_*/weights/best.pt")
    if rc != 0 and best:
        log("Caries: training stopped early; evaluating the best weights saved so far")
        STATUS["caries_note"] = "training cut short (time or error); best saved epoch evaluated"
        rc = run(f"{base} --batch {batch // 2} --device 0 --eval-only", f"caries_yolo_{preset}_eval.log",
                 timeout_h=0.4, dry=args.dry_run)
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-hours", type=float, default=9.0)
    ap.add_argument("--fold-hours", type=float, default=1.25, help="Hard cap per CV fold attempt")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--min-images", type=int, default=2900, help="A cache with fewer images is treated as broken")
    ap.add_argument("--input-root", default="/kaggle/input")
    ap.add_argument("--skip-oral-cancer", action="store_true")
    ap.add_argument("--skip-caries", action="store_true")
    ap.add_argument("--skip-metadata-baseline", action="store_true", help="already in results/ from earlier runs")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cache-size", type=int, default=512)
    ap.add_argument("--train-extra", default="", help="Extra args for oral cancer train only (testing)")
    ap.add_argument("--folds-only", default="", help="e.g. 2 or 0,2: run only these folds (0-based) of each experiment")
    ap.add_argument("--experiments", default="E0,E1,E2",
                    help="Comma list from " + ", ".join(f"{k} ({v[0]})" for k, v in EXPERIMENTS.items()))
    ap.add_argument("--caries", default="diagnose",
                    help="none | diagnose (download + count images, ~15 min) | paper | improved | paper,improved")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--parallel-gpus", type=int, default=0, help="Folds trained at once (0 = one per GPU)")
    ap.add_argument("--workers", type=int, default=2, help="DataLoader workers per fold")
    args = ap.parse_args()

    os.chdir(ROOT)
    os.makedirs("logs", exist_ok=True)
    log(f"Overnight start | budget {args.budget_hours} h | experiments {args.experiments} | caries {args.caries}")

    if not args.skip_oral_cancer:
        try:
            if prepare_oral_cancer_data(args) and (args.dry_run or patient_ids_ok(args)):
                STATUS["oral_cancer_data"] = "ok"
                if not args.skip_metadata_baseline:
                    metadata_baseline(args)
                oral_cancer_cv(args)
            else:
                STATUS["oral_cancer_data"] = "unavailable"
        except Exception as e:  # never let oral cancer take caries down with it
            log(f"Oral cancer stage crashed: {type(e).__name__}: {e}")
            STATUS["oral_cancer"] = f"crashed: {e}"
        if not args.dry_run:
            snapshot()

    if not args.skip_caries:
        try:
            caries(args)
        except Exception as e:
            log(f"Caries stage crashed: {type(e).__name__}: {e}")
            STATUS["caries"] = f"crashed: {e}"

    STATUS["hours_used"] = round(hours_used(), 2)
    log(f"Done. {json.dumps(STATUS)}")
    if not args.dry_run:
        snapshot()


if __name__ == "__main__":
    main()
