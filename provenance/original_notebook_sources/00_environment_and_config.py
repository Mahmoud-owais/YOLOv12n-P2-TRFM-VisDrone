# %% [markdown]
# # 00 · Environment and configuration
#
# **What this notebook does:** it prepares everything the other notebooks need. It
#
# 1. holds the few **settings you may change** (all in one cell below),
# 2. installs missing Python packages,
# 3. checks that your graphics card (GPU) is usable,
# 4. fixes the random seeds so results can be reproduced,
# 5. creates the output folders and a log file,
# 6. records the exact software versions,
# 7. writes everything to `pipeline_config.json`, which notebooks 01–07 read.
#
# **Run it first, every time you change a setting.** It takes about one minute (longer the first
# time if packages need to be installed).
#
# > **Plain-language glossary**
# > - *Epoch*: one full pass of the model over all training images.
# > - *Batch size*: how many images the GPU processes at once. Bigger batches need more GPU memory.
# > - *Gradient accumulation*: the model looks at several small batches and only then updates its
# >   weights, so it learns as if the batch were bigger without needing more memory.
# > - *Early stopping*: training stops by itself when the validation score has not improved for a
# >   while (the *patience*).
# > - *Checkpoint*: a saved copy of the model, so training can continue after a crash or a restart.
# > - *Seed*: the starting number for all "random" choices. Same seed → same random choices.

# %% [markdown]
# ## Step 1 · Settings you may edit
#
# Change values **only in the next cell**, then run the whole notebook again.
#
# - Keep `MODE = "smoke"` for the very first run. It trains every model for 3 epochs on a tiny
#   *fake* dataset, so you can check in about 15 minutes that all notebooks work on your PC.
#   Its numbers mean nothing.
# - Then set `MODE = "full"` for the real experiment. Smoke and full outputs go to different
#   folders (`work_smoke/`, `outputs_smoke/` vs `work/`, `outputs/`), so they never mix.

# %% id=user-settings
import os

# ---------------------------------------------------------------- run mode
MODE = os.environ.get("PIPELINE_MODE", "full")   # "smoke" (quick test) or "full" (real experiment)

# ---------------------------------------------------------------- training budget (see Step 2 for why)
BATCH_SIZE = 16           # 16 for Colab L4 (24 GB) or A100; use 8 on a 12-16 GB GPU (T4, RTX 2060). Same for ALL runs.
NOMINAL_BATCH = 64        # images seen before each weight update -> 64 / 8 = 8 accumulation steps
MAX_EPOCHS = 150          # upper limit; early stopping can end a run sooner
PATIENCE = 30             # stop if the validation score has not improved for 30 epochs
SAVE_PERIOD = 10          # keep an extra numbered checkpoint every 10 epochs
SEEDS = [0, 1, 2]         # seeds for the four core models (comparison and TRFM-ablation models use seed 0)
IMG_SIZE = 640            # input resolution, same as the manuscript
WORKERS = "auto"          # data-loading processes; "auto" = number of CPU cores (max 8). The CPU is the bottleneck.
DEVICE = "auto"           # "auto" = first GPU if available, else CPU. Or 0, or "cpu"

# ---------------------------------------------------------------- starting weights
INIT_MODE = "scratch"     # "scratch": all four models start from random weights (cleanest comparison)
                          # "backbone": all four start from the same pretrained backbone file below
BACKBONE_WEIGHTS = "input/weights/yolov12n.pt"   # only used when INIT_MODE = "backbone"

# ---------------------------------------------------------------- code and data
USE_ARCHIVE_FORK = True   # use the modified Ultralytics (with TRFM) shipped inside the RAR archive
DOWNLOAD_DATASET = True   # download VisDrone (about 2 GB) if it is not found
DATASET_DIR = None        # None = automatic: Colab -> /content/VisDrone (fast local copy), PC -> <folder>/datasets/VisDrone

# ---------------------------------------------------------------- evaluation
EVAL_SPLITS = ["val", "test"]   # "val" = 548 validation images (as in the draft); "test" = 1,610 test-dev images
EVAL_LEGACY_MODELS = True       # also re-measure the draft's old model files with the same fair procedure
N_BOOTSTRAP = 1000              # resamples for 95% confidence intervals (error bars)
N_BOOTSTRAP_SIZE = 300          # resamples for the per-object-size analysis (slower)

# %% [markdown]
# ## Step 2 · Why these numbers (plain language)
#
# **Batch size with gradient accumulation.** Ultralytics updates the model weights only after a
# fixed number of images (`nbs`, here 64). With batch 16 it adds up 4 small batches before each update
# (64 ÷ 16 = 4); with batch 8 it adds up 8. **Either way the model learns from 64 images per update.**
# Batch 16 is faster on a 24 GB GPU (Colab L4/A100); batch 8 is for 12–16 GB GPUs. What matters is
# that *every* run uses the same value, so once training has started this notebook refuses to change it.
#
# **150 epochs.** In the draft's own 300-epoch baseline log, accuracy reached about 95% of its final
# value by epoch 150 (only about 89% by epoch 100). The learning rate decays to its minimum by epoch
# 150, so a 150-epoch run ends better trained than epoch 150 of a 300-epoch run. Every model gets the
# same budget, so the comparison stays fair. On a Colab L4 expect about **45–60 h for all 18 runs**
# (A100: about 25–35 h). Training resumes from checkpoints, so it can be split over several sessions.
# Early stopping (patience 30) ends a run early if it stops improving.
#
# **Same recipe for every model.** This is the most important fix compared with the draft. All four
# models get the same starting weights, batch size, augmentation, epochs and GPU.

# %% id=derived-settings
import json, sys, platform, random, hashlib, logging, subprocess, importlib, importlib.util
from pathlib import Path
from datetime import datetime, timezone

assert MODE in {"smoke", "full"}, "MODE must be 'smoke' or 'full'"
assert BATCH_SIZE in (8, 16, 32), "BATCH_SIZE must be 8, 16 or 32."
if WORKERS == "auto":
    WORKERS = max(2, min(8, os.cpu_count() or 2))
assert 100 <= MAX_EPOCHS <= 150, "MAX_EPOCHS must be between 100 and 150 (300 takes too long)."
assert INIT_MODE in {"scratch", "backbone"}

GRAD_ACCUM_STEPS = max(round(NOMINAL_BATCH / BATCH_SIZE), 1)   # exactly how Ultralytics computes it
EFFECTIVE_BATCH = BATCH_SIZE * GRAD_ACCUM_STEPS

# Smoke mode: same code paths, tiny budget.
EPOCHS_TO_RUN = MAX_EPOCHS if MODE == "full" else 3
PATIENCE_TO_USE = PATIENCE if MODE == "full" else 3
SAVE_PERIOD_TO_USE = SAVE_PERIOD if MODE == "full" else 1
N_BOOT_TO_USE = N_BOOTSTRAP if MODE == "full" else 50
N_BOOT_SIZE_TO_USE = N_BOOTSTRAP_SIZE if MODE == "full" else 20

print(f"Mode                      : {MODE}")
print(f"Batch size                : {BATCH_SIZE}")
print(f"Gradient accumulation     : {GRAD_ACCUM_STEPS} steps  ->  {EFFECTIVE_BATCH} images per weight update")
print(f"Epochs (max) / patience   : {EPOCHS_TO_RUN} / {PATIENCE_TO_USE}")
print(f"Seeds                     : {SEEDS}")

# %% [markdown]
# ## Step 3 · Install missing packages
#
# Only packages that are **missing** get installed; nothing already present is upgraded or
# downgraded. That matters because your Ultralytics copy contains the TRFM changes.
#
# PyTorch needs special care on Windows: a plain `pip install torch` gives a CPU-only version. On
# this PC, the Anaconda Python already has the CUDA build of PyTorch, **so start Jupyter from the
# Anaconda Prompt** (see README). If this cell stops with "PyTorch is not installed", Jupyter is
# using a different Python: close it and start it from the Anaconda Prompt. Only set
# `AUTO_INSTALL_TORCH = True` if you really want to install PyTorch (CUDA 12.6 build, 2.5 GB) into
# the Python shown on the "Python in use" line.

# %% id=install-packages
AUTO_INSTALL_TORCH = False
REQUIRED = {           # import name -> pip package name
    "numpy": "numpy", "pandas": "pandas", "matplotlib": "matplotlib", "PIL": "pillow",
    "yaml": "pyyaml", "openpyxl": "openpyxl", "docx": "python-docx", "tqdm": "tqdm", "psutil": "psutil",
}
TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu126"

def pip_install(args):
    cmd = [sys.executable, "-m", "pip", "install", *args]
    print(">>", " ".join(cmd))
    subprocess.check_call(cmd)

print("Python in use:", sys.executable)
if importlib.util.find_spec("torch") is None:
    if not AUTO_INSTALL_TORCH:
        raise RuntimeError("PyTorch is not installed in this Python. Start Jupyter from the Anaconda Prompt "
                           "(see README.md, step 2), or set AUTO_INSTALL_TORCH = True to install it here.")
    print("Installing the CUDA 12.6 build of PyTorch (about 2.5 GB download).")
    pip_install(["torch", "torchvision", "--index-url", TORCH_INDEX_URL])

missing = [pkg for mod, pkg in REQUIRED.items() if importlib.util.find_spec(mod) is None]
if importlib.util.find_spec("ultralytics") is None:
    # Only used for its dependencies (OpenCV etc.). The TRFM version from the archive is used for the models.
    missing.append("ultralytics==8.4.84")
if importlib.util.find_spec("thop") is None:
    missing.append("ultralytics-thop")   # counts GFLOPs
if missing:
    pip_install(missing)
    importlib.invalidate_caches()
print("All required packages are installed." if not missing else f"Installed: {missing}")

# %% [markdown]
# ## Step 4 · Folders
#
# Everything this pipeline creates stays inside the `mahmoud_paper_pipeline` folder:
#
# | Folder | Contents |
# |---|---|
# | `input/` | **your files**: `manuscript.docx` and `yolov12n.rar` (or the extracted files in `input/results/`) |
# | `datasets/VisDrone/` | the VisDrone images and labels (downloaded by notebook 02) |
# | `work/` | intermediate files: training runs, checkpoints, model configs, raw evaluations |
# | `outputs/tables/` | every number as CSV / Excel |
# | `outputs/figures/` | every chart as PNG + PDF, plus `figure_manifest.csv` |
# | `outputs/reports/` | audit reports in plain language |
# | `outputs/publication/` | the final files for the manuscript |
# | `outputs/logs/` | log file and software versions |

# %% id=paths
PIPE_ROOT = Path.cwd().resolve()
if not (PIPE_ROOT / "tools" / "build_notebooks.py").exists():
    raise RuntimeError(f"Open this notebook from the mahmoud_paper_pipeline folder (current folder: {PIPE_ROOT}).")

suffix = "" if MODE == "full" else "_smoke"
WORK = PIPE_ROOT / f"work{suffix}"
OUT = PIPE_ROOT / f"outputs{suffix}"
if MODE == "full":
    if DATASET_DIR:
        dataset_root = Path(DATASET_DIR).resolve()
    elif "google.colab" in sys.modules:
        dataset_root = Path("/content/VisDrone")   # fast local disk; notebook 02 keeps the master copy on Drive
    else:
        dataset_root = PIPE_ROOT / "datasets" / "VisDrone"
else:
    dataset_root = WORK / "synthetic_visdrone"

PATHS = {
    "pipe_root": PIPE_ROOT,
    "input": PIPE_ROOT / "input",
    "results_input": PIPE_ROOT / "input" / "results",
    "work": WORK,
    "outputs": OUT,
    "logs": OUT / "logs",
    "tables": OUT / "tables",
    "figures": OUT / "figures",
    "reports": OUT / "reports",
    "publication": OUT / "publication",
    "runs": WORK / "runs",
    "eval": WORK / "eval",
    "model_cfg": WORK / "model_cfg",
    "manuscript_work": WORK / "manuscript",
    "data_cfg": WORK / "data",
    "dataset_root": dataset_root,
}
for key, path in PATHS.items():
    if key not in {"pipe_root", "results_input", "dataset_root"}:
        path.mkdir(parents=True, exist_ok=True)
(PIPE_ROOT / "input").mkdir(exist_ok=True)
for key, path in PATHS.items():
    print(f"{key:16s} {path}")

# %% [markdown]
# ## Step 5 · Random seeds and determinism
#
# Training uses randomness: random starting weights, random image order, random augmentations. A
# fixed seed makes these choices repeatable. Ultralytics also gets `deterministic=True`, which asks
# PyTorch to use repeatable GPU operations where it can. A few GPU operations are never perfectly
# repeatable, so two runs can still differ in the last decimal. That is normal and is noted in the
# log.

# %% id=seeds
os.environ["PYTHONHASHSEED"] = str(SEEDS[0])
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"   # needed for repeatable matrix maths on NVIDIA GPUs

def set_all_seeds(seed):
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

set_all_seeds(SEEDS[0])
print("Seeds set to", SEEDS[0])

# %% [markdown]
# ## Step 6 · Check the GPU

# %% id=gpu-check
import torch

gpu = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available(), "cuda_build": torch.version.cuda}
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    gpu.update(name=props.name, memory_gb=round(props.total_memory / 1024**3, 1), cudnn=torch.backends.cudnn.version())
resolved_device = ("0" if torch.cuda.is_available() else "cpu") if DEVICE == "auto" else str(DEVICE)
gpu["device_used"] = resolved_device
for k, v in gpu.items():
    print(f"{k:15s} {v}")
if resolved_device == "cpu":
    print("\nWARNING: no usable NVIDIA GPU found. Smoke mode still works, but full training on a CPU would take weeks.\n"
          "If this PC has an NVIDIA GPU, start Jupyter from the Anaconda environment that has the CUDA build of PyTorch.")

# %% [markdown]
# ## Step 7 · Log file and software versions
#
# Every notebook writes what it did to `outputs/logs/pipeline.log`. This step also saves the exact
# version of every installed package, so the results can be reproduced later.

# %% id=logging-and-versions
LOG_FILE = PATHS["logs"] / "pipeline.log"
LOG = logging.getLogger("pipeline")
LOG.handlers.clear()
LOG.setLevel(logging.INFO)
_fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
_fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
LOG.addHandler(_fh)
LOG.info(f"[00] ===== pipeline configured, mode={MODE} =====")

versions = {"python": sys.version.split()[0], "platform": platform.platform(), "executable": sys.executable, **gpu}
for mod in ["numpy", "pandas", "matplotlib", "PIL", "yaml", "openpyxl", "docx", "cv2", "thop"]:
    try:
        versions[mod] = getattr(importlib.import_module(mod), "__version__", "installed")
    except Exception as exc:
        versions[mod] = f"not importable ({type(exc).__name__})"
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
(PATHS["logs"] / f"pip_freeze_{stamp}.txt").write_text(freeze, encoding="utf-8")
(PATHS["logs"] / "environment.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")
for k, v in versions.items():
    print(f"{k:15s} {v}")

# %% [markdown]
# ## Step 8 · Write `pipeline_config.json`
#
# All models are defined here once and used everywhere (11 models, 19 training runs):
#
# | group | id | name in paper | seeds | role |
# |---|---|---|---|---|
# | core | `baseline` | YOLOv12n | 0, 1, 2 | baseline |
# | core | `trfm` | YOLOv12n-TRFM | 0, 1, 2 | ablation: TRFM only |
# | core | `p2` | YOLOv12n-P2 | 0, 1, 2 | ablation: P2 only (**missing from the draft**) |
# | core | `p2_trfm` | YOLOv12n-P2-TRFM | 0, 1, 2 | proposed model |
# | comparison | `yolov8n`, `yolo11n`, `yolov8n_p2` | YOLOv8n, YOLO11n, YOLOv8n-P2 | 0 | other detectors, same recipe |
# | trfm_components | `p2_trfm_nocontext`, `p2_trfm_nogate`, `p2_trfm_sumfusion` | P2-TRFM without one TRFM part | 0 | what each TRFM part contributes |
# | plugin | `yolov8n_p2_trfm` | YOLOv8n-P2 + TRFM | 0 | does TRFM also help another detector? |
#
# Training order: the four core models with seed 0 first (the main result is ready earliest), then
# seeds 1 and 2, then the comparison models, then the TRFM component variants, then YOLOv8n-P2 + TRFM.

# %% id=write-config
CORE_SEEDS = SEEDS   # also used in smoke mode, so the multi-seed code path is tested
EXPERIMENTS = [
    {"id": "baseline", "display": "YOLOv12n", "yaml_name": "yolov12n.yaml", "p2": False, "trfm": False, "role": "Baseline", "group": "core"},
    {"id": "trfm", "display": "YOLOv12n-TRFM", "yaml_name": "yolov12n_trfm.yaml", "p2": False, "trfm": True, "role": "Ablation: TRFM only", "group": "core"},
    {"id": "p2", "display": "YOLOv12n-P2", "yaml_name": "yolov12n_p2.yaml", "p2": True, "trfm": False, "role": "Ablation: P2 head only", "group": "core"},
    {"id": "p2_trfm", "display": "YOLOv12n-P2-TRFM", "yaml_name": "yolov12n_p2_trfm.yaml", "p2": True, "trfm": True, "role": "Proposed", "group": "core"},
    {"id": "yolov8n", "display": "YOLOv8n", "yaml_name": "yolov8n.yaml", "p2": False, "trfm": False, "role": "Comparison detector", "group": "comparison"},
    {"id": "yolo11n", "display": "YOLO11n", "yaml_name": "yolo11n.yaml", "p2": False, "trfm": False, "role": "Comparison detector", "group": "comparison"},
    {"id": "yolov8n_p2", "display": "YOLOv8n-P2", "yaml_name": "yolov8n-p2.yaml", "p2": True, "trfm": False, "role": "Comparison detector (P2 head)", "group": "comparison"},
    {"id": "p2_trfm_nocontext", "display": "P2-TRFM w/o dilated context branch", "yaml_name": "yolov12n_p2_trfm_nocontext.yaml", "p2": True, "trfm": True, "role": "TRFM component ablation", "group": "trfm_components"},
    {"id": "p2_trfm_nogate", "display": "P2-TRFM w/o spatial gate", "yaml_name": "yolov12n_p2_trfm_nogate.yaml", "p2": True, "trfm": True, "role": "TRFM component ablation", "group": "trfm_components"},
    {"id": "p2_trfm_sumfusion", "display": "P2-TRFM with plain-sum fusion", "yaml_name": "yolov12n_p2_trfm_sumfusion.yaml", "p2": True, "trfm": True, "role": "TRFM component ablation", "group": "trfm_components"},
    {"id": "yolov8n_p2_trfm", "display": "YOLOv8n-P2 + TRFM", "yaml_name": "yolov8n-p2-trfm.yaml", "p2": True, "trfm": True, "role": "TRFM as a plug-in on another detector", "group": "plugin"},
]
for e in EXPERIMENTS:
    e["seeds"] = CORE_SEEDS if e["group"] == "core" else [0]
CORE = [e["id"] for e in EXPERIMENTS if e["group"] == "core"]
CORE_ORDER = ["baseline", "p2_trfm", "p2", "trfm"]
TRAIN_PLAN = [[k, s] for s in CORE_SEEDS for k in CORE_ORDER] + \
             [[e["id"], 0] for e in EXPERIMENTS if e["group"] != "core"]
HYPERPARAMETERS = {   # identical for every model; documented in Table II of the manuscript
    "optimizer": "AdamW", "lr0": 0.001, "lrf": 0.01, "momentum": 0.937, "weight_decay": 0.0005,
    "warmup_epochs": 3.0, "cos_lr": False, "close_mosaic": 10, "mosaic": 1.0, "mixup": 0.0,
    "copy_paste": 0.0, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "degrees": 0.0, "translate": 0.1,
    "scale": 0.5, "fliplr": 0.5, "amp": True, "deterministic": True,
}
config = {
    "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "mode": MODE,
    "settings": {
        "use_archive_fork": USE_ARCHIVE_FORK, "download_dataset": DOWNLOAD_DATASET,
        "init_mode": INIT_MODE, "backbone_weights": str((PIPE_ROOT / BACKBONE_WEIGHTS).resolve()),
    },
    "training": {
        "batch_size": BATCH_SIZE, "nominal_batch": NOMINAL_BATCH, "grad_accum_steps": GRAD_ACCUM_STEPS,
        "effective_batch": EFFECTIVE_BATCH, "epochs": EPOCHS_TO_RUN, "max_epochs_full": MAX_EPOCHS,
        "patience": PATIENCE_TO_USE, "save_period": SAVE_PERIOD_TO_USE, "imgsz": IMG_SIZE, "workers": WORKERS,
        "device": resolved_device, "seeds": SEEDS, "train_order": CORE_ORDER, "train_plan": TRAIN_PLAN,
        "hyperparameters": HYPERPARAMETERS,
    },
    "evaluation": {
        "splits": EVAL_SPLITS, "conf": 0.001, "nms_iou": 0.7, "max_det": 300,
        "n_boot": N_BOOT_TO_USE, "n_boot_size": N_BOOT_SIZE_TO_USE, "boot_seed": 12345,
        "eval_legacy": EVAL_LEGACY_MODELS, "cm_conf": 0.25, "cm_iou": 0.45,
        # Object-size groups by box area in pixels (COCO convention: small < 32x32, large >= 96x96)
        "size_buckets": {"tiny (<16 px)": [0, 256], "small (<32 px)": [0, 1024],
                         "medium (32-96 px)": [1024, 9216], "large (>=96 px)": [9216, 1e12]},
    },
    "experiments": EXPERIMENTS,
    "class_names": ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"],
    "paths": {k: str(v) for k, v in PATHS.items()},
    "versions": versions,
}
CFG_PATH = PIPE_ROOT / "pipeline_config.json"
old = json.loads(CFG_PATH.read_text(encoding="utf-8")) if CFG_PATH.exists() else {}
started = [d for d in PATHS["runs"].glob("*_seed*") if (d / "results.csv").exists()]
if old.get("mode") == MODE and started and old["training"]["batch_size"] != BATCH_SIZE:
    raise RuntimeError(f"Training has already started with batch {old['training']['batch_size']} "
                       f"({len(started)} run(s) in {PATHS['runs']}). All runs must use the same batch size: set "
                       f"BATCH_SIZE = {old['training']['batch_size']} again (or delete the runs folder to start over).")
if old.get("mode") == MODE:   # keep what later notebooks discovered (archive paths, dataset info)
    for key in ("legacy_runs", "dataset", "archive"):
        if key in old:
            config[key] = old[key]
    for key in ("fork_parent", "manuscript", "data_yaml", "rar_file"):
        if key in old.get("paths", {}):
            config["paths"][key] = old["paths"][key]
    for exp_new, exp_old in zip(config["experiments"], old.get("experiments", [])):
        if exp_new["id"] == exp_old.get("id") and "yaml" in exp_old:
            exp_new["yaml"] = exp_old["yaml"]
CFG_PATH.write_text(json.dumps(config, indent=2), encoding="utf-8")
LOG.info(f"[00] config written: mode={MODE}, batch={BATCH_SIZE}, accum={GRAD_ACCUM_STEPS}, epochs={EPOCHS_TO_RUN}")
print(f"Saved {CFG_PATH}")

# %% [markdown]
# ## What to check before moving on
#
# - [ ] The GPU line shows your **NVIDIA GeForce RTX 2060** and `cuda_available True`.
# - [ ] "Gradient accumulation: 8 steps -> 64 images per weight update".
# - [ ] `MODE` is what you intended (`smoke` the first time, `full` afterwards).
# - [ ] A file `pipeline_config.json` now exists next to the notebooks.
#
# **Next:** `01_extract_and_validate_archive.ipynb`.
