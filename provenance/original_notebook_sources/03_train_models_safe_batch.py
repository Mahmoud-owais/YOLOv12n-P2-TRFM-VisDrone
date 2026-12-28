# %% [markdown]
# # 03 · Train all models (same batch size and recipe for all)
#
# **What this notebook does:** it trains YOLOv12n, YOLOv12n-TRFM, YOLOv12n-P2 and YOLOv12n-P2-TRFM
# with **one identical recipe**:
#
# - same starting point (random weights by default), same data, same augmentation,
# - the batch size set in notebook 00 (16 on Colab L4) with gradient accumulation to 64 images per update,
# - at most **100 epochs**, with **early stopping** (patience 30),
# - the four core models with **3 seeds** each, then YOLOv8n / YOLO11n / YOLOv8n-P2 and the three TRFM
#   component variants with 1 seed each (18 runs in total),
# - a checkpoint after **every** epoch (`last.pt`) plus the best one so far (`best.pt`),
# - fixed seeds and deterministic mode.
#
# **This is the long notebook.** Full mode (150 epochs, 18 runs) takes roughly 45–60 hours on a Colab L4, or 25–35 hours on an A100.
# On Colab, a disconnected session is not a problem: reconnect, run the first cell and then this notebook again.
# You don't need to do it in one go:
#
# - **To pause:** press the ■ stop button (or *Kernel → Interrupt*). Training stops; the last
#   finished epoch is already saved.
# - **To continue:** open this notebook again and run all cells. Finished models are skipped and an
#   interrupted model **resumes** from its last checkpoint.
# - Set Windows to never sleep while training (*Settings → System → Power*), otherwise training
#   pauses when the PC sleeps.
#
# Training order: the four core models with seed 0 (baseline → proposed → P2-only → TRFM-only), then
# seeds 1 and 2, then the comparison detectors, then the TRFM variants. The most important
# comparison is ready first.

# %% id=load-config
NOTEBOOK = "03"
import json, os, sys, time, shutil, hashlib, logging
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

CFG_PATH = Path("pipeline_config.json").resolve()
if not CFG_PATH.exists():
    raise FileNotFoundError("pipeline_config.json not found. Run notebooks 00–02 first.")
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
P = {k: Path(v) for k, v in CFG["paths"].items()}
if "data_yaml" not in CFG["paths"]:
    raise RuntimeError("Run 02_data_audit_and_preprocessing.ipynb first (it prepares the dataset).")
T = CFG["training"]
H = T["hyperparameters"]
NC = len(CFG["class_names"])

LOG = logging.getLogger("pipeline")
if not LOG.handlers:
    LOG.setLevel(logging.INFO)
    _fh = logging.FileHandler(P["logs"] / "pipeline.log", encoding="utf-8")
    _fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    LOG.addHandler(_fh)

def log(msg, level="info"):
    getattr(LOG, level)(f"[{NOTEBOOK}] {msg}")
    print(("WARNING: " if level == "warning" else "") + msg)

def activate_ultralytics():
    fork = CFG["paths"].get("fork_parent")
    if CFG["settings"]["use_archive_fork"] and fork:
        loaded = sys.modules.get("ultralytics")
        if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to(Path(fork).resolve()):
            raise RuntimeError("A different Ultralytics is already imported. Restart the kernel and run again.")
        if fork not in sys.path:
            sys.path.insert(0, fork)
        os.environ["PYTHONPATH"] = fork + os.pathsep + os.environ.get("PYTHONPATH", "")
    import ultralytics
    return ultralytics

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ultralytics = activate_ultralytics()
import torch
from ultralytics import YOLO
sys.path.insert(0, str(P["pipe_root"] / "tools"))
import trfm_variants
trfm_variants.register()   # makes the TRFM component variants buildable and loadable

assert T["batch_size"] in (8, 16, 32), "Unexpected batch size in pipeline_config.json."
print(f"Mode {CFG['mode']} · Ultralytics {ultralytics.__version__} · torch {torch.__version__} · device {T['device']}")
print(f"Batch {T['batch_size']} × accumulation {T['grad_accum_steps']} = {T['effective_batch']} images per update · "
      f"max {T['epochs']} epochs · patience {T['patience']} · seeds {T['seeds']}")

# %% [markdown]
# ## Choose what to train in this session
#
# - `RUN_ONLY = None` trains everything that is not finished yet, in the planned order.
# - `RUN_ONLY = ["baseline"]` trains only that model. Useful to fit one model into one evening.

# %% id=session-choice
RUN_ONLY = None          # e.g. ["baseline"] or ["p2_trfm", "p2"]
EXPERIMENTS = {e["id"]: e for e in CFG["experiments"]}
PLAN = [(k, s) for k, s in T["train_plan"] if RUN_ONLY is None or k in RUN_ONLY]
assert RUN_ONLY is None or all(x in EXPERIMENTS for x in RUN_ONLY), f"Unknown experiment id in RUN_ONLY: {RUN_ONLY}"

def run_dir(exp_id, seed):
    return P["runs"] / f"{exp_id}_seed{seed}"

def is_resumable(last_pt):
    """A checkpoint can be resumed only if it still holds the optimizer state (Ultralytics removes it when a run ends)."""
    import torch
    ckpt = torch.load(last_pt, map_location="cpu", weights_only=False)
    return ckpt.get("optimizer") is not None and int(ckpt.get("epoch", -1)) >= 0

def run_status(exp_id, seed):
    d = run_dir(exp_id, seed)
    if (d / "PIPELINE_DONE.json").exists():
        return "finished"
    last = d / "weights" / "last.pt"
    if last.exists():
        # Never call resume on a finished run: this Ultralytics version would then silently start a NEW
        # training with its default settings (sample dataset, batch 16), which is exactly what must not happen.
        return "will resume" if is_resumable(last) else "finished (marker missing)"
    return "not started"

# %% [markdown]
# ## Plan and time estimate
#
# The estimate scales the old baseline's measured speed on this PC (about 100 s per epoch) by each
# model's GFLOPs. Treat it as a rough guide. After the first real epochs, the measured time per epoch
# is used instead.

# %% id=plan
complexity = pd.read_csv(P["tables"] / "model_complexity.csv")
gflops = complexity[complexity.classes == 10].set_index("exp")["gflops_640"].to_dict()
ref = CFG["legacy_runs"].get("legacy_baseline_pretrained") or CFG["legacy_runs"].get("legacy_baseline_scratch")
ref_sec = 100.0
if ref and ref.get("found"):
    t = pd.read_csv(ref["results"]); t.columns = [c.strip() for c in t.columns]
    ref_sec = float(t["time"].iloc[-1]) / len(t)

def measured_sec_per_epoch(exp_id, seed):
    f = run_dir(exp_id, seed) / "results.csv"
    if not f.exists():
        return None
    t = pd.read_csv(f); t.columns = [c.strip() for c in t.columns]
    return float(t["time"].diff().clip(lower=0).median()) if len(t) > 2 else None

plan = []
for exp_id, seed in PLAN:
    sec = measured_sec_per_epoch(exp_id, seed) or ref_sec * gflops[exp_id] / gflops["baseline"]
    status = run_status(exp_id, seed)
    done_epochs = 0
    if (run_dir(exp_id, seed) / "results.csv").exists():
        done_epochs = len(pd.read_csv(run_dir(exp_id, seed) / "results.csv"))
    remaining = 0 if status.startswith("finished") else max(T["epochs"] - done_epochs, 0)
    plan.append({"model": EXPERIMENTS[exp_id]["display"], "seed": seed, "status": status,
                 "epochs_done": done_epochs, "max_epochs": T["epochs"],
                 "est_hours_remaining": round(remaining * sec / 3600, 1)})
plan = pd.DataFrame(plan)
print(f"Estimated time still needed: {plan.est_hours_remaining.sum():.1f} h (upper bound; early stopping can shorten it)")
plan

# %% [markdown]
# ## Training functions
#
# - `make_backbone_init` is used only when `INIT_MODE = "backbone"` in notebook 00. It copies the
#   backbone (layers 0–8, identical in all four designs) from a pretrained file into each model,
#   so all four start from the same point (the comparison detectors have different backbones and
#   only receive the layers whose shapes match; the notebook reports how many). New layers (P2 branch, TRFM, detection heads) start random.
# - `train_one` starts a run, or resumes it from `last.pt`, and writes `PIPELINE_DONE.json` at the end.

# %% id=train-functions
def make_backbone_init(exp, seed):
    from ultralytics.nn.tasks import DetectionModel
    src_path = Path(CFG["settings"]["backbone_weights"])
    if not src_path.exists():
        raise FileNotFoundError(f"INIT_MODE='backbone' but {src_path} does not exist.")
    ckpt = torch.load(src_path, map_location="cpu", weights_only=False)
    src = (ckpt.get("ema") or ckpt["model"]).float().state_dict()
    torch.manual_seed(seed)
    target = DetectionModel(exp["yaml"], nc=NC, verbose=False)
    dst = target.state_dict()
    is_backbone = lambda k: k.startswith("model.") and k.split(".")[1].isdigit() and int(k.split(".")[1]) <= 8
    keep = {k: v for k, v in src.items() if is_backbone(k) and k in dst and dst[k].shape == v.shape}
    target.load_state_dict(keep, strict=False)
    n_total = sum(1 for k in dst if is_backbone(k))
    if len(keep) < n_total:
        log(f"{exp['id']}: only {len(keep)}/{n_total} backbone tensors matched the pretrained file.", "warning")
    out = P["work"] / "init_weights" / f"{exp['id']}_seed{seed}_backbone_init.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": target, "train_args": {}, "epoch": -1, "date": datetime.now().isoformat()}, out)
    return out, len(keep), n_total

def train_kwargs(exp_id, seed, pretrained):
    return dict(
        data=CFG["paths"]["data_yaml"], epochs=T["epochs"], patience=T["patience"],
        batch=T["batch_size"], nbs=T["nominal_batch"], imgsz=T["imgsz"], device=T["device"], workers=T["workers"],
        seed=seed, pretrained=pretrained, cache=False, save=True, save_period=T["save_period"], val=True, plots=True,
        project=str(P["runs"]), name=f"{exp_id}_seed{seed}", exist_ok=True, verbose=True, **H,
    )

def wall_hours(results_csv):
    t = pd.read_csv(results_csv); t.columns = [c.strip() for c in t.columns]
    times = t["time"].to_numpy(float)
    restarts = np.nonzero(np.diff(times) < 0)[0]          # the timer restarts when a run is resumed
    return float((times[restarts].sum() + times[-1]) / 3600)

def write_done_marker(exp_id, seed, note=""):
    d = run_dir(exp_id, seed)
    res = pd.read_csv(d / "results.csv"); res.columns = [c.strip() for c in res.columns]
    best = res["metrics/mAP50-95(B)"].idxmax()
    info = {
        "exp": exp_id, "seed": seed, "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "epochs_run": int(len(res)), "max_epochs": T["epochs"], "early_stopped": bool(len(res) < T["epochs"]),
        "best_epoch": int(res.loc[best, "epoch"]), "best_mAP50_95": float(res.loc[best, "metrics/mAP50-95(B)"]),
        "best_mAP50": float(res.loc[best, "metrics/mAP50(B)"]), "wall_time_hours": round(wall_hours(d / "results.csv"), 2),
        "best_pt_sha256": hashlib.sha256((d / "weights" / "best.pt").read_bytes()).hexdigest(),
        "init_mode": CFG["settings"]["init_mode"], "batch": T["batch_size"], "accumulation": T["grad_accum_steps"],
        "ultralytics": ultralytics.__version__, "torch": torch.__version__, "note": note,
    }
    (d / "PIPELINE_DONE.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info

def train_one(exp_id, seed):
    exp, d = EXPERIMENTS[exp_id], run_dir(exp_id, seed)
    status = run_status(exp_id, seed)
    if status == "finished":
        log(f"{exp['display']} seed {seed}: already finished — skipped.")
        return
    if status == "finished (marker missing)":
        write_done_marker(exp_id, seed, note="training had finished; completion marker written afterwards")
        log(f"{exp['display']} seed {seed}: training had already finished — marked as done, not retrained.")
        return
    if status == "not started" and d.exists() and any(d.iterdir()):
        stale = d.with_name(f"{d.name}_incomplete_{datetime.now():%Y%m%d_%H%M%S}")
        shutil.move(str(d), str(stale))   # a crash before the first checkpoint; keep it aside, start clean
        log(f"Moved an unusable partial run to {stale.name}", "warning")
    torch.manual_seed(seed); np.random.seed(seed)
    try:
        if status == "will resume":
            last = d / "weights" / "last.pt"
            saved = torch.load(last, map_location="cpu", weights_only=False).get("train_args", {})
            if int(saved.get("batch", -1)) != T["batch_size"] or Path(str(saved.get("data", ""))) != Path(CFG["paths"]["data_yaml"]):
                raise RuntimeError(f"{last} was saved with batch={saved.get('batch')} and data={saved.get('data')}, not batch {T['batch_size']} and "
                                   "this pipeline's dataset. Move this run folder away and train the model again.")
            log(f"{exp['display']} seed {seed}: resuming from {last}")
            YOLO(str(last)).train(resume=True)
        else:
            if CFG["settings"]["init_mode"] == "backbone":
                init, n_ok, n_all = make_backbone_init(exp, seed)
                log(f"{exp['display']} seed {seed}: backbone initialised from pretrained file ({n_ok}/{n_all} tensors)")
                model = YOLO(exp["yaml"]).load(str(init))
                pretrained = str(init)
            else:
                model = YOLO(exp["yaml"])
                pretrained = False
            log(f"{exp['display']} seed {seed}: training started")
            model.train(**train_kwargs(exp_id, seed, pretrained))
    except AssertionError as exc:
        if "nothing to resume" not in str(exc):
            raise
        log(f"{exp['display']} seed {seed}: training had already finished.")
    info = write_done_marker(exp_id, seed)
    log(f"{exp['display']} seed {seed}: done — {info['epochs_run']} epochs"
        f"{' (early stop)' if info['early_stopped'] else ''}, best epoch {info['best_epoch']}, "
        f"mAP50-95 {info['best_mAP50_95']:.4f}, {info['wall_time_hours']} h")

# %% [markdown]
# ## Train
#
# Ultralytics prints one progress bar per epoch, then a validation line (`all  548  …  P  R  mAP50
# mAP50-95`). You can leave this running. If the PC must be used for something else, stop it with
# ■ and resume later.

# %% id=train-loop
start_cwd = os.getcwd()
os.chdir(P["work"])        # Ultralytics may download a small test model for its AMP check; keep it out of the main folder
try:
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"GPU memory free: {free / 1024**3:.1f} of {total / 1024**3:.1f} GB")
    for exp_id, seed in PLAN:
        t0 = time.time()
        train_one(exp_id, seed)
        print(f"--- {exp_id} seed {seed}: {(time.time() - t0) / 3600:.2f} h in this session ---\n")
except KeyboardInterrupt:
    log("Training paused by the user. Run this notebook again to resume from the last saved epoch.", "warning")
except torch.cuda.OutOfMemoryError:
    log("The GPU ran out of memory. Close other programs that use the GPU (games, video, browser tabs with "
        "video), then run this notebook again. It resumes from the last saved epoch. Do NOT change the batch size mid-way.", "error")
    raise
finally:
    os.chdir(start_cwd)

# %% [markdown]
# ## Summary of all runs (`training_runs_summary.csv`)

# %% id=summary
rows = []
for exp_id, seed in T["train_plan"]:
    d = run_dir(exp_id, seed)
    marker = d / "PIPELINE_DONE.json"
    row = {"exp": exp_id, "model": EXPERIMENTS[exp_id]["display"], "seed": seed, "status": run_status(exp_id, seed),
           "run_dir": str(d)}
    if marker.exists():
        row.update(json.loads(marker.read_text(encoding="utf-8")))
    elif (d / "results.csv").exists():
        row["epochs_run"] = len(pd.read_csv(d / "results.csv"))
    rows.append(row)
summary = pd.DataFrame(rows)
summary.to_csv(P["tables"] / "training_runs_summary.csv", index=False)
cols = [c for c in ["model", "seed", "status", "epochs_run", "early_stopped", "best_epoch", "best_mAP50", "best_mAP50_95", "wall_time_hours"] if c in summary]
summary[cols]

# %% [markdown]
# ## What to check before moving on
#
# - [ ] Every row in the summary says **finished**. If not, run this notebook again later; it resumes.
# - [ ] `best_mAP50_95` is higher for the P2 models than for the baseline. If it isn't, that is a real
#   finding, so report it honestly rather than re-running until it looks better.
# - [ ] `early_stopped` True is fine: the model stopped improving and the best checkpoint is kept.
# - [ ] If a run crashed with "out of memory", close other GPU programs and re-run. **Never change the batch size mid-way.**
#
# **Next:** `04_evaluate_and_export_results.ipynb`.
