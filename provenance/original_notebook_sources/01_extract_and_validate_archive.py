# %% [markdown]
# # 01 · Extract and validate the archive
#
# **What this notebook does**
#
# 1. finds the manuscript (`input/manuscript.docx`) and checks that it opens,
# 2. extracts the RAR archive into `input/results/` (skipped if already extracted),
# 3. lists every file with its size and a fingerprint (SHA-256) → `archive_manifest.csv`,
# 4. checks which results are present and which are **missing**,
# 5. loads the modified Ultralytics code (with TRFM) from the archive,
# 6. prepares the four model definitions, including the **P2-only model that the draft never ran**,
# 7. measures the true size of each model (parameters and GFLOPs) for the 10 VisDrone classes.
#
# **Where to put your files** (before running):
#
# ```
# mahmoud_paper_pipeline/
# └── input/
#     ├── manuscript.docx      <- the Word manuscript (any .docx name works)
#     └── yolov12n.rar         <- the archive (any .rar name works)
#         or results/          <- if you already extracted it, put the extracted folders here
# ```
#
# Run time: 1–3 minutes.

# %% id=load-config
NOTEBOOK = "01"
import json, os, sys, shutil, hashlib, logging, subprocess, zipfile
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd

CFG_PATH = Path("pipeline_config.json").resolve()
if not CFG_PATH.exists():
    raise FileNotFoundError("pipeline_config.json not found. Run 00_environment_and_config.ipynb first, "
                            "from the mahmoud_paper_pipeline folder.")
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
P = {k: Path(v) for k, v in CFG["paths"].items()}

LOG = logging.getLogger("pipeline")
if not LOG.handlers:
    LOG.setLevel(logging.INFO)
    _fh = logging.FileHandler(P["logs"] / "pipeline.log", encoding="utf-8")
    _fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    LOG.addHandler(_fh)

def log(msg, level="info"):
    getattr(LOG, level)(f"[{NOTEBOOK}] {msg}")
    print(("WARNING: " if level == "warning" else "") + msg)

def save_config():
    CFG_PATH.write_text(json.dumps(CFG, indent=2), encoding="utf-8")

def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()

print("Mode:", CFG["mode"])

# %% [markdown]
# ## 1 · Manuscript

# %% id=find-manuscript
inp = P["input"]
candidates = [inp / "manuscript.docx"] + sorted(p for p in inp.glob("*.docx") if not p.name.startswith("~$"))
manuscript = next((p for p in candidates if p.exists()), None)
if manuscript is None:
    raise FileNotFoundError(f"No Word file found in {inp}. Copy the manuscript there as 'manuscript.docx'.")
with zipfile.ZipFile(manuscript) as z:
    if "word/document.xml" not in z.namelist():
        raise ValueError(f"{manuscript.name} is not a valid .docx file (Word 2007 or newer).")
work_copy = P["manuscript_work"] / "manuscript.docx"
shutil.copy2(manuscript, work_copy)
CFG["paths"]["manuscript"] = str(work_copy)
manuscript_sha = sha256(work_copy)
log(f"Manuscript: {manuscript.name} ({manuscript.stat().st_size/1e6:.1f} MB), sha256 {manuscript_sha[:12]}…")

# %% [markdown]
# ## 2 · Extract the RAR archive
#
# The cell tries the tools usually present on Windows: 7-Zip, WinRAR's UnRAR, then the `tar`
# command built into Windows 10/11. If all fail, extract the RAR yourself (right-click →
# *Extract to…*) into `input/results/` and run the cell again.

# %% id=extract-rar
RESULTS = P["results_input"]

def find_extractors():
    options = {
        "7-Zip": ["7z", r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe"],
        "WinRAR UnRAR": ["unrar", r"C:\Program Files\WinRAR\UnRAR.exe", r"C:\Program Files (x86)\WinRAR\UnRAR.exe"],
        "Windows tar": ["tar"],
    }
    found = []
    for name, cands in options.items():
        for c in cands:
            exe = shutil.which(c) or (c if Path(c).exists() else None)
            if exe:
                found.append((name, exe))
                break
    return found

def extract_rar(rar, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for name, exe in find_extractors():
        if name == "7-Zip":
            cmd = [exe, "x", "-y", f"-o{dest}", str(rar)]
        elif name == "WinRAR UnRAR":
            cmd = [exe, "x", "-o+", str(rar), str(dest) + os.sep]
        else:
            cmd = [exe, "-xf", str(rar), "-C", str(dest)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and any(dest.rglob("results.csv")):
            return name
        log(f"{name} could not extract the archive (exit code {res.returncode}). Trying the next tool.", "warning")
    try:
        import rarfile
        with rarfile.RarFile(rar) as rf:
            rf.extractall(dest)
        return "rarfile"
    except Exception:
        pass
    raise RuntimeError("Could not extract the RAR automatically. Extract it manually into "
                       f"{dest} (right-click → Extract with 7-Zip/WinRAR) and run this cell again.")

rar_files = sorted(inp.glob("*.rar"))
if RESULTS.exists() and any(RESULTS.rglob("results.csv")):
    log(f"Archive already extracted in {RESULTS} — extraction skipped.")
elif rar_files:
    rar = rar_files[0]
    log(f"Extracting {rar.name} ({rar.stat().st_size/1e6:.0f} MB) …")
    tool = extract_rar(rar, RESULTS)
    log(f"Extracted with {tool}.")
else:
    raise FileNotFoundError(f"Put the .rar archive in {inp}, or its extracted contents in {RESULTS}.")
if rar_files:
    CFG["paths"]["rar_file"] = str(rar_files[0])
    CFG["archive"] = {"rar_name": rar_files[0].name, "rar_sha256": sha256(rar_files[0])}

# %% [markdown]
# ## 3 · File inventory (`archive_manifest.csv`)
#
# One row per file: where it is, its size, what kind of file it is, which training run it belongs to,
# and its SHA-256 fingerprint. The fingerprint changes if even one byte of the file changes, so later
# you can prove which exact files the paper was built from.

# %% id=manifest
def categorize(rel):
    suffix = rel.suffix.lower()
    if "__pycache__" in rel.parts:
        return "python cache"
    if "ultralytics" in rel.parts:
        return "library code (modified Ultralytics)"
    if suffix == ".pt":
        return "model weights"
    if rel.name == "results.csv":
        return "training log"
    if rel.name == "args.yaml":
        return "training settings"
    if suffix in {".yaml", ".yml"}:
        return "model/dataset config"
    if suffix == ".ipynb":
        return "notebook"
    if suffix in {".png", ".jpg", ".jpeg"}:
        return "plot or image"
    return "other"

run_dirs = sorted({p.parent for p in RESULTS.rglob("results.csv")})
rows = []
for f in sorted(p for p in RESULTS.rglob("*") if p.is_file()):
    rel = f.relative_to(RESULTS)
    run = next((d.name for d in run_dirs if d in f.parents), "")
    rows.append({"path": rel.as_posix(), "size_bytes": f.stat().st_size, "category": categorize(rel),
                 "run_folder": run, "sha256": sha256(f)})
manifest = pd.DataFrame(rows)
manifest.to_csv(P["tables"] / "archive_manifest.csv", index=False)
summary = manifest.groupby("category").agg(files=("path", "count"), megabytes=("size_bytes", lambda s: round(s.sum() / 1e6, 1)))
log(f"Inventory: {len(manifest)} files → tables/archive_manifest.csv")
summary

# %% [markdown]
# ## 4 · Training runs found in the archive
#
# Each training run is a folder with `results.csv` (one row per epoch), `args.yaml` (the settings)
# and `weights/best.pt` + `weights/last.pt`. The table explains what each run is and whether the
# draft manuscript used it.

# %% id=legacy-runs
LEGACY_SPEC = {
    "legacy_baseline_pretrained": dict(folder="train-4", exp="baseline", display="YOLOv12n (draft baseline, run train-4)",
        used_in_draft=True, evaluate=True, note="Started from the yolov12n.pt weights file; batch 16."),
    "legacy_baseline_scratch": dict(folder="yolov12n_baseline", exp="baseline", display="YOLOv12n (from scratch, not used in draft)",
        used_in_draft=False, evaluate=True, note="Random starting weights; batch 16."),
    "legacy_trfm": dict(folder="yolov12n_trfm", exp="trfm", display="YOLOv12n-TRFM (draft)",
        used_in_draft=True, evaluate=True, note="Random starting weights; batch 16; resumed once at epoch 226."),
    "legacy_p2_trfm": dict(folder="yolov12n_p2_trfm_colab_test-10", exp="p2_trfm", display="YOLOv12n-P2-TRFM (draft)",
        used_in_draft=True, evaluate=True, note="100 epochs on Colab, batch 8, started from an already-trained checkpoint."),
    "legacy_smoke_test": dict(folder="yolov12n_trfm_test-3", exp="trfm", display="5-epoch test run",
        used_in_draft=False, evaluate=False, note="Short code test; not a result."),
}
legacy, table = {}, []
by_name = {d.name: d for d in run_dirs}
for role, spec in LEGACY_SPEC.items():
    d = by_name.get(spec["folder"])
    entry = {**spec, "role": role, "found": d is not None}
    if d is not None:
        entry.update(dir=str(d), results=str(d / "results.csv"), args=str(d / "args.yaml"),
                     best=str(d / "weights" / "best.pt"), last=str(d / "weights" / "last.pt"))
        entry["has_weights"] = (d / "weights" / "best.pt").exists()
        entry["epochs_logged"] = len(pd.read_csv(d / "results.csv"))
    legacy[role] = entry
    table.append({k: entry.get(k) for k in ["role", "folder", "found", "used_in_draft", "epochs_logged", "has_weights", "note"]})
for d in run_dirs:
    if d.name not in {s["folder"] for s in LEGACY_SPEC.values()}:
        log(f"Unrecognised run folder '{d.name}' — listed in the manifest but not used.", "warning")
CFG["legacy_runs"] = legacy
pd.DataFrame(table)

# %% [markdown]
# ## 5 · What is present, what is missing (`archive_validation.csv`)
#
# Status meanings: **OK** = present and usable · **MISSING** = needed but absent ·
# **WARNING** = present but with a problem the manuscript must address.

# %% id=validation
checks = []
def check(item, ok, detail, meaning, status_if_bad="MISSING"):
    checks.append({"item": item, "status": "OK" if ok else status_if_bad, "detail": detail, "what_it_means": meaning})

check("Manuscript .docx", True, work_copy.name, "The manuscript opens and will be audited in notebook 06.")
fork_hits = [p.parents[3] for p in RESULTS.rglob("trfm.py")
             if p.parent.name == "modules" and p.parents[1].name == "nn" and p.parents[2].name == "ultralytics"
             and (p.parents[2] / "__init__.py").exists()]
check("TRFM source code (modified Ultralytics)", bool(fork_hits), str(fork_hits[0]) if fork_hits else "not found",
      "Needed to build and train the TRFM models.")
yaml_hits = {name: sorted(RESULTS.rglob(name)) for name in ["yolov12n.yaml", "yolov12n_trfm.yaml", "yolov12n_p2_trfm.yaml"]}
for name, hits in yaml_hits.items():
    check(f"Model definition {name}", bool(hits), f"{len(hits)} copy/copies", "Defines the network layer by layer.")
check("Model definition yolov12n_p2.yaml (P2 only)", False, "not in archive",
      "The P2-only ablation was never defined or trained. This notebook creates it; notebook 03 trains it.")
for role, e in legacy.items():
    if not e["used_in_draft"]:
        continue
    check(f"Run '{e['folder']}' ({e['display']})", e["found"] and e.get("has_weights", False),
          f"{e.get('epochs_logged', 0)} epochs logged" if e["found"] else "folder not found",
          "Training log and weights behind the draft's numbers.")
check("YOLOv12n-P2 results (Tables III and V)", False, "no run folder",
      "The draft's tables say 'Pending'. Notebook 03 trains this model.")
p2 = legacy.get("legacy_p2_trfm", {})
if p2.get("found"):
    curve = pd.read_csv(p2["results"])
    curve.columns = [c.strip() for c in curve.columns]
    first = float(curve["metrics/mAP50(B)"].iloc[0])
    check("P2-TRFM: complete 300-epoch training history", False,
          f"only {len(curve)} epochs logged; epoch-1 mAP@50 = {first:.3f}",
          "A model trained from zero scores near 0.02 after one epoch. A score of "
          f"{first:.2f} means this run continued from an earlier, already-trained model whose logs are not in the archive. "
          "The '300 epochs' claim cannot be verified.", status_if_bad="WARNING")
validation = pd.DataFrame(checks)
validation.to_csv(P["tables"] / "archive_validation.csv", index=False)
validation

# %% [markdown]
# ## 6 · Load the modified Ultralytics (with TRFM)
#
# The archive contains the exact copy of the Ultralytics library that the author changed to add
# TRFM. Using it (instead of a fresh download) guarantees the models are built with the same code.
#
# If you see *"A different Ultralytics is already imported"*, restart the kernel
# (**Kernel → Restart Kernel**) and run this notebook again from the top.

# %% id=activate-fork
fork = fork_hits[0] if fork_hits else None
if CFG["settings"]["use_archive_fork"]:
    if fork is None:
        raise RuntimeError("TRFM code not found in the archive. Set USE_ARCHIVE_FORK = False in notebook 00 "
                           "if your installed Ultralytics already contains TRFM.")
    loaded = sys.modules.get("ultralytics")
    if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to(fork.resolve()):
        raise RuntimeError("A different Ultralytics is already imported. Restart the kernel and run again.")
    if str(fork) not in sys.path:
        sys.path.insert(0, str(fork))
    os.environ["PYTHONPATH"] = str(fork) + os.pathsep + os.environ.get("PYTHONPATH", "")
    CFG["paths"]["fork_parent"] = str(fork)

import ultralytics
import ultralytics.nn.tasks as tasks
if not hasattr(tasks, "TRFM"):
    raise RuntimeError("The Ultralytics in use has no TRFM module.")
trfm_file = Path(sys.modules[tasks.TRFM.__module__].__file__)
CFG["versions"].update(ultralytics=ultralytics.__version__, ultralytics_path=str(Path(ultralytics.__file__).parent),
                       trfm_sha256=sha256(trfm_file))
log(f"Ultralytics {ultralytics.__version__} from {Path(ultralytics.__file__).parent}")
log(f"TRFM code: {trfm_file} (sha256 {CFG['versions']['trfm_sha256'][:12]}…)")

# %% [markdown]
# ## 7 · Model definitions, including the new P2-only model
#
# The P2-only model is the proposed model with the single TRFM layer removed. The later layer
# numbers shift down by one. Everything else is identical, so comparing P2-only with P2-TRFM
# shows exactly what TRFM adds.

# %% id=model-configs
P2_ONLY_YAML = """# YOLOv12n-P2 (P2 detection head, no TRFM) - ablation model created by the reproducibility pipeline.
# Identical to yolov12n_p2_trfm.yaml with layer 17 (TRFM) removed and later indices shifted by -1.
nc: 80
scales:
  n: [0.50, 0.25, 1024]
  s: [0.50, 0.50, 1024]
  m: [0.50, 1.00, 512]
  l: [1.00, 1.00, 512]
  x: [1.00, 1.50, 512]
backbone:
  - [-1, 1, Conv,  [64, 3, 2]]          # 0-P1/2
  - [-1, 1, Conv,  [128, 3, 2, 1, 2]]    # 1-P2/4
  - [-1, 2, C3k2,  [256, False, 0.25]]   # 2-P2/4
  - [-1, 1, Conv,  [256, 3, 2, 1, 4]]    # 3-P3/8
  - [-1, 2, C3k2,  [512, False, 0.25]]   # 4-P3/8
  - [-1, 1, Conv,  [512, 3, 2]]          # 5-P4/16
  - [-1, 4, A2C2f, [512, True, 4]]       # 6-P4/16
  - [-1, 1, Conv,  [1024, 3, 2]]         # 7-P5/32
  - [-1, 4, A2C2f, [1024, True, 1]]      # 8-P5/32
head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]  # 9
  - [[-1, 6], 1, Concat, [1]]                    # 10 cat backbone P4
  - [-1, 2, A2C2f, [512, False, -1]]             # 11 P4/16
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]  # 12
  - [[-1, 4], 1, Concat, [1]]                    # 13 cat backbone P3
  - [-1, 2, A2C2f, [256, False, -1]]             # 14 P3/8
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]  # 15
  - [[-1, 2], 1, Concat, [1]]                    # 16 cat backbone P2
  - [-1, 2, A2C2f, [256, False, -1]]             # 17 P2/4-small
  - [-1, 1, Conv, [256, 3, 2]]                   # 18
  - [[-1, 14], 1, Concat, [1]]                   # 19 cat head P3
  - [-1, 2, A2C2f, [256, False, -1]]             # 20 P3/8
  - [-1, 1, Conv, [512, 3, 2]]                   # 21
  - [[-1, 11], 1, Concat, [1]]                   # 22 cat head P4
  - [-1, 2, A2C2f, [512, False, -1]]             # 23 P4/16
  - [-1, 1, Conv, [1024, 3, 2]]                  # 24
  - [[-1, 8], 1, Concat, [1]]                    # 25 cat backbone P5
  - [-1, 2, C3k2, [1024, True]]                  # 26 P5/32
  - [[17, 20, 23, 26], 1, Detect, [nc]]          # 27 Detect(P2, P3, P4, P5)
"""
cfg_dir = P["model_cfg"]
for name, hits in yaml_hits.items():
    if not hits:
        raise FileNotFoundError(f"{name} not found in the archive.")
    hashes = {sha256(h) for h in hits}
    if len(hashes) > 1:
        log(f"{name}: {len(hits)} different copies in the archive; using {hits[0]}", "warning")
    shutil.copy2(hits[0], cfg_dir / name)
(cfg_dir / "yolov12n_p2.yaml").write_text(P2_ONLY_YAML, encoding="utf-8")

# Comparison detectors: the standard Ultralytics definitions shipped with the same library copy.
lib_cfg = Path(ultralytics.__file__).parent / "cfg" / "models"
for src, dst in [("v8/yolov8.yaml", "yolov8n.yaml"), ("11/yolo11.yaml", "yolo11n.yaml"), ("v8/yolov8-p2.yaml", "yolov8n-p2.yaml")]:
    shutil.copy2(lib_cfg / src, cfg_dir / dst)

# TRFM component ablation: the proposed model with TRFM replaced by a variant missing one part.
p2_trfm_text = (cfg_dir / "yolov12n_p2_trfm.yaml").read_text(encoding="utf-8")
assert p2_trfm_text.count("TRFM, [") == 1, "expected exactly one TRFM layer in yolov12n_p2_trfm.yaml"
for suffix, module in [("nocontext", "TRFM_NoContext"), ("nogate", "TRFM_NoGate"), ("sumfusion", "TRFM_SumFusion")]:
    (cfg_dir / f"yolov12n_p2_trfm_{suffix}.yaml").write_text(
        f"# TRFM component ablation ({module}), generated by the pipeline\n" + p2_trfm_text.replace("TRFM, [", f"{module}, ["),
        encoding="utf-8")

# TRFM as a plug-in: YOLOv8n-P2 with TRFM inserted right after its P2 feature fusion (as in the proposed model).
v8p2 = (lib_cfg / "v8/yolov8-p2.yaml").read_text(encoding="utf-8")
p2_concat = "  - [[-1, 2], 1, Concat, [1]] # cat backbone P2\n"
v8_detect = "[[18, 21, 24, 27], 1, Detect, [nc]]"
assert v8p2.count(p2_concat) == 1 and v8p2.count(v8_detect) == 1, "unexpected yolov8-p2.yaml layout"
(cfg_dir / "yolov8n-p2-trfm.yaml").write_text(
    "# YOLOv8n-P2 + TRFM (TRFM after the P2 fusion; later layer indices shifted by +1), generated by the pipeline\n"
    + v8p2.replace(p2_concat, p2_concat + "  - [-1, 1, TRFM, [128]] # 18 TRFM for P2 tiny-object feature recovery\n")
          .replace(v8_detect, "[[19, 22, 25, 28], 1, Detect, [nc]]"), encoding="utf-8")

# The variants live in tools/trfm_variants.py and are registered with Ultralytics' model builder.
sys.path.insert(0, str(P["pipe_root"] / "tools"))
import trfm_variants
trfm_variants.register()
for exp in CFG["experiments"]:
    exp["yaml"] = str(cfg_dir / exp["yaml_name"])
    assert Path(exp["yaml"]).exists(), exp["yaml"]
log(f"Model definitions copied to {cfg_dir}")

# %% [markdown]
# ## 8 · True model size: parameters and GFLOPs
#
# The model files say `nc: 80` (the 80 COCO classes), but training on VisDrone replaces that with
# 10 classes, which makes the output layers smaller. The draft mixed the two: its baseline numbers are
# 10-class, while its TRFM and P2-TRFM numbers are 80-class. This cell measures both so the difference
# is visible. **Only the 10-class numbers belong in the paper.**
#
# It also records every layer's output size (`architecture_layers.csv`). Use that table to redraw
# Fig. 1 exactly, because the draft's Fig. 1 does not match the code.

# %% id=model-complexity
import torch, yaml as pyyaml
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import get_flops

complexity, layers = [], []
for exp in CFG["experiments"]:
    spec = pyyaml.safe_load(Path(exp["yaml"]).read_text(encoding="utf-8"))
    yaml_layers = spec["backbone"] + spec["head"]
    for nc in (10, 80):
        model = DetectionModel(exp["yaml"], nc=nc, verbose=False)
        n_params = sum(p.numel() for p in model.parameters())
        n_layers = sum(1 for m in model.modules() if len(m._modules) == 0)   # Ultralytics counts leaf modules as "layers"
        complexity.append({"exp": exp["id"], "display": exp["display"], "classes": nc, "params": n_params,
                           "params_M": round(n_params / 1e6, 3), "gflops_640": round(get_flops(model, 640), 1),
                           "layers": n_layers})
        if nc != 10:
            continue
        shapes, hooks = {}, []
        for k, layer in enumerate(model.model):
            hooks.append(layer.register_forward_hook(
                lambda mod, inp_, out, k=k: shapes.__setitem__(k, tuple(out.shape) if torch.is_tensor(out) else None)))
        model.eval()
        with torch.no_grad():
            model(torch.zeros(1, 3, 640, 640))
        for h in hooks:
            h.remove()
        for k, layer in enumerate(model.model):
            shape = shapes.get(k)
            layers.append({
                "exp": exp["id"], "layer": k, "part": "backbone" if k < len(spec["backbone"]) else "head",
                "from": str(layer.f), "repeats": yaml_layers[k][1], "module": layer.type.split(".")[-1],
                "yaml_args": str(yaml_layers[k][3]), "params": int(sum(p.numel() for p in layer.parameters())),
                "out_channels": shape[1] if shape else None,
                "out_h_w": f"{shape[2]}x{shape[3]}" if shape else "(detections)",
                "stride": int(640 // shape[2]) if shape else None,
            })
complexity = pd.DataFrame(complexity)
complexity.to_csv(P["tables"] / "model_complexity.csv", index=False)
pd.DataFrame(layers).to_csv(P["tables"] / "architecture_layers.csv", index=False)
complexity.pivot(index="display", columns="classes", values=["params_M", "gflops_640"])

# %% [markdown]
# ## 9 · Were the draft's models built from these definitions?
#
# Every saved model contains the exact layer list it was built from. This cell compares that list
# with the model definition the paper claims to use. If they differ, the draft compared different
# networks, not just different training settings.

# %% id=legacy-architecture
yaml_of = {e["id"]: e["yaml"] for e in CFG["experiments"]}
arch_checks = []
for role, e in legacy.items():
    if not e.get("found") or not e.get("has_weights"):
        continue
    ckpt = torch.load(e["best"], map_location="cpu", weights_only=False)
    net = ckpt.get("ema") or ckpt["model"]
    design = pyyaml.safe_load(Path(yaml_of[e["exp"]]).read_text(encoding="utf-8"))
    same = (net.yaml["backbone"] + net.yaml["head"]) == (design["backbone"] + design["head"])
    n_params = sum(p.numel() for p in net.parameters())
    e["same_architecture_as_design"] = bool(same)
    arch_checks.append({"run": e["folder"], "claimed design": Path(yaml_of[e["exp"]]).name, "same layers": same,
                        "params_M": round(n_params / 1e6, 3)})
    if e["used_in_draft"]:
        check(f"Run '{e['folder']}' is built from {Path(yaml_of[e['exp']]).name}", same, f"{n_params / 1e6:.3f} M parameters",
              "Same layer list as the definition." if same else
              "DIFFERENT layer list: this run is another network (e.g. standard YOLOv12n instead of the archive's 'turbo' "
              "variant with grouped convolutions in layers 1 and 3). The draft compared different backbones.",
              status_if_bad="WARNING")
validation = pd.DataFrame(checks)
validation.to_csv(P["tables"] / "archive_validation.csv", index=False)
CFG["legacy_runs"] = legacy
pd.DataFrame(arch_checks)

# %% id=save
def md_table(df):
    try:
        return df.to_markdown(index=False)
    except ImportError:   # the optional 'tabulate' package is not installed
        return "```\n" + df.to_string(index=False) + "\n```"

CFG["dataset"] = CFG.get("dataset", {})
save_config()
report = [
    "# Notebook 01 · Archive report", "",
    f"- Manuscript: `{manuscript.name}` (sha256 `{manuscript_sha[:16]}…`)",
    f"- Archive: `{CFG.get('archive', {}).get('rar_name', 'extracted folder')}`, {len(manifest)} files",
    f"- Ultralytics: {CFG['versions']['ultralytics']} (TRFM sha256 `{CFG['versions']['trfm_sha256'][:16]}…`)", "",
    "## Presence checks", "", md_table(validation), "",
    "## Model size (10 classes = correct for the paper)", "",
    md_table(complexity[complexity.classes == 10][["display", "params_M", "gflops_640", "layers"]]),
]
(P["reports"] / "01_archive_report.md").write_text("\n".join(report), encoding="utf-8")
log("Saved tables/archive_manifest.csv, archive_validation.csv, model_complexity.csv, architecture_layers.csv, reports/01_archive_report.md")

# %% [markdown]
# ## What to check before moving on
#
# - [ ] Section 3 lists about 765 files, and the "model weights" row shows 10 files.
# - [ ] Section 5 shows **MISSING** for the P2-only model and a **WARNING** for the P2-TRFM history.
#   That is expected: those are problems in the draft that this pipeline fixes.
# - [ ] Section 6 says Ultralytics was loaded from `input/results/yolov12_project`.
# - [ ] Section 8, 10-class column: YOLOv12n ≈ 2.54 M / 6.0 GFLOPs, YOLOv12n-P2-TRFM ≈ 2.94 M / 13.2 GFLOPs.
# - [ ] Section 9: the draft baseline `train-4` shows `same layers = False`. It is a different network
#   from the one the TRFM models are built on, one more reason the draft's comparison was unfair.
#
# **Next:** `02_data_audit_and_preprocessing.ipynb`.
