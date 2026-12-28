# %% [markdown]
# # 02 · Data audit and preprocessing
#
# **Part A, the old results:** checks every training log in the archive for gaps, duplicates and
# missing values, and puts the training settings of all old runs side by side. That table shows
# exactly why the draft's comparison was unfair.
#
# **Part B, the dataset:** downloads VisDrone if needed (in smoke mode it creates a tiny fake
# dataset instead). It then checks every image and label file for problems:
# - corrupt images, missing or extra label files,
# - class numbers outside 0–9 (mismatched labels),
# - boxes outside the image or with zero size, duplicate boxes,
# - the same image appearing twice, especially in both training and validation ("leakage").
#
# It also measures how small the objects are, which is the paper's central topic.
#
# Run time: about 1 minute for Part A. Part B takes 5–30 minutes the first time in full mode
# (2 GB download), then about 3 minutes.

# %% id=load-config
NOTEBOOK = "02"
import json, os, sys, shutil, hashlib, logging
from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import yaml
from PIL import Image

CFG_PATH = Path("pipeline_config.json").resolve()
if not CFG_PATH.exists():
    raise FileNotFoundError("pipeline_config.json not found. Run notebooks 00 and 01 first.")
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
P = {k: Path(v) for k, v in CFG["paths"].items()}
if "legacy_runs" not in CFG:
    raise RuntimeError("Run 01_extract_and_validate_archive.ipynb first.")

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

CLASS_NAMES = CFG["class_names"]
NC = len(CLASS_NAMES)
print("Mode:", CFG["mode"])

# %% [markdown]
# ## Part A · Audit of the old training logs

# %% id=legacy-log-audit
METRICS = {"P": "metrics/precision(B)", "R": "metrics/recall(B)", "mAP50": "metrics/mAP50(B)", "mAP50_95": "metrics/mAP50-95(B)"}

def load_results(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df

audit_rows, curves = [], []
for role, e in CFG["legacy_runs"].items():
    if not e.get("found"):
        continue
    df = load_results(e["results"])
    args = yaml.safe_load(Path(e["args"]).read_text(encoding="utf-8"))
    ep = df["epoch"].astype(int)
    best = df[METRICS["mAP50_95"]].idxmax()   # this Ultralytics version picks best.pt by mAP@50:95
    first_map50 = float(df[METRICS["mAP50"]].iloc[0])
    issues = []
    if df.isna().sum().sum():
        issues.append(f"{int(df.isna().sum().sum())} missing values")
    if ep.duplicated().any():
        issues.append(f"{int(ep.duplicated().sum())} duplicated epochs")
    if (ep.diff().dropna() != 1).any():
        issues.append("gaps in epoch numbering")
    if first_map50 > 0.10:
        issues.append(f"epoch-1 mAP@50 = {first_map50:.3f}: continued from an already-trained model (earlier history missing)")
    if len(df) != int(args.get("epochs", len(df))):
        issues.append(f"{len(df)} epochs logged but settings say {args.get('epochs')}")
    row = {"role": role, "folder": e["folder"], "used_in_draft": e["used_in_draft"], "epochs_logged": len(df),
           "first_epoch": int(ep.iloc[0]), "last_epoch": int(ep.iloc[-1]), "first_epoch_mAP50": round(first_map50, 4),
           "best_epoch": int(df.loc[best, "epoch"])}
    for k, col in METRICS.items():
        row[f"last_{k}"] = float(df[col].iloc[-1])
        row[f"best_{k}"] = float(df.loc[best, col])
    row["issues"] = "; ".join(issues) if issues else "none"
    audit_rows.append(row)
    long = df.melt(id_vars="epoch", var_name="metric", value_name="value")
    long.insert(0, "role", role); long.insert(1, "exp", e["exp"]); long.insert(2, "folder", e["folder"])
    curves.append(long)
legacy_audit = pd.DataFrame(audit_rows)
legacy_audit.to_csv(P["tables"] / "legacy_results_audit.csv", index=False)
pd.concat(curves).to_csv(P["tables"] / "legacy_training_curves_long.csv", index=False)
legacy_audit[["role", "epochs_logged", "first_epoch_mAP50", "best_epoch", "last_mAP50", "last_mAP50_95", "issues"]]

# %% [markdown]
# ### Training settings of the old runs, side by side
#
# A fair comparison needs the same settings for every model. The column `differs` marks every
# setting that is **not** the same across the three runs the draft compared. "Starting weights"
# is worked out from the settings and from the epoch-1 score.
#
# Note on `copy_paste`: in this Ultralytics version, copy-paste augmentation needs segmentation
# masks. VisDrone only has boxes, so this setting most likely had no effect. The new runs set it
# to 0 everywhere so nobody has to wonder.

# %% id=legacy-settings
KEYS = ["model", "pretrained", "resume", "epochs", "batch", "nbs", "imgsz", "optimizer", "lr0", "lrf", "momentum",
        "weight_decay", "warmup_epochs", "mosaic", "close_mosaic", "mixup", "copy_paste", "scale", "seed",
        "deterministic", "amp", "patience", "save_dir"]
cols = {}
for role, e in CFG["legacy_runs"].items():
    if not e.get("found") or role == "legacy_smoke_test":
        continue
    a = yaml.safe_load(Path(e["args"]).read_text(encoding="utf-8"))
    first = float(load_results(e["results"])[METRICS["mAP50"]].iloc[0])
    model = str(a.get("model", ""))
    if first > 0.10:
        start = "already-trained checkpoint (unknown history)"
    elif model.endswith(".pt") and not a.get("resume"):
        start = f"weights file {Path(model).name}"
    else:
        start = "random weights (from scratch)"
    col = {k: str(a.get(k, "(default)")) for k in KEYS}
    col["starting weights (derived)"] = start
    col["platform (from save_dir)"] = "Google Colab" if "/content/" in str(a.get("save_dir", "")) else "local PC"
    cols[f"{e['folder']}{' *' if e['used_in_draft'] else ''}"] = col
settings = pd.DataFrame(cols)
draft_cols = [c for c in settings.columns if c.endswith("*")]
settings["differs"] = settings[draft_cols].nunique(axis=1) > 1
settings.loc[["model", "save_dir"], "differs"] = False   # paths always differ; not a setting
settings.to_csv(P["tables"] / "legacy_settings_comparison.csv")
print("* = run used in the draft manuscript")
settings

# %% id=legacy-settings-summary
diff = settings[settings["differs"]].index.tolist()
log(f"Settings that differ between the draft's compared runs: {', '.join(diff) if diff else 'none'}",
    "warning" if diff else "info")
print("\nIn plain language: the draft compared models that were trained differently "
      f"({', '.join(diff)}). Differences in results can come from these settings, not only from the new layers. "
      "Notebook 03 retrains all four models with one identical recipe.")

# %% [markdown]
# ## Part B · The dataset
#
# **Full mode:** VisDrone2019-DET is downloaded from the Ultralytics mirror on GitHub (train 1.4 GB,
# val 0.08 GB, test-dev 0.3 GB) and converted to YOLO format. Each label line becomes
# `class x_center y_center width height`, with coordinates as fractions of the image size.
#
# The conversion follows Ultralytics' own script, with two explicit choices that are logged:
# - boxes with score 0 ("ignored regions") are skipped, as in Ultralytics;
# - category 11 ("others") is skipped, because it isn't one of the 10 evaluated classes. Ultralytics'
#   script would turn it into an invalid class number 10.
#
# **You can skip the download** by uploading the dataset into the pipeline folder's `datasets/` folder,
# in either form:
# - the converted folder `datasets/VisDrone/` (with `images/` and `labels/`), e.g. copied from the PC
#   after its notebook 02 ran, or
# - the three original files `VisDrone2019-DET-train.zip`, `VisDrone2019-DET-val.zip`,
#   `VisDrone2019-DET-test-dev.zip` directly inside `datasets/`.
#
# **On Colab** the dataset is used from the fast local disk (`/content/VisDrone`). This notebook also
# saves it once as a single archive, `datasets/VisDrone_yolo.tar`, on Drive. Every later session
# unpacks that archive in 1–3 minutes (the first cell of each notebook does it automatically).
#
# **Smoke mode:** a small fake dataset of coloured rectangles is generated instead (about 1 MB).

# %% id=activate-fork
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

ultralytics = activate_ultralytics()
print("Ultralytics", ultralytics.__version__, "from", Path(ultralytics.__file__).parent)

# %% id=get-dataset
ROOT = P["dataset_root"]
SPLITS = ["train", "val", "test"]
EXPECTED_IMAGES = {"train": 6471, "val": 548, "test": 1610} if CFG["mode"] == "full" else {"train": 32, "val": 16, "test": 8}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

def dataset_ready():
    return all((ROOT / "images" / s).is_dir() and any((ROOT / "labels" / s).glob("*.txt")) for s in SPLITS)

def convert_visdrone_split(src, split):
    """Convert one VisDrone2019-DET folder (images/ + annotations/) to YOLO format."""
    img_dir, lab_dir = ROOT / "images" / split, ROOT / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    for img in (src / "images").glob("*.jpg"):
        shutil.move(str(img), img_dir / img.name)
    skipped = Counter()
    for ann in sorted((src / "annotations").glob("*.txt")):
        with Image.open(img_dir / f"{ann.stem}.jpg") as im:
            W, H = im.size
        out = []
        for row in ann.read_text(encoding="utf-8").strip().splitlines():
            v = [x for x in row.strip().split(",") if x != ""]
            if len(v) < 6:
                skipped["malformed line"] += 1; continue
            x, y, w, h, score, cat = int(v[0]), int(v[1]), int(v[2]), int(v[3]), v[4], int(v[5])
            if score == "0":
                skipped["score 0 (ignored region)"] += 1; continue
            if cat == 0 or cat == 11:
                skipped[f"category {cat} ({'ignored region' if cat == 0 else 'others'})"] += 1; continue
            x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)   # clip to the image
            if x1 <= x0 or y1 <= y0:
                skipped["zero-size box"] += 1; continue
            if (x0, y0, x1, y1) != (x, y, x + w, y + h):
                skipped["clipped to image border (kept)"] += 1
            out.append(f"{cat - 1} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
        (lab_dir / f"{ann.stem}.txt").write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")
    return skipped

def download_visdrone():
    from ultralytics.utils.downloads import download
    from ultralytics.utils import ASSETS_URL
    ROOT.mkdir(parents=True, exist_ok=True)
    parts = {"VisDrone2019-DET-train": "train", "VisDrone2019-DET-val": "val", "VisDrone2019-DET-test-dev": "test"}
    download([f"{ASSETS_URL}/{name}.zip" for name in parts], dir=ROOT, threads=3)
    report = {}
    for name, split in parts.items():
        report[split] = dict(convert_visdrone_split(ROOT / name, split))
        shutil.rmtree(ROOT / name, ignore_errors=True)
    for z in ROOT.glob("*.zip"):
        z.unlink()
    return report

def make_synthetic_dataset(seed=0):
    """Tiny fake VisDrone-like dataset for the smoke test: coloured rectangles on a noisy background."""
    rng = np.random.default_rng(seed)
    colours = rng.integers(30, 255, size=(NC, 3))
    for split, n in EXPECTED_IMAGES.items():
        (ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            W, H = 640, 384
            img = rng.normal(110, 25, (H, W, 3)).clip(0, 255).astype(np.uint8)
            lines = []
            for _ in range(int(rng.integers(8, 30))):
                c = int(rng.integers(0, NC)); w = int(rng.integers(5, 80)); h = int(rng.integers(5, 80))
                x0 = int(rng.integers(0, W - w)); y0 = int(rng.integers(0, H - h))
                img[y0:y0 + h, x0:x0 + w] = colours[c]
                lines.append(f"{c} {(x0 + w / 2) / W:.6f} {(y0 + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
            Image.fromarray(img).save(ROOT / "images" / split / f"synthetic_{split}_{i:04d}.jpg", quality=92)
            (ROOT / "labels" / split / f"synthetic_{split}_{i:04d}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

UPLOAD_DIR = P["pipe_root"] / "datasets"      # where you may upload the dataset yourself
ZIP_PARTS = {"VisDrone2019-DET-train": "train", "VisDrone2019-DET-val": "val", "VisDrone2019-DET-test-dev": "test"}

def convert_from_zips(zip_dir):
    """Use the three original VisDrone zip files uploaded by the user (no download needed)."""
    import zipfile
    ROOT.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, split in ZIP_PARTS.items():
        log(f"Unpacking {name}.zip ...")
        with zipfile.ZipFile(zip_dir / f"{name}.zip") as z:
            z.extractall(ROOT)
        report[split] = dict(convert_visdrone_split(ROOT / name, split))
        shutil.rmtree(ROOT / name, ignore_errors=True)
    return report

import colab_support
conversion_report = CFG.get("dataset", {}).get("conversion_report", {})
uploaded = UPLOAD_DIR / "VisDrone"
if CFG["mode"] == "smoke":
    if not dataset_ready():
        make_synthetic_dataset()
        log(f"Synthetic smoke-test dataset created at {ROOT}")
else:
    if not dataset_ready():
        colab_support.ensure_local_dataset(P["pipe_root"])          # archive saved in an earlier Colab session
    if dataset_ready():
        log(f"Dataset found at {ROOT}")
    elif uploaded.resolve() != ROOT.resolve() and all((uploaded / "images" / s).is_dir() for s in SPLITS):
        log(f"Copying the uploaded, already converted dataset from {uploaded} (one time; slow from Google Drive) ...")
        for sub in ("images", "labels"):
            shutil.copytree(uploaded / sub, ROOT / sub, dirs_exist_ok=True)
    elif all((UPLOAD_DIR / f"{n}.zip").exists() for n in ZIP_PARTS):
        conversion_report = convert_from_zips(UPLOAD_DIR)
        log(f"Converted the uploaded zip files. Skipped/adjusted annotation lines: {json.dumps(conversion_report)}")
    elif CFG["settings"]["download_dataset"]:
        log("VisDrone not found — downloading (about 2 GB). This can take 10–30 minutes.")
        conversion_report = download_visdrone()
        log(f"Converted. Skipped/adjusted annotation lines: {json.dumps(conversion_report)}")
    else:
        raise FileNotFoundError(f"VisDrone not found. Upload it to {UPLOAD_DIR} (see README) or set DOWNLOAD_DATASET = True.")
if not dataset_ready():
    raise RuntimeError(f"Dataset at {ROOT} is incomplete: expected images/ and labels/ for {SPLITS}.")
if CFG["mode"] == "full" and colab_support.in_colab():
    tar = colab_support.save_archive(ROOT, P["pipe_root"])        # one archive on Drive -> fast restore in later sessions
    log(f"Dataset archive on Drive: {tar} ({tar.stat().st_size / 1e9:.1f} GB)")

# %% [markdown]
# ### Dataset description file
#
# Ultralytics reads the dataset location and class names from a small YAML file. It is written
# with the full folder path, so it works no matter which folder Jupyter is started from.

# %% id=write-data-yaml
data_yaml = P["data_cfg"] / "dataset.yaml"
with open(data_yaml, "w", encoding="utf-8") as f:
    yaml.safe_dump({"path": str(ROOT), "train": "images/train", "val": "images/val", "test": "images/test",
                    "names": {i: n for i, n in enumerate(CLASS_NAMES)}}, f, sort_keys=False)
CFG["paths"]["data_yaml"] = str(data_yaml)
print(data_yaml.read_text(encoding="utf-8"))

# %% [markdown]
# ### Check every image and label
#
# Plain-language meaning of the problem types:
#
# | Problem | Why it matters |
# |---|---|
# | image cannot be opened | Ultralytics silently skips it, so the training set gets smaller |
# | image has no label file | treated as "no objects", which is fine only if it truly has none |
# | label file has no image | harmless, but suggests a conversion error |
# | class outside 0–9 | a *mismatched label*: Ultralytics drops the **whole image** |
# | box outside the image / zero size | invalid; Ultralytics drops the **whole image** |
# | duplicate box lines | Ultralytics removes them, but they indicate a conversion error |

# %% id=audit-dataset
issues, objects, image_rows = [], [], []
for split in SPLITS:
    img_dir, lab_dir = ROOT / "images" / split, ROOT / "labels" / split
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    labels = {p.stem: p for p in lab_dir.glob("*.txt")}
    for stem in sorted(set(labels) - {p.stem for p in images}):
        issues.append({"split": split, "file": labels[stem].name, "line": None, "issue": "label file without image", "content": ""})
    for img in images:
        try:
            with Image.open(img) as im:
                W, H = im.size
                im.verify()
        except Exception as exc:
            issues.append({"split": split, "file": img.name, "line": None, "issue": "image cannot be opened", "content": str(exc)[:80]})
            continue
        image_rows.append({"split": split, "image_id": img.stem, "file": str(img), "img_w": W, "img_h": H})
        lab = labels.get(img.stem)
        if lab is None:
            issues.append({"split": split, "file": img.name, "line": None, "issue": "image has no label file", "content": ""})
            continue
        lines = [l for l in lab.read_text(encoding="utf-8").splitlines() if l.strip()]
        for dup, n in Counter(lines).items():
            if n > 1:
                issues.append({"split": split, "file": lab.name, "line": None, "issue": f"duplicate box line (x{n})", "content": dup})
        for k, line in enumerate(lines, 1):
            v = line.split()
            if len(v) != 5:
                issues.append({"split": split, "file": lab.name, "line": k, "issue": "wrong number of values", "content": line}); continue
            try:
                c = int(float(v[0])); xc, yc, bw, bh = map(float, v[1:])
            except ValueError:
                issues.append({"split": split, "file": lab.name, "line": k, "issue": "not a number", "content": line}); continue
            if not (0 <= c < NC) or float(v[0]) != c:
                issues.append({"split": split, "file": lab.name, "line": k, "issue": f"class outside 0-{NC - 1}", "content": line})
            if bw <= 0 or bh <= 0:
                issues.append({"split": split, "file": lab.name, "line": k, "issue": "zero-size box", "content": line})
            if min(xc - bw / 2, yc - bh / 2) < -1e-6 or max(xc + bw / 2, yc + bh / 2) > 1 + 1e-6:
                issues.append({"split": split, "file": lab.name, "line": k, "issue": "box outside image", "content": line})
            if 0 <= c < NC and bw > 0 and bh > 0:   # only valid boxes enter the statistics
                objects.append((split, img.stem, c, bw * W, bh * H, xc * W, yc * H, W, H))

issues = pd.DataFrame(issues, columns=["split", "file", "line", "issue", "content"])
images_df = pd.DataFrame(image_rows)
obj = pd.DataFrame(objects, columns=["split", "image_id", "cls", "w_px", "h_px", "xc_px", "yc_px", "img_w", "img_h"])
obj["area_px"] = obj.w_px * obj.h_px
obj["sqrt_area_px"] = np.sqrt(obj.area_px)
issues.to_csv(P["tables"] / "dataset_label_issues.csv", index=False)
print(f"{len(images_df)} images, {len(obj)} boxes, {len(issues)} problems found")
issues.groupby(["split", "issue"]).size().rename("count").reset_index() if len(issues) else "No label or image problems found."

# %% [markdown]
# ### Duplicate images and leakage
#
# Each image is fingerprinted (MD5 of its bytes). Identical fingerprints mean identical files. If an
# image appears in **both** training and validation/test, the model is tested on something it has
# already seen. That is called *leakage*, and it inflates the scores.

# %% id=duplicates
def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

images_df["md5"] = [md5(f) for f in images_df.file]
dups = images_df[images_df.duplicated("md5", keep=False)].groupby("md5").agg(
    files=("image_id", lambda s: "; ".join(s)), splits=("split", lambda s: "; ".join(sorted(set(s)))), count=("image_id", "size")).reset_index()
dups["leakage_between_splits"] = dups.splits.str.contains(";")
dups.to_csv(P["tables"] / "dataset_duplicate_images.csv", index=False)
log(f"Duplicate image groups: {len(dups)} (across splits: {int(dups.leakage_between_splits.sum()) if len(dups) else 0})",
    "warning" if len(dups) else "info")
dups if len(dups) else "No duplicate images."

# %% [markdown]
# ### Summary per split and comparison with the manuscript
#
# The manuscript states 6,471 training and 548 validation images. The old validation log reports
# 38,759 objects in those 548 images.

# %% id=split-summary
EXPECTED_OBJECTS = {"val": 38759} if CFG["mode"] == "full" else {}
summary = []
for split in SPLITS:
    s_img, s_obj = images_df[images_df.split == split], obj[obj.split == split]
    s_iss = issues[issues.split == split]
    summary.append({
        "split": split, "images": len(s_img), "expected_images": EXPECTED_IMAGES[split],
        "boxes": len(s_obj), "expected_boxes": EXPECTED_OBJECTS.get(split),
        "images_without_label_file": int((s_iss.issue == "image has no label file").sum()),
        "corrupt_images": int((s_iss.issue == "image cannot be opened").sum()),
        "label_problems": int(len(s_iss)),
        "median_box_size_px": round(float(s_obj.sqrt_area_px.median()), 1) if len(s_obj) else None,
        "share_tiny_lt16px": round(float((s_obj.area_px < 256).mean()), 3) if len(s_obj) else None,
        "share_small_lt32px": round(float((s_obj.area_px < 1024).mean()), 3) if len(s_obj) else None,
    })
summary = pd.DataFrame(summary)
summary["images_match_manuscript"] = summary.images == summary.expected_images
summary.to_csv(P["tables"] / "dataset_split_summary.csv", index=False)
for r in summary.itertuples():
    if not r.images_match_manuscript:
        log(f"{r.split}: {r.images} images, expected {r.expected_images}", "warning")
    if r.expected_boxes and r.boxes != r.expected_boxes:
        log(f"{r.split}: {r.boxes} boxes vs {r.expected_boxes} in the old validation log. Difference comes from "
            "the conversion choices above (e.g. 'others' boxes). It is reported, not hidden.", "warning")
summary

# %% id=class-and-size-tables
counts = obj.groupby(["split", "cls"]).agg(instances=("cls", "size"), images_with_class=("image_id", "nunique")).reset_index()
counts["class_name"] = counts.cls.map(dict(enumerate(CLASS_NAMES)))
counts.to_csv(P["tables"] / "dataset_class_counts.csv", index=False)
obj.drop(columns=["xc_px", "yc_px"]).to_csv(P["tables"] / "dataset_object_sizes.csv.gz", index=False)
counts.pivot(index="class_name", columns="split", values="instances").reindex(CLASS_NAMES)

# %% [markdown]
# ### Optional: repair invalid labels
#
# Leave `FIX_LABELS = False` unless the problem table above lists *class outside 0-9*,
# *zero-size box* or *box outside image*. If you switch it on, the original label files are copied
# to a backup folder first, only the invalid lines are removed, and Ultralytics' label cache is
# deleted so the change takes effect.

# %% id=fix-labels
FIX_LABELS = False
fixable = issues[issues.issue.isin([f"class outside 0-{NC - 1}", "zero-size box", "box outside image"])] if len(issues) else issues
if FIX_LABELS and len(fixable):
    backup = ROOT / f"labels_backup_{datetime.now():%Y%m%d_%H%M%S}"
    shutil.copytree(ROOT / "labels", backup)
    for (split, fname), grp in fixable.groupby(["split", "file"]):
        path = ROOT / "labels" / split / fname
        lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        bad = set(grp.line.dropna().astype(int))
        path.write_text("\n".join(l for k, l in enumerate(lines, 1) if k not in bad) + "\n", encoding="utf-8")
    for cache in (ROOT / "labels").glob("*.cache"):
        cache.unlink()
    log(f"Removed {len(fixable)} invalid label lines. Backup: {backup}", "warning")
elif len(fixable):
    log(f"{len(fixable)} invalid label lines found but not changed (FIX_LABELS = False).", "warning")
else:
    print("Nothing to repair.")

# %% [markdown]
# ### Ground-truth tables for evaluation
#
# Notebook 04 computes its own detailed statistics (confidence intervals, size groups). For that
# it needs every true box in pixel coordinates. They are saved once here.

# %% id=ground-truth
gt_dir = P["eval"] / "ground_truth"
gt_dir.mkdir(parents=True, exist_ok=True)
for split in SPLITS:
    o = obj[obj.split == split]
    gt = pd.DataFrame({"image_id": o.image_id, "cls": o.cls.astype(int),
                       "x1": o.xc_px - o.w_px / 2, "y1": o.yc_px - o.h_px / 2,
                       "x2": o.xc_px + o.w_px / 2, "y2": o.yc_px + o.h_px / 2})
    gt.to_csv(gt_dir / f"gt_{split}.csv.gz", index=False)
    images_df[images_df.split == split][["image_id", "file", "img_w", "img_h"]].to_csv(gt_dir / f"images_{split}.csv", index=False)
CFG["dataset"] = {"root": str(ROOT), "yaml": str(data_yaml), "ground_truth_dir": str(gt_dir),
                  "images": {s: int((images_df.split == s).sum()) for s in SPLITS},
                  "boxes": {s: int((obj.split == s).sum()) for s in SPLITS},
                  "label_problems": int(len(issues)), "duplicate_groups": int(len(dups)),
                  "conversion_report": conversion_report}
save_config()
log(f"Dataset audit saved. Images: {CFG['dataset']['images']}, boxes: {CFG['dataset']['boxes']}")

# %% [markdown]
# ## Preprocessing: what happens to the images (no files are changed)
#
# Images are **not** resized or modified on disk. Ultralytics does all preprocessing on the fly, the
# same way for every model:
#
# - **Letterboxing:** each image is scaled so its longer side is 640 px, and the rest is padded with grey.
# - **Training-only augmentation:** *mosaic* (4 images stitched together), random scaling (±50%),
#   shifting (±10%), left-right flips and colour jitter. Mosaic is switched off for the last 10 epochs
#   (`close_mosaic=10`) so the model also sees normal, unstitched images.
# - **Evaluation:** no augmentation; the image is only letterboxed.
#
# The exact values are in `pipeline_config.json` → `training.hyperparameters` and are identical
# for all models.
#
# ## What to check before moving on
#
# - [ ] Part A: the `issues` column flags the **P2-TRFM run** as "continued from an already-trained model".
# - [ ] Part A: the settings table marks at least `batch` and the starting weights as **differs**.
# - [ ] Split summary: in full mode **6,471 / 548 / 1,610** images, with `images_match_manuscript` True.
# - [ ] Label problems: ideally 0. If not, read the table and decide on `FIX_LABELS`.
# - [ ] Duplicates: "across splits" should be 0.
#
# **Next:** `03_train_models_safe_batch.ipynb` (the long one).
