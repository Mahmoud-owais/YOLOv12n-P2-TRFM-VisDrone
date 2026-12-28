# %% [markdown]
# # 04 · Evaluate the models and export every number
#
# **What this notebook does:** it measures every trained model the same way and saves every
# number the paper needs as CSV and Excel files. No number is typed by hand.
#
# For each model and each data split (validation, and test-dev in full mode) it:
#
# 1. runs Ultralytics' official evaluation on the **best checkpoint** (`best.pt`). The draft mixed
#    last-epoch numbers in the tables with best-checkpoint plots; here everything comes from one place,
# 2. saves every prediction, then recomputes the metrics with an independent implementation and
#    checks that both agree,
# 3. computes **95% confidence intervals** with the bootstrap, and tests whether each improvement is
#    larger than chance,
# 4. measures accuracy separately for **tiny, small, medium and large** objects,
# 5. computes per-class AP, precision–recall and F1 curves, and confusion matrices,
# 6. measures model size (parameters, GFLOPs) and **speed** (milliseconds per image, FPS) on this GPU,
# 7. also re-measures the draft's old model files (`legacy_*`) with this exact procedure, so the
#    old and new numbers can be compared fairly.
#
# > **Plain-language glossary**
# > - *IoU*: overlap between a predicted box and the true box (0 = no overlap, 1 = perfect).
# > - *Precision*: of the boxes the model drew, the share that were correct.
# > - *Recall*: of the real objects, the share the model found.
# > - *mAP@50*: average precision over all classes, counting a box as correct if IoU ≥ 0.5.
# > - *mAP@50:95*: the same, averaged over stricter IoU thresholds 0.50, 0.55, …, 0.95.
# > - *Bootstrap confidence interval*: the evaluation is repeated many times on random resamples of
# >   the test images. The range covering the middle 95% of the results shows how much the score
# >   depends on which images happened to be in the test set. If the interval for an *improvement*
# >   excludes 0, the improvement is unlikely to be luck.
#
# Run time: full mode about 20–40 minutes; smoke mode about 3 minutes.

# %% id=load-config
NOTEBOOK = "04"
import json, os, sys, time, hashlib, logging, warnings
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

CFG_PATH = Path("pipeline_config.json").resolve()
if not CFG_PATH.exists():
    raise FileNotFoundError("pipeline_config.json not found. Run notebooks 00–03 first.")
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
P = {k: Path(v) for k, v in CFG["paths"].items()}
T, E = CFG["training"], CFG["evaluation"]
CLASS_NAMES = CFG["class_names"]
NC = len(CLASS_NAMES)
SPLITS = E["splits"]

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

ultralytics = activate_ultralytics()
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops
sys.path.insert(0, str(P["pipe_root"] / "tools"))
import trfm_variants
trfm_variants.register()   # needed to load the TRFM component-variant models

FLAGS = []   # every problem found is collected here and saved to results_flags.csv
def flag(severity, item, detail, action):
    FLAGS.append({"severity": severity, "item": item, "detail": detail, "action": action})
    getattr(LOG, "warning" if severity != "INFO" else "info")(f"[{NOTEBOOK}] {severity}: {item} — {detail}")
    print(f"{severity}: {item} — {detail}")

EVAL_DIR = P["eval"] / "models"
EVAL_DIR.mkdir(parents=True, exist_ok=True)
print(f"Mode {CFG['mode']} · splits {SPLITS} · bootstrap {E['n_boot']} resamples")

# %% [markdown]
# ## 1 · Which models are evaluated
#
# - **new_\***: all models trained in notebook 03 with the fair recipe (four core models × 3 seeds,
#   three comparison detectors, three TRFM component variants, YOLOv8n-P2 + TRFM). These go in the paper.
# - **legacy_\***: the draft's old model files, re-measured. These only document how the draft's
#   numbers relate to the new ones, and are not for the paper's main tables.

# %% id=model-list
EXP = {e["id"]: e for e in CFG["experiments"]}
RUNS = []
for exp_id in [e["id"] for e in CFG["experiments"]]:
    for seed in EXP[exp_id]["seeds"]:
        d = P["runs"] / f"{exp_id}_seed{seed}"
        best = d / "weights" / "best.pt"
        if not best.exists():
            flag("CRITICAL", f"{EXP[exp_id]['display']} seed {seed}", "not trained yet (no best.pt)",
                 "Run notebook 03 until this model is finished, then re-run this notebook.")
            continue
        finished = (d / "PIPELINE_DONE.json").exists()
        if not finished:
            flag("WARNING", f"{EXP[exp_id]['display']} seed {seed}", "training not finished; evaluating the best checkpoint so far",
                 "Finish training in notebook 03 before using these numbers.")
        RUNS.append({"run_id": f"new_{exp_id}_seed{seed}", "group": "new", "key": exp_id, "display": EXP[exp_id]["display"],
                     "seed": seed, "weights": best, "results_csv": d / "results.csv", "finished": finished})
if E["eval_legacy"]:
    for role, e in CFG["legacy_runs"].items():
        if e.get("found") and e.get("evaluate") and Path(e["best"]).exists():
            RUNS.append({"run_id": role, "group": "legacy", "key": role, "display": e["display"], "seed": None,
                         "weights": Path(e["best"]), "results_csv": Path(e["results"]), "finished": True})
pd.DataFrame([{k: r[k] for k in ["run_id", "group", "display", "finished"]} for r in RUNS])

# %% [markdown]
# ## 2 · Evaluation functions
#
# These functions repeat Ultralytics' own scoring rules step by step: the same 10 IoU thresholds,
# the same matching of predictions to true boxes, the same 101-point AP integration, and the same
# "precision and recall at the confidence with the best F1" rule. They also support the extras
# Ultralytics doesn't provide: bootstrap resampling, object-size groups and per-image counts.
# Section 4 checks that they reproduce Ultralytics' numbers.

# %% id=eval-functions
IOUV = np.array(torch.linspace(0.5, 0.95, 10).tolist())   # exactly Ultralytics' thresholds
N_IOU = len(IOUV)
EPS = 1e-16
X_CONF = np.linspace(0, 1, 1000)
_trapz = getattr(np, "trapezoid", None) or np.trapz

def compute_ap(recall, precision):
    """101-point interpolated AP, identical to ultralytics.utils.metrics.compute_ap."""
    mrec = np.concatenate(([0.0], recall, [recall[-1] if len(recall) else 1.0], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(_trapz(np.interp(x, mrec, mpre), x)), mpre, mrec

def smooth(y, f=0.05):
    nf = round(len(y) * f * 2) // 2 + 1
    p = np.ones(nf // 2)
    return np.convolve(np.concatenate((p * y[0], y, p * y[-1])), np.ones(nf) / nf, mode="valid")

def box_iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-7)

def match_predictions(gt_cls, pred_cls, iou):
    """Ultralytics' greedy matching. Returns, per prediction and IoU threshold, the matched true box (or -1)."""
    matched = np.full((len(pred_cls), N_IOU), -1, dtype=np.int64)
    if len(pred_cls) == 0 or len(gt_cls) == 0:
        return matched
    iou = iou * (gt_cls[:, None] == pred_cls[None, :])
    for j, thr in enumerate(IOUV):
        m = np.array(np.nonzero(iou >= thr)).T
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            matched[m[:, 1], j] = m[:, 0]
    return matched

def build_stats(gt, preds, image_ids):
    """Match all predictions of one model on one split. Arrays are sorted by confidence (high to low)."""
    idx = {im: k for k, im in enumerate(image_ids)}
    gt = gt[gt.image_id.isin(idx)].reset_index(drop=True)
    preds = preds[preds.image_id.isin(idx)].copy()
    preds["_order"] = -preds.conf
    preds = preds.sort_values(["image_id", "_order"], kind="stable").reset_index(drop=True)
    g_img, g_cls = gt.image_id.map(idx).to_numpy(), gt.cls.to_numpy(int)
    g_box = gt[["x1", "y1", "x2", "y2"]].to_numpy(float)
    p_img, p_cls = preds.image_id.map(idx).to_numpy(), preds.cls.to_numpy(int)
    p_box, p_conf = preds[["x1", "y1", "x2", "y2"]].to_numpy(float), preds.conf.to_numpy(float)
    matched = np.full((len(preds), N_IOU), -1, dtype=np.int64)
    g_groups, p_groups = gt.groupby("image_id").indices, preds.groupby("image_id").indices
    for im, pi in p_groups.items():
        gi = g_groups.get(im)
        if gi is None:
            continue
        local = match_predictions(g_cls[gi], p_cls[pi], box_iou(g_box[gi], p_box[pi]))
        matched[pi] = np.where(local >= 0, gi[np.clip(local, 0, None)], -1)
    order = np.argsort(-p_conf, kind="stable")
    gt_counts = np.zeros((len(image_ids), NC))
    np.add.at(gt_counts, (g_img, g_cls), 1)
    area = lambda b: np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    S = {"n_img": len(image_ids), "gt_counts": gt_counts, "g_img": g_img, "g_cls": g_cls, "g_area": area(g_box),
         "p_img": p_img[order], "p_cls": p_cls[order], "p_conf": p_conf[order], "p_matched": matched[order],
         "p_area": area(p_box)[order]}
    S["p_tp"] = S["p_matched"] >= 0
    S["cls_idx"] = {c: np.nonzero(S["p_cls"] == c)[0] for c in range(NC)}
    return S

def detection_metrics(S, w_img=None, curves=False):
    """Precision, recall, AP per class, mAP — optionally weighted per image (used by the bootstrap)."""
    w_img = np.ones(S["n_img"]) if w_img is None else w_img
    n_l = (S["gt_counts"] * w_img[:, None]).sum(0)
    present = np.nonzero(n_l > 0)[0]
    w_pred = w_img[S["p_img"]]
    ap = np.zeros((len(present), N_IOU))
    p_curve, r_curve = np.zeros((len(present), 1000)), np.zeros((len(present), 1000))
    prec_values = np.zeros((len(present), 1000))
    for ci, c in enumerate(present):
        idx = S["cls_idx"][c]
        idx = idx[w_pred[idx] > 0]
        if idx.size == 0:
            continue
        w = w_pred[idx][:, None]
        tp = S["p_tp"][idx].astype(float)
        conf = S["p_conf"][idx]
        tpc, fpc = np.cumsum(tp * w, 0), np.cumsum((1 - tp) * w, 0)
        recall, precision = tpc / (n_l[c] + EPS), tpc / (tpc + fpc)
        r_curve[ci] = np.interp(-X_CONF, -conf, recall[:, 0], left=0)
        p_curve[ci] = np.interp(-X_CONF, -conf, precision[:, 0], left=1)
        for j in range(N_IOU):
            ap[ci, j], mpre, mrec = compute_ap(recall[:, j], precision[:, j])
            if curves and j == 0:
                prec_values[ci] = np.interp(X_CONF, mrec, mpre)
    f1_curve = 2 * p_curve * r_curve / (p_curve + r_curve + EPS)
    i = int(smooth(f1_curve.mean(0), 0.1).argmax()) if len(present) else 0
    out = {"classes": present, "n_l": n_l[present], "ap": ap, "p": p_curve[:, i], "r": r_curve[:, i],
           "mp": float(p_curve[:, i].mean()) if len(present) else 0.0, "mr": float(r_curve[:, i].mean()) if len(present) else 0.0,
           "map50": float(ap[:, 0].mean()) if len(present) else 0.0, "map": float(ap.mean()) if len(present) else 0.0,
           "conf_at_best_f1": float(X_CONF[i]), "best_f1": float(f1_curve.mean(0)[i]) if len(present) else 0.0}
    if curves:
        out.update(p_curve=p_curve, r_curve=r_curve, f1_curve=f1_curve, prec_values=prec_values)
    return out

def bucket_ap(S, lo, hi, w_img=None):
    """COCO-style AP for one object-size group: boxes of other sizes are ignored, not counted as errors."""
    w_img = np.ones(S["n_img"]) if w_img is None else w_img
    g_in = (S["g_area"] >= lo) & (S["g_area"] < hi)
    n_l = np.bincount(S["g_cls"][g_in], weights=w_img[S["g_img"][g_in]], minlength=NC)
    M = S["p_matched"]
    matched = M >= 0
    m_in = np.zeros_like(matched)
    m_in[matched] = g_in[M[matched]]
    p_in = (S["p_area"] >= lo) & (S["p_area"] < hi)
    valid = m_in | (~matched & p_in[:, None])
    w_pred = w_img[S["p_img"]]
    present = np.nonzero(n_l > 0)[0]
    ap = np.zeros((len(present), N_IOU))
    for ci, c in enumerate(present):
        idx = S["cls_idx"][c]
        idx = idx[w_pred[idx] > 0]
        for j in range(N_IOU):
            sel = idx[valid[idx, j]]
            if sel.size == 0:
                continue
            w, tp = w_pred[sel], m_in[sel, j].astype(float)
            tpc, fpc = np.cumsum(tp * w), np.cumsum((1 - tp) * w)
            ap[ci, j] = compute_ap(tpc / (n_l[c] + EPS), tpc / (tpc + fpc))[0]
    return (float(ap[:, 0].mean()) if len(present) else np.nan, float(ap.mean()) if len(present) else np.nan,
            int(round(n_l.sum())))

def confusion_matrix(gt, preds, image_ids, conf=0.25, iou_thres=0.45):
    """Ultralytics' confusion matrix: rows = predicted class (+ background), columns = true class (+ background)."""
    M = np.zeros((NC + 1, NC + 1))
    gt = gt.reset_index(drop=True)
    pr = preds[preds.conf > conf].copy()
    pr["_order"] = -pr.conf
    pr = pr.sort_values(["image_id", "_order"], kind="stable").reset_index(drop=True)
    G, Gc = gt[["x1", "y1", "x2", "y2"]].to_numpy(float), gt.cls.to_numpy(int)
    Pb, Pc = pr[["x1", "y1", "x2", "y2"]].to_numpy(float), pr.cls.to_numpy(int)
    g_groups, p_groups = gt.groupby("image_id").indices, pr.groupby("image_id").indices
    empty = np.array([], dtype=int)
    for im in image_ids:
        gi, pi = g_groups.get(im, empty), p_groups.get(im, empty)
        gc, pc = Gc[gi], Pc[pi]
        if gi.size == 0:
            np.add.at(M, (pc, NC), 1); continue
        if pi.size == 0:
            np.add.at(M, (NC, gc), 1); continue
        iou = box_iou(G[gi], Pb[pi])
        a, b = np.nonzero(iou > iou_thres)
        m = np.zeros((0, 3))
        if a.size:
            m = np.stack([a, b, iou[a, b]], 1)
            if a.size > 1:
                m = m[m[:, 2].argsort()[::-1]]; m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[m[:, 2].argsort()[::-1]]; m = m[np.unique(m[:, 0], return_index=True)[1]]
        m0, m1 = m[:, 0].astype(int), m[:, 1].astype(int)
        for k, c in enumerate(gc):
            hit = m0 == k
            M[(pc[m1[hit][0]] if m.shape[0] and hit.sum() == 1 else NC), c] += 1
        for k, c in enumerate(pc):
            if not (m1 == k).any():
                M[c, NC] += 1
    return M

print("Evaluation functions ready.")

# %% [markdown]
# ## 3 · Run Ultralytics' official evaluation and collect every prediction
#
# Results are cached in `work/eval/models/<model>_<split>/`. Re-running this notebook skips
# models whose weights file hasn't changed, which saves time.

# %% id=official-eval
GT_DIR = Path(CFG["dataset"]["ground_truth_dir"])
GT = {s: pd.read_csv(GT_DIR / f"gt_{s}.csv.gz") for s in SPLITS}
IMAGES = {s: pd.read_csv(GT_DIR / f"images_{s}.csv") for s in SPLITS}
for s in SPLITS:
    GT[s]["image_id"] = GT[s].image_id.astype(str)
    IMAGES[s]["image_id"] = IMAGES[s].image_id.astype(str)

def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def predictions_from_json(path):
    recs = json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else []
    if not recs:
        return pd.DataFrame(columns=["image_id", "cls", "conf", "x1", "y1", "x2", "y2"])
    df = pd.DataFrame(recs)
    df["image_id"] = df["file_name"].map(lambda f: Path(f).stem) if "file_name" in df else df.image_id.astype(str)
    cat = df.category_id.astype(int)
    df["cls"] = cat - 1 if (cat.min() >= 1 and cat.max() <= NC) else cat   # Ultralytics writes class+1 for non-COCO data
    xywh = np.array(df.bbox.tolist(), dtype=float)
    df["x1"], df["y1"] = xywh[:, 0], xywh[:, 1]
    df["x2"], df["y2"] = xywh[:, 0] + xywh[:, 2], xywh[:, 1] + xywh[:, 3]
    df["conf"] = df.score.astype(float)
    return df[["image_id", "cls", "conf", "x1", "y1", "x2", "y2"]]

def predictions_by_predict(model, split):
    rows = []
    files = IMAGES[split].file.tolist()
    for r in model.predict(source=files, stream=True, conf=E["conf"], iou=E["nms_iou"], max_det=E["max_det"],
                           imgsz=T["imgsz"], device=T["device"], verbose=False):
        b = r.boxes
        for (x1, y1, x2, y2), c, k in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()):
            rows.append((Path(r.path).stem, int(k), float(c), x1, y1, x2, y2))
    return pd.DataFrame(rows, columns=["image_id", "cls", "conf", "x1", "y1", "x2", "y2"])

def evaluate_official(run, split):
    out = EVAL_DIR / f"{run['run_id']}_{split}"
    meta_f, pred_f = out / "meta.json", out / "predictions.csv.gz"
    sha = file_sha(run["weights"])
    if meta_f.exists() and pred_f.exists():
        meta = json.loads(meta_f.read_text(encoding="utf-8"))
        if meta.get("weights_sha256") == sha and meta.get("conf") == E["conf"]:
            return meta, pd.read_csv(pred_f, dtype={"image_id": str})
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(run["weights"]))
    m = model.val(data=CFG["paths"]["data_yaml"], split=split, imgsz=T["imgsz"], batch=T["batch_size"], conf=E["conf"],
                  iou=E["nms_iou"], max_det=E["max_det"], device=T["device"], workers=T["workers"], save_json=True,
                  plots=False, project=str(out), name="ultralytics", exist_ok=True, verbose=False)
    rd = m.results_dict
    per_class_idx = [int(i) for i in getattr(m.box, "ap_class_index", [])]
    meta = {
        "run_id": run["run_id"], "split": split, "weights": str(run["weights"]), "weights_sha256": sha, "conf": E["conf"],
        "P": float(rd["metrics/precision(B)"]), "R": float(rd["metrics/recall(B)"]),
        "mAP50": float(rd["metrics/mAP50(B)"]), "mAP50_95": float(rd["metrics/mAP50-95(B)"]),
        "per_class_ap50": dict(zip(per_class_idx, map(float, m.box.ap50))),
        "per_class_ap50_95": dict(zip(per_class_idx, map(float, m.box.ap))),
        "speed_ms": {k: float(v) for k, v in m.speed.items()},
        "evaluated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    save_dir = Path(getattr(m, "save_dir", out / "ultralytics"))
    preds = predictions_from_json(save_dir / "predictions.json")
    meta["prediction_source"] = "ultralytics val predictions.json"
    if preds.empty:
        preds = predictions_by_predict(model, split)
        meta["prediction_source"] = "model.predict (fallback)"
    preds.to_csv(pred_f, index=False)
    meta_f.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta, preds

OFFICIAL, PREDS = {}, {}
for run in RUNS:
    for split in SPLITS:
        t0 = time.time()
        meta, preds = evaluate_official(run, split)
        OFFICIAL[(run["run_id"], split)], PREDS[(run["run_id"], split)] = meta, preds
        print(f"{run['run_id']:32s} {split:5s} mAP50={meta['mAP50']:.4f} mAP50-95={meta['mAP50_95']:.4f} "
              f"({len(preds)} predictions, {time.time() - t0:.0f}s)")

# %% [markdown]
# ## 4 · Recompute the metrics independently and cross-check
#
# If the independent implementation reproduces Ultralytics' numbers, the confidence intervals and
# size groups computed with it can be trusted. Differences of a few thousandths are normal: the saved
# predictions are rounded to 3 decimals. Larger differences are flagged.

# %% id=own-metrics
STATS, OWN = {}, {}
check_rows = []
for run in RUNS:
    for split in SPLITS:
        key = (run["run_id"], split)
        S = build_stats(GT[split], PREDS[key], IMAGES[split].image_id.tolist())
        own = detection_metrics(S, curves=True)
        STATS[key], OWN[key] = S, own
        off = OFFICIAL[key]
        row = {"run_id": run["run_id"], "split": split}
        for name, o, u in [("P", own["mp"], off["P"]), ("R", own["mr"], off["R"]),
                           ("mAP50", own["map50"], off["mAP50"]), ("mAP50_95", own["map"], off["mAP50_95"])]:
            row[f"{name}_ultralytics"], row[f"{name}_independent"], row[f"{name}_diff"] = u, o, o - u
        check_rows.append(row)
crosscheck = pd.DataFrame(check_rows)
crosscheck.to_csv(P["tables"] / "metric_crosscheck.csv", index=False)
worst = crosscheck[[c for c in crosscheck if c.endswith("_diff") and "mAP" in c]].abs().max().max()
if worst > 0.005:
    flag("WARNING", "Independent vs Ultralytics metrics", f"largest mAP difference {worst:.4f}",
         "Confidence intervals are still valid for comparisons, but report Ultralytics' numbers as the main values.")
else:
    log(f"Independent implementation reproduces Ultralytics' mAP to within {worst:.4f}.")
crosscheck.round(4)

# %% [markdown]
# ## 5 · Model size and speed
#
# *Parameters* = number of learned numbers in the model; *GFLOPs* = billions of arithmetic operations
# for one 640×640 image. *Latency* = the time the network itself takes for one image on this GPU,
# measured 200 times after a warm-up. It excludes image loading and box filtering, so it compares the
# network designs fairly. *FPS* = 1000 / latency.

# %% id=complexity-speed
def measure_latency(weights, half):
    dev = torch.device("cpu" if T["device"] == "cpu" else f"cuda:{T['device']}")
    if half and dev.type == "cpu":
        return np.nan, np.nan
    net = YOLO(str(weights)).model.fuse(verbose=False).to(dev).eval()
    net = net.half() if half else net.float()
    x = torch.zeros(1, 3, T["imgsz"], T["imgsz"], device=dev, dtype=torch.half if half else torch.float)
    n_warm, n_iter = (30, 200) if CFG["mode"] == "full" else (5, 20)
    times = []
    with torch.inference_mode():
        for k in range(n_warm + n_iter):
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            net(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            if k >= n_warm:
                times.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(times)), float(np.std(times))

speed_rows = []
for run in RUNS:
    net = YOLO(str(run["weights"])).model
    n_params = sum(p.numel() for p in net.parameters())
    row = {"run_id": run["run_id"], "group": run["group"], "key": run["key"], "display": run["display"],
           "params": n_params, "params_M": round(n_params / 1e6, 3), "gflops_640": round(get_flops(net, T["imgsz"]), 2),
           "layers": sum(1 for m in net.modules() if len(m._modules) == 0)}   # Ultralytics' "layers" count
    for half in (False, True):
        mean, sd = measure_latency(run["weights"], half)
        tag = "fp16" if half else "fp32"
        row[f"latency_ms_{tag}"], row[f"latency_sd_ms_{tag}"] = round(mean, 2), round(sd, 2)
        row[f"fps_{tag}"] = round(1000 / mean, 1) if mean == mean else np.nan
    speed_rows.append(row)
complexity_speed = pd.DataFrame(speed_rows)
complexity_speed["gpu"] = CFG["versions"].get("name", "CPU")
complexity_speed.to_csv(P["tables"] / "complexity_speed.csv", index=False)
complexity_speed[["display", "params_M", "gflops_640", "latency_ms_fp32", "fps_fp32", "latency_ms_fp16", "fps_fp16"]]

# %% [markdown]
# ## 6 · Bootstrap confidence intervals and significance of the improvements
#
# The images of a split are resampled with replacement many times (`n_boot`, 1,000 in full mode).
# Each resample is a "possible test set". **The same resamples are used for every model**, so
# differences between models are paired, which is much more sensitive than comparing two separate
# intervals.
#
# If several seeds were trained, the metrics are averaged over seeds within each resample. The
# seed-to-seed standard deviation is reported separately.

# %% id=bootstrap
COMPARISONS = {
    "new": [("trfm", "baseline", "TRFM alone vs baseline"), ("p2", "baseline", "P2 head alone vs baseline"),
            ("p2_trfm", "baseline", "P2 + TRFM (proposed) vs baseline"), ("p2_trfm", "p2", "TRFM added on top of P2"),
            ("p2_trfm", "trfm", "P2 added on top of TRFM"),
            ("p2_trfm", "yolov8n", "Proposed vs YOLOv8n"), ("p2_trfm", "yolo11n", "Proposed vs YOLO11n"),
            ("p2_trfm", "yolov8n_p2", "Proposed vs YOLOv8n-P2"),
            ("p2_trfm", "p2_trfm_nocontext", "Full TRFM vs without dilated context branch"),
            ("p2_trfm", "p2_trfm_nogate", "Full TRFM vs without spatial gate"),
            ("p2_trfm", "p2_trfm_sumfusion", "Full TRFM vs plain-sum fusion"),
            ("yolov8n_p2_trfm", "yolov8n_p2", "TRFM added to YOLOv8n-P2"),
            ("p2_trfm", "yolov8n_p2_trfm", "Proposed vs YOLOv8n-P2 + TRFM")],
    "legacy": [("legacy_trfm", "legacy_baseline_pretrained", "draft: TRFM vs draft baseline"),
               ("legacy_p2_trfm", "legacy_baseline_pretrained", "draft: P2-TRFM vs draft baseline"),
               ("legacy_trfm", "legacy_baseline_scratch", "draft: TRFM vs from-scratch baseline"),
               ("legacy_p2_trfm", "legacy_baseline_scratch", "draft: P2-TRFM vs from-scratch baseline")],
}
METRIC_NAMES = ["P", "R", "mAP50", "mAP50_95"]

def bootstrap(split, group, n_boot, seed):
    runs = [r for r in RUNS if r["group"] == group]
    if not runs:
        return {}, {}
    rng = np.random.default_rng(seed)
    n_img = STATS[(runs[0]["run_id"], split)]["n_img"]
    overall = {r["run_id"]: np.full((n_boot, 4), np.nan) for r in runs}
    ap50_c = {r["run_id"]: np.full((n_boot, NC), np.nan) for r in runs}
    ap_c = {r["run_id"]: np.full((n_boot, NC), np.nan) for r in runs}
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_img, n_img), minlength=n_img).astype(float)
        for r in runs:
            res = detection_metrics(STATS[(r["run_id"], split)], w)
            overall[r["run_id"]][b] = [res["mp"], res["mr"], res["map50"], res["map"]]
            ap50_c[r["run_id"]][b, res["classes"]] = res["ap"][:, 0]
            ap_c[r["run_id"]][b, res["classes"]] = res["ap"].mean(1)
    keys = sorted({r["key"] for r in runs}, key=[r["key"] for r in runs].index)
    agg = {}
    for k in keys:
        ids = [r["run_id"] for r in runs if r["key"] == k]
        agg[k] = {"overall": np.mean([overall[i] for i in ids], 0), "ap50": np.nanmean([ap50_c[i] for i in ids], 0),
                  "ap": np.nanmean([ap_c[i] for i in ids], 0)}
    return agg, {r["run_id"]: overall[r["run_id"]] for r in runs}

def ci(a):
    lo, hi = np.nanpercentile(a, [2.5, 97.5], axis=0)
    return lo, hi

BOOT = {}
t0 = time.time()
for split in SPLITS:
    for group in ("new", "legacy"):
        BOOT[(split, group)] = bootstrap(split, group, E["n_boot"], E["boot_seed"])[0]
log(f"Bootstrap done ({E['n_boot']} resamples) in {time.time() - t0:.0f}s")

# %% [markdown]
# ## 7 · Main results table (`main_results_<split>.csv`)
#
# Main values = Ultralytics' official evaluation of `best.pt` (mean over seeds). The `_ci_low` /
# `_ci_high` columns hold the 95% bootstrap interval. All values are fractions: multiply by 100 for %.

# %% id=main-results
def epochs_info(run):
    f = Path(run["results_csv"])
    if not f.exists():
        return {}
    r = pd.read_csv(f); r.columns = [c.strip() for c in r.columns]
    best = r["metrics/mAP50-95(B)"].idxmax()
    return {"epochs_trained": len(r), "best_epoch": int(r.loc[best, "epoch"])}

MAIN = {}
for split in SPLITS:
    rows = []
    for group in ("new", "legacy"):
        agg = BOOT[(split, group)]
        for key in agg:
            runs = [r for r in RUNS if r["group"] == group and r["key"] == key]
            ids = [r["run_id"] for r in runs]
            row = {"group": group, "key": key, "display": runs[0]["display"], "n_seeds": len(runs),
                   "finished": all(r["finished"] for r in runs), "run_ids": ";".join(ids)}
            lo, hi = ci(agg[key]["overall"])
            for k, name in enumerate(METRIC_NAMES):
                vals = [OFFICIAL[(i, split)][name] for i in ids]
                row[name] = float(np.mean(vals))
                row[f"{name}_independent"] = float(np.mean([[OWN[(i, split)][m] for m in ("mp", "mr", "map50", "map")][k] for i in ids]))
                row[f"{name}_ci_low"], row[f"{name}_ci_high"] = float(lo[k]), float(hi[k])
                row[f"{name}_seed_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
            row["best_f1"] = float(np.mean([OWN[(i, split)]["best_f1"] for i in ids]))
            row["conf_at_best_f1"] = float(np.mean([OWN[(i, split)]["conf_at_best_f1"] for i in ids]))
            cs = complexity_speed[complexity_speed.run_id.isin(ids)]
            for c in ["params_M", "gflops_640", "latency_ms_fp32", "fps_fp32", "latency_ms_fp16", "fps_fp16"]:
                row[c] = float(cs[c].mean())
            info = [epochs_info(r) for r in runs]
            row["epochs_trained"] = ";".join(str(i.get("epochs_trained", "")) for i in info)
            row["best_epoch"] = ";".join(str(i.get("best_epoch", "")) for i in info)
            rows.append(row)
    MAIN[split] = pd.DataFrame(rows)
    MAIN[split].to_csv(P["tables"] / f"main_results_{split}.csv", index=False)

def pct_table(df):
    show = df[["group", "display"]].copy()
    for m in METRIC_NAMES:
        show[m] = [f"{100 * v:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]" for v, lo, hi in zip(df[m], df[f"{m}_ci_low"], df[f"{m}_ci_high"])]
    show["GFLOPs"], show["FPS (fp32)"] = df.gflops_640.round(1), df.fps_fp32.round(0)
    return show

print(f"Validation split — % with 95% CI")
pct_table(MAIN[SPLITS[0]])

# %% [markdown]
# ## 8 · Paired differences (`paired_differences_<split>.csv`)
#
# For each comparison: the difference in score, its 95% interval and a two-sided bootstrap p-value.
# **`significant` = the interval excludes 0.** Only those improvements should be called
# "improvements" in the paper.

# %% id=paired
PAIRED = {}
for split in SPLITS:
    rows = []
    for group, comps in COMPARISONS.items():
        agg = BOOT[(split, group)]
        main = MAIN[split].set_index("key")
        for a, b, label in comps:
            if a not in agg or b not in agg:
                if group == "new":
                    flag("CRITICAL", f"Comparison '{label}' ({split})", "a model is missing", "Train the missing model in notebook 03.")
                continue
            d = agg[a]["overall"] - agg[b]["overall"]
            lo, hi = ci(d)
            for k, m in enumerate(METRIC_NAMES):
                diff = float(main.loc[a, m] - main.loc[b, m])
                p = float(min(1.0, 2 * min(np.mean(d[:, k] <= 0), np.mean(d[:, k] >= 0))))
                rows.append({"group": group, "family": ("plugin" if "plugin" in (EXP[a]["group"], EXP[b]["group"]) else EXP[b]["group"]) if b in EXP else "legacy", "comparison": label, "model_a": a, "model_b": b, "metric": m,
                             "a": float(main.loc[a, m]), "b": float(main.loc[b, m]), "diff": diff,
                             "relative_pct": 100 * diff / main.loc[b, m] if main.loc[b, m] else np.nan,
                             "ci_low": float(lo[k]), "ci_high": float(hi[k]), "p_value": p,
                             "significant": bool(lo[k] > 0 or hi[k] < 0)})
    PAIRED[split] = pd.DataFrame(rows)
    PAIRED[split].to_csv(P["tables"] / f"paired_differences_{split}.csv", index=False)
view = PAIRED[SPLITS[0]]
view = view[view.metric.isin(["mAP50", "mAP50_95"])].copy()
view["diff (points)"] = (100 * view["diff"]).round(2)
view["95% CI (points)"] = [f"[{100 * l:.2f}, {100 * h:.2f}]" for l, h in zip(view.ci_low, view.ci_high)]
view[["group", "comparison", "metric", "diff (points)", "95% CI (points)", "p_value", "significant"]]

# %% [markdown]
# ## 9 · Accuracy by object size (`size_ap_<split>.csv`)
#
# The paper is about *tiny* objects, so this is the key evidence. Objects are grouped by box area
# in the original image (COCO convention): tiny < 16×16 px, small < 32×32 px (includes tiny),
# medium 32–96 px, large ≥ 96×96 px. Confidence intervals use `n_boot_size` resamples and are
# computed for the new models only.

# %% id=size-ap
warnings.filterwarnings("ignore", message="All-NaN slice encountered")   # a size group with no objects is reported as empty
SIZE = {}
t0 = time.time()
for split in SPLITS:
    rows = []
    for group in ("new", "legacy"):
        runs = [r for r in RUNS if r["group"] == group]
        keys = sorted({r["key"] for r in runs}, key=[r["key"] for r in runs].index)
        n_boot = E["n_boot_size"] if group == "new" else 0
        rng = np.random.default_rng(E["boot_seed"] + 1)
        if not runs:
            continue
        n_img = STATS[(runs[0]["run_id"], split)]["n_img"]
        samples = [np.bincount(rng.integers(0, n_img, n_img), minlength=n_img).astype(float) for _ in range(n_boot)]
        for bucket, (lo_a, hi_a) in E["size_buckets"].items():
            for key in keys:
                ids = [r["run_id"] for r in runs if r["key"] == key]
                point = np.mean([bucket_ap(STATS[(i, split)], lo_a, hi_a)[:2] for i in ids], 0)
                n_gt = bucket_ap(STATS[(ids[0], split)], lo_a, hi_a)[2]
                row = {"group": group, "key": key, "display": runs[[r["run_id"] for r in runs].index(ids[0])]["display"],
                       "bucket": bucket, "area_min_px": lo_a, "area_max_px": hi_a, "n_gt": n_gt,
                       "ap50": point[0], "ap50_95": point[1]}
                if n_boot:
                    boot = np.array([np.mean([bucket_ap(STATS[(i, split)], lo_a, hi_a, w)[:2] for i in ids], 0) for w in samples])
                    (row["ap50_ci_low"], row["ap50_95_ci_low"]), (row["ap50_ci_high"], row["ap50_95_ci_high"]) = ci(boot)
                rows.append(row)
    SIZE[split] = pd.DataFrame(rows)
    SIZE[split].to_csv(P["tables"] / f"size_ap_{split}.csv", index=False)
log(f"Size-group AP done in {time.time() - t0:.0f}s")
s = SIZE[SPLITS[0]]
s[s.group == "new"].pivot(index="display", columns="bucket", values="ap50_95").mul(100).round(1)

# %% [markdown]
# ## 10 · Per-class AP, curves, confusion matrices, per-image counts
#
# These tables are the source data for the charts in notebook 05. Notebook 05 draws nothing that
# isn't in these files.

# %% id=per-class-curves
grid = np.linspace(0, 999, 201).astype(int)   # 201 points per curve is plenty for plotting
for split in SPLITS:
    pc_rows, pr_rows, f1_rows, cm_rows, img_rows = [], [], [], [], []
    for group in ("new", "legacy"):
        agg = BOOT[(split, group)]
        for key in agg:
            runs = [r for r in RUNS if r["group"] == group and r["key"] == key]
            lo50, hi50 = ci(agg[key]["ap50"])
            lo, hi = ci(agg[key]["ap"])
            for c in range(NC):
                vals50 = [OWN[(r["run_id"], split)]["ap"][list(OWN[(r["run_id"], split)]["classes"]).index(c), 0]
                          for r in runs if c in OWN[(r["run_id"], split)]["classes"]]
                vals = [OWN[(r["run_id"], split)]["ap"][list(OWN[(r["run_id"], split)]["classes"]).index(c)].mean()
                        for r in runs if c in OWN[(r["run_id"], split)]["classes"]]
                off50 = [OFFICIAL[(r["run_id"], split)]["per_class_ap50"].get(str(c), OFFICIAL[(r["run_id"], split)]["per_class_ap50"].get(c)) for r in runs]
                off = [OFFICIAL[(r["run_id"], split)]["per_class_ap50_95"].get(str(c), OFFICIAL[(r["run_id"], split)]["per_class_ap50_95"].get(c)) for r in runs]
                pc_rows.append({"group": group, "key": key, "display": runs[0]["display"], "class_id": c, "class_name": CLASS_NAMES[c],
                                "n_gt": int(STATS[(runs[0]["run_id"], split)]["gt_counts"][:, c].sum()),
                                "ap50": np.mean(vals50) if vals50 else np.nan, "ap50_ci_low": lo50[c], "ap50_ci_high": hi50[c],
                                "ap50_95": np.mean(vals) if vals else np.nan, "ap50_95_ci_low": lo[c], "ap50_95_ci_high": hi[c],
                                "ultralytics_ap50": np.mean([v for v in off50 if v is not None]) if any(v is not None for v in off50) else np.nan,
                                "ultralytics_ap50_95": np.mean([v for v in off if v is not None]) if any(v is not None for v in off) else np.nan})
            for r in runs:
                own = OWN[(r["run_id"], split)]
                for ci_, c in enumerate(own["classes"]):
                    for x, y in zip(X_CONF[grid], own["prec_values"][ci_][grid]):
                        pr_rows.append((group, key, r["run_id"], CLASS_NAMES[c], x, y))
                f1m, f1s = own["f1_curve"].mean(0), smooth(own["f1_curve"].mean(0), 0.1)
                pm, rm = own["p_curve"].mean(0), own["r_curve"].mean(0)
                for k in range(len(X_CONF)):
                    f1_rows.append((group, key, r["run_id"], X_CONF[k], f1m[k], f1s[k], pm[k], rm[k]))
                M = confusion_matrix(GT[split], PREDS[(r["run_id"], split)], IMAGES[split].image_id.tolist(), E["cm_conf"], E["cm_iou"])
                labels = CLASS_NAMES + ["background"]
                col_sum = M.sum(0)
                for i_p, lp in enumerate(labels):
                    for i_t, lt in enumerate(labels):
                        cm_rows.append((group, key, r["run_id"], lt, lp, M[i_p, i_t], M[i_p, i_t] / col_sum[i_t] if col_sum[i_t] else np.nan))
                S = STATS[(r["run_id"], split)]
                keep = S["p_conf"] >= E["cm_conf"]
                tp = np.bincount(S["p_img"][keep], weights=S["p_tp"][keep, 0].astype(float), minlength=S["n_img"])
                n_pred = np.bincount(S["p_img"][keep], minlength=S["n_img"])
                for k, im in enumerate(IMAGES[split].image_id):
                    img_rows.append((r["run_id"], group, key, im, int(S["gt_counts"][k].sum()), int(tp[k]), int(n_pred[k] - tp[k])))
    pd.DataFrame(pc_rows).to_csv(P["tables"] / f"per_class_ap_{split}.csv", index=False)
    pd.DataFrame(pr_rows, columns=["group", "key", "run_id", "class_name", "recall", "precision"]).to_csv(P["tables"] / f"pr_curves_{split}.csv.gz", index=False)
    pd.DataFrame(f1_rows, columns=["group", "key", "run_id", "confidence", "mean_f1", "mean_f1_smoothed", "mean_precision", "mean_recall"]).to_csv(P["tables"] / f"f1_curves_{split}.csv.gz", index=False)
    pd.DataFrame(cm_rows, columns=["group", "key", "run_id", "true_class", "predicted_class", "count", "fraction_of_true"]).to_csv(P["tables"] / f"confusion_long_{split}.csv", index=False)
    pd.DataFrame(img_rows, columns=["run_id", "group", "key", "image_id", "n_gt", "tp_iou50_conf025", "fp_conf025"]).to_csv(P["tables"] / f"per_image_{split}.csv.gz", index=False)
for run in RUNS:   # predictions are needed for the qualitative figure
    for split in SPLITS:
        PREDS[(run["run_id"], split)].to_csv(P["eval"] / f"predictions_{run['run_id']}_{split}.csv.gz", index=False)
log("Per-class AP, PR/F1 curves, confusion matrices and per-image counts saved.")
pd.read_csv(P["tables"] / f"per_class_ap_{SPLITS[0]}.csv").query("group == 'new'").pivot(index="class_name", columns="display", values="ap50").mul(100).round(1)

# %% [markdown]
# ## 11 · Training curves of the new runs (`training_curves_long.csv`)

# %% id=training-curves
rows = []
for run in [r for r in RUNS if r["group"] == "new"]:
    r = pd.read_csv(run["results_csv"]); r.columns = [c.strip() for c in r.columns]
    long = r.melt(id_vars="epoch", var_name="metric", value_name="value")
    long.insert(0, "key", run["key"]); long.insert(1, "run_id", run["run_id"]); long.insert(2, "seed", run["seed"])
    rows.append(long)
if rows:
    pd.concat(rows).to_csv(P["tables"] / "training_curves_long.csv", index=False)
    print("Saved training_curves_long.csv")
else:
    flag("CRITICAL", "Training curves", "no new runs found", "Run notebook 03.")

# %% [markdown]
# ## 12 · Flags and the Excel workbook
#
# `results_flags.csv` collects every problem found: missing or unfinished models, disagreement
# between implementations, single-seed results, and how far the draft's numbers move under the
# fair evaluation.

# %% id=flags-and-excel
if len(T["seeds"]) < 2:
    flag("INFO", "Seeds", "one training run per model", "Error bars show test-set uncertainty only, not run-to-run variation. "
         "Say so in the paper, or add seeds 1 and 2 in notebook 00 if time allows.")
main_val = MAIN[SPLITS[0]].set_index("key")
DRAFT_TABLE = {"legacy_baseline_pretrained": 0.30072, "legacy_trfm": 0.29212, "legacy_p2_trfm": 0.34386}   # draft Table III, mAP@50
for key, draft_value in DRAFT_TABLE.items():
    if key in main_val.index:
        new_value = main_val.loc[key, "mAP50"]
        flag("INFO", f"Draft model {key}", f"draft table mAP@50 {draft_value:.4f} (last epoch, training-time validation) "
             f"vs {new_value:.4f} re-measured on best.pt", "Use only the new runs' numbers in the paper.")
for key, row in main_val.iterrows():
    if row.group == "new" and not row.finished:
        flag("WARNING", row.display, "training unfinished", "Finish training before final numbers.")
# Was each draft model the same network as the design it claims to be? Compare its size with the archive's definition.
designed = pd.read_csv(P["tables"] / "model_complexity.csv").query("classes == 10").set_index("exp")
for role, e in CFG["legacy_runs"].items():
    row = complexity_speed[complexity_speed.run_id == role]
    if row.empty or e["exp"] not in designed.index:
        continue
    got, expect = row.iloc[0].params, designed.loc[e["exp"], "params"]
    if abs(got - expect) / expect > 0.002:
        flag("WARNING", f"Draft model {role}", f"{got / 1e6:.3f} M parameters, but the archive's {EXP[e['exp']]['yaml_name']} "
             f"defines {expect / 1e6:.3f} M: it is a different network",
             "The draft compared different backbones. The new runs build every model from the same definitions.")
flags = pd.DataFrame(FLAGS, columns=["severity", "item", "detail", "action"])
flags.to_csv(P["tables"] / "results_flags.csv", index=False)

with pd.ExcelWriter(P["tables"] / "results_all.xlsx") as xl:
    for split in SPLITS:
        MAIN[split].to_excel(xl, sheet_name=f"main_{split}", index=False)
        PAIRED[split].to_excel(xl, sheet_name=f"paired_{split}", index=False)
        SIZE[split].to_excel(xl, sheet_name=f"size_{split}", index=False)
        pd.read_csv(P["tables"] / f"per_class_ap_{split}.csv").to_excel(xl, sheet_name=f"per_class_{split}", index=False)
    complexity_speed.to_excel(xl, sheet_name="complexity_speed", index=False)
    crosscheck.to_excel(xl, sheet_name="crosscheck", index=False)
    flags.to_excel(xl, sheet_name="flags", index=False)
log(f"Saved results_all.xlsx and results_flags.csv ({len(flags)} flags)")
flags

# %% [markdown]
# ## What to check before moving on
#
# - [ ] Section 4: differences between the independent and Ultralytics metrics are below ~0.005.
# - [ ] Section 7: all eleven **new** models are present and `finished` is True (core models: `n_seeds` = 3).
# - [ ] Section 8: read the `significant` column. It tells you which claims the paper may make
#   (for example, whether TRFM adds anything on top of P2).
# - [ ] Section 9: does the proposed model gain most on **tiny** and **small** objects? That is the
#   paper's central claim.
# - [ ] Section 12: no `CRITICAL` flags remain (in smoke mode some are expected).
#
# **Next:** `05_fix_and_export_charts.ipynb`.
