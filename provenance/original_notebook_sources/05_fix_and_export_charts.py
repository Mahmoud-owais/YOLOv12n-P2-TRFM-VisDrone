# %% [markdown]
# # 05 · Regenerate every chart from the data
#
# **What this notebook does:** it redraws every chart from the CSV files written by notebooks 02 and
# 04. **No image from the draft manuscript is reused.** Every chart follows one set of rules:
#
# | Rule | How it's enforced |
# |---|---|
# | Clear axis labels with units | every axis gets a label; percentages say "(%)", sizes say "(pixels)" |
# | Readable text | IEEE column widths (3.5 in single, 7.16 in double); no text smaller than 7 pt |
# | No clipped or overlapping labels | `bbox_inches="tight"` and an automatic overlap check |
# | Colour-blind-safe and consistent | Okabe–Ito palette; each model always has the same colour, marker and hatch |
# | Legends only where needed | single-series charts have no legend; small multiples share one legend |
# | Error bars where appropriate | 95% bootstrap confidence intervals from notebook 04 |
# | Print quality | 300 dpi PNG **and** vector PDF with embedded fonts (accepted by IEEE PDF eXpress) |
#
# Each saved chart is automatically checked by `lint_figure` (font sizes, axis labels, overlapping
# text, needless legends, resolution). The result goes into `figure_manifest.csv`, which records for
# every figure: its source data files (with fingerprints), the notebook cell that drew it, and where
# it belongs in the manuscript.
#
# Run time: about 1–2 minutes.

# %% id=load-config
NOTEBOOK = "05"
import json, os, sys, hashlib, logging, traceback, zipfile
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import Bbox
from PIL import Image

CFG_PATH = Path("pipeline_config.json").resolve()
if not CFG_PATH.exists():
    raise FileNotFoundError("pipeline_config.json not found. Run notebooks 00–04 first.")
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
P = {k: Path(v) for k, v in CFG["paths"].items()}
E = CFG["evaluation"]
CLASS_NAMES = CFG["class_names"]
FIG_DIR = P["figures"]
FIG_DIR.mkdir(parents=True, exist_ok=True)

LOG = logging.getLogger("pipeline")
if not LOG.handlers:
    LOG.setLevel(logging.INFO)
    _fh = logging.FileHandler(P["logs"] / "pipeline.log", encoding="utf-8")
    _fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    LOG.addHandler(_fh)

def log(msg, level="info"):
    getattr(LOG, level)(f"[{NOTEBOOK}] {msg}")
    print(("WARNING: " if level == "warning" else "") + msg)

print("Mode:", CFG["mode"], "· figures go to", FIG_DIR)

# %% [markdown]
# ## 1 · One style for all figures
#
# - **Palette:** Okabe–Ito, designed to stay distinguishable for the common forms of colour blindness.
# - **Second cue:** every model also has its own marker, line style and bar hatch, so the charts
#   still work in black-and-white print.

# %% id=style
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#7A7A7A"}
MODEL_STYLE = {   # same look in every chart
    "baseline": dict(color=OI["grey"], marker="o", ls="-", hatch=""),
    "trfm": dict(color=OI["orange"], marker="s", ls="--", hatch="///"),
    "p2": dict(color=OI["sky"], marker="^", ls="-.", hatch="..."),
    "p2_trfm": dict(color=OI["vermillion"], marker="D", ls="-", hatch="xxx"),
    "legacy_baseline_pretrained": dict(color=OI["grey"], marker="o", ls="-", hatch=""),
    "legacy_baseline_scratch": dict(color=OI["black"], marker="v", ls=":", hatch=""),
    "legacy_trfm": dict(color=OI["orange"], marker="s", ls="--", hatch="///"),
    "legacy_p2_trfm": dict(color=OI["vermillion"], marker="D", ls="-", hatch="xxx"),
    "yolov8n": dict(color=OI["blue"], marker="v", ls=":", hatch="\\\\"),
    "yolo11n": dict(color=OI["green"], marker="P", ls="--", hatch="--"),
    "yolov8n_p2": dict(color=OI["purple"], marker="X", ls="-.", hatch="++"),
    "p2_trfm_nocontext": dict(color=OI["blue"], marker="v", ls=":", hatch=""),
    "p2_trfm_nogate": dict(color=OI["green"], marker="P", ls="--", hatch=""),
    "p2_trfm_sumfusion": dict(color=OI["purple"], marker="X", ls="-.", hatch=""),
    "yolov8n_p2_trfm": dict(color=OI["black"], marker="*", ls="-", hatch="oo"),
}
DISPLAY = {e["id"]: e["display"] for e in CFG["experiments"]}
DISPLAY.update({k: v["display"] for k, v in CFG.get("legacy_runs", {}).items()})
LEGEND_NAME = {**DISPLAY, "p2_trfm": "YOLOv12n-P2-TRFM (proposed)"}
NEW_ORDER = [e["id"] for e in CFG["experiments"] if e.get("group", "core") == "core"]       # the four core models
COMPARE_ORDER = NEW_ORDER + [e["id"] for e in CFG["experiments"] if e.get("group") in ("comparison", "plugin")]
SINGLE, DOUBLE = 3.5, 7.16          # IEEE column widths in inches
MIN_FONT_PT = 7.0

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False, "figure.titlesize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#DDDDDD",
    "grid.linewidth": 0.5, "axes.axisbelow": True, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    "errorbar.capsize": 2, "hatch.linewidth": 0.5, "figure.dpi": 110, "savefig.dpi": 300,
    "pdf.fonttype": 42, "ps.fonttype": 42,     # embed TrueType fonts (no Type 3 fonts in the PDF)
    "axes.prop_cycle": mpl.cycler(color=[OI[k] for k in ("blue", "orange", "green", "vermillion", "sky", "purple", "yellow", "black")]),
})
print("Font in use:", mpl.font_manager.FontProperties(family=plt.rcParams["font.sans-serif"]).get_name())

# %% [markdown]
# ## 2 · Saving, automatic checks and the manifest

# %% id=save-and-lint
MANIFEST = []

def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]

def rel(path):
    path = Path(path)
    try:
        return str(path.relative_to(P["pipe_root"]))
    except ValueError:
        return str(path)

def drawn_tick_labels(ax, axis):
    """Tick labels that are actually drawn: visible axes, inside the visible range, with text."""
    if not (ax.get_visible() and ax.axison):
        return []
    lo, hi = sorted(axis.get_view_interval())
    eps = 1e-9 * max(abs(hi - lo), 1e-12)
    return [t.label1 for t in axis.get_major_ticks() + axis.get_minor_ticks()
            if t.get_visible() and t.label1.get_visible() and t.label1.get_text().strip() and lo - eps <= t.get_loc() <= hi + eps]

def lint_figure(fig, kind="chart"):
    """Automatic checks: font size, axis labels, overlapping tick labels/text, needless legends."""
    notes = []
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    tick_ids = {id(lbl) for ax in fig.axes for axis in (ax.xaxis, ax.yaxis)
                for t in axis.get_major_ticks() + axis.get_minor_ticks() for lbl in (t.label1, t.label2)}
    ticks = [lbl for ax in fig.axes for axis in (ax.xaxis, ax.yaxis) for lbl in drawn_tick_labels(ax, axis)]
    texts = ticks + [t for t in fig.findobj(mpl.text.Text) if id(t) not in tick_ids and t.get_visible() and t.get_text().strip()]
    small = sorted({round(t.get_fontsize(), 1) for t in texts if t.get_fontsize() < MIN_FONT_PT - 1e-6})
    if small:
        notes.append(f"text smaller than {MIN_FONT_PT:g} pt: {small}")
    sup_x = getattr(fig, "_supxlabel", None)
    sup_y = getattr(fig, "_supylabel", None)
    for ax in fig.axes:
        if not ax.get_visible() or not ax.axison:
            continue
        if ax.get_label() == "<colorbar>":
            if not (ax.get_ylabel().strip() or ax.get_xlabel().strip()):
                notes.append("colour bar without a label")
            continue
        if kind == "image":
            continue
        xt, yt = drawn_tick_labels(ax, ax.xaxis), drawn_tick_labels(ax, ax.yaxis)
        name = ax.get_title(loc="left") or ax.get_title() or "panel"
        if xt and not (ax.get_xlabel().strip() or (sup_x is not None and sup_x.get_text().strip())):
            notes.append(f"x axis without label ({name})")
        if yt and not (ax.get_ylabel().strip() or (sup_y is not None and sup_y.get_text().strip())):
            notes.append(f"y axis without label ({name})")
        for ticks in (xt, yt):
            if any(t.get_rotation() % 90 for t in ticks):
                continue   # slanted labels: their bounding boxes overlap even when the text does not
            boxes = [t.get_window_extent(rend) for t in ticks]
            if any(a.overlaps(b) for a, b in zip(boxes, boxes[1:])):
                notes.append(f"overlapping tick labels ({name})")
        lg = ax.get_legend()
        if lg is not None and len(getattr(lg, "legend_handles", getattr(lg, "legendHandles", []))) < 2:
            notes.append(f"legend with a single entry ({name})")
    for lg in fig.legends:
        if len(getattr(lg, "legend_handles", getattr(lg, "legendHandles", []))) < 2:
            notes.append("figure legend with a single entry")
    flat = [t for t in texts if t.get_rotation() % 90 == 0]
    boxes = [t.get_window_extent(rend) for t in flat]
    pairs = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            inter = Bbox.intersection(boxes[i], boxes[j])
            if inter is not None and inter.width > 0 and inter.height > 0:
                smaller = min(boxes[i].width * boxes[i].height, boxes[j].width * boxes[j].height)
                if smaller > 0 and inter.width * inter.height > 0.03 * smaller:
                    pairs.append(f"'{flat[i].get_text()[:25]}' / '{flat[j].get_text()[:25]}'")
    if pairs:
        notes.append(f"{len(pairs)} overlapping text pair(s): " + ", ".join(pairs[:3]))
    return ("PASS" if not notes else "WARN"), "; ".join(notes)

def save_figure(fig, fig_id, *, title, sources, cell, manuscript_ref, replaces, status, caption, kind="chart"):
    lint_status, lint_notes = lint_figure(fig, kind)
    png, pdf = FIG_DIR / f"{fig_id}.png", FIG_DIR / f"{fig_id}.pdf"
    for path in (png, pdf):
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    with Image.open(png) as im:
        dpi = round(float(im.info.get("dpi", (0, 0))[0]))
        w_px, h_px = im.size
    if abs(dpi - 300) > 1:
        lint_status, lint_notes = "WARN", (lint_notes + "; " if lint_notes else "") + f"PNG saved at {dpi} dpi"
    sources = [Path(s) for s in sources]
    MANIFEST.append({
        "figure_id": fig_id, "title": title, "status": status, "manuscript_reference": manuscript_ref,
        "replaces_draft_item": replaces, "png_file": rel(png),
        "pdf_file": rel(pdf), "width_in": round(w_px / 300, 2), "height_in": round(h_px / 300, 2),
        "dpi": dpi, "source_data": "; ".join(rel(s) for s in sources),
        "source_data_sha256": "; ".join(file_sha(s) for s in sources),
        "generating_notebook": "05_fix_and_export_charts.ipynb", "generating_cell": cell,
        "lint_status": lint_status, "lint_notes": lint_notes, "suggested_caption": caption,
        "mode": CFG["mode"], "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    print(f"[{lint_status}] {fig_id}  ({w_px / 300:.2f} × {h_px / 300:.2f} in)  {lint_notes}")
    plt.show()
    plt.close(fig)

def top_legend(fig, handles, labels=None, ncol=1):
    """One shared legend placed directly above the highest panel (no gap, no overlap with titles)."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    top = max(ax.get_tightbbox(rend).transformed(fig.transFigure.inverted()).y1 for ax in fig.axes if ax.get_visible())
    kw = dict(loc="lower center", bbox_to_anchor=(0.5, top + 0.005), ncol=ncol)
    return fig.legend(handles, labels, **kw) if labels is not None else fig.legend(handles=handles, **kw)

def table(name):
    path = P["tables"] / name
    if not path.exists():
        raise FileNotFoundError(f"{name} is missing — run notebook 04 (or 02) first.")
    return path, pd.read_csv(path, dtype={"image_id": str})

def run_figure(fn):
    """Draw one figure; if its data is missing, record that instead of stopping the notebook."""
    try:
        fn()
    except Exception as exc:
        plt.close("all")
        log(f"{fn.__name__} not drawn: {exc}", "warning")
        MANIFEST.append({"figure_id": fn.__name__.replace("draw_", ""), "status": "FAILED", "lint_notes": str(exc),
                         "generating_notebook": "05_fix_and_export_charts.ipynb"})

def present_keys(df, group="new"):
    keys = df[df.group == group].key.unique().tolist()
    return [k for k in NEW_ORDER if k in keys] if group == "new" else keys

def first_run(df, key):
    runs = df[df.key == key].run_id.unique()
    return sorted(runs)[0] if len(runs) else None

def pct_err(row, m):
    v = 100 * row[m]
    return v, [[v - 100 * row[f"{m}_ci_low"]], [100 * row[f"{m}_ci_high"] - v]]

SPLIT_NAME = {"val": "validation", "test": "test-dev"}
FIG_SPLIT = "val"

# %% [markdown]
# ## 3 · Dataset statistics (new figure)
#
# Shows how many objects each class has and how small they are. This supports the paper's motivation
# with the dataset's own numbers.

# %% id=fig-dataset
def draw_dataset():
    p_counts, counts = table("dataset_class_counts.csv")
    p_sizes, sizes = table("dataset_object_sizes.csv.gz")
    tr = counts[counts.split == "train"].set_index("class_name").reindex(CLASS_NAMES).fillna(0)
    s = sizes[sizes.split == "train"].sqrt_area_px.to_numpy()
    fig, (a, b) = plt.subplots(1, 2, figsize=(DOUBLE, 2.5), gridspec_kw={"width_ratios": [1, 1.3], "wspace": 0.45})
    order = tr.instances.sort_values().index
    a.barh(order, tr.loc[order, "instances"] / 1000, color=OI["blue"], height=0.7)
    a.set_xlabel("Annotated objects in training set (thousands)")
    a.set_ylabel("Object class")
    a.grid(axis="y", visible=False)
    a.set_title("(a) Objects per class", loc="left")
    bins = np.geomspace(max(1.0, s.min()), s.max() * 1.01, 40)
    b.hist(s, bins=bins, weights=np.full(len(s), 100 / len(s)), color=OI["blue"], edgecolor="white", linewidth=0.3)
    b.set_xscale("log")
    ticks = [t for t in (2, 4, 8, 16, 32, 64, 128, 256, 512) if bins[0] <= t <= bins[-1]]
    b.set_xticks(ticks, [str(t) for t in ticks])
    b.minorticks_off()
    b.set_xlabel("Object size, √(box area) (pixels, log scale)")
    b.set_ylabel("Share of objects (%)")
    peak = b.get_ylim()[1]
    b.set_ylim(0, peak * 1.18)                      # headroom so the size labels sit above the bars
    for v in (16, 32, 96):
        b.axvline(v, color=OI["black"], ls="--", lw=0.7)
        b.text(v * 1.06, peak * 1.16, f"{v} px", va="top", fontsize=7)
    b.set_title(f"(b) Object sizes: {100 * (s < 32).mean():.0f}% are smaller than 32 × 32 px", loc="left")
    save_figure(fig, "fig_dataset_statistics", title="VisDrone training set: objects per class and object sizes",
                sources=[p_counts, p_sizes], cell="fig-dataset", manuscript_ref="NEW · Section IV-A (Dataset)",
                replaces="—", status="manuscript",
                caption="Statistics of the VisDrone2019-DET training set. (a) Number of annotated objects per class. "
                        "(b) Distribution of object size (square root of box area); dashed lines mark 16, 32 and 96 pixels.")

run_figure(draw_dataset)

# %% [markdown]
# ## 4 · Training curves (replaces draft Fig. 3)
#
# The draft's Fig. 3 claimed 300 epochs but showed 100 epochs of a single model. This version shows
# all four models trained with the same recipe. A marker shows each model's best epoch (the saved
# `best.pt`). If several seeds were run, the shaded band spans their range.

# %% id=fig-training-curves
def draw_training_curves():
    path, tc = table("training_curves_long.csv")
    keys = [k for k in NEW_ORDER if k in tc.key.unique()]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.5), gridspec_kw={"wspace": 0.3})
    for ax, metric, ylabel, panel in zip(axes, ["metrics/mAP50(B)", "metrics/mAP50-95(B)"],
                                         ["mAP@0.5 on validation set (%)", "mAP@0.5:0.95 on validation set (%)"], ["(a)", "(b)"]):
        for key in keys:
            st = MODEL_STYLE[key]
            g = tc[(tc.key == key) & (tc.metric == metric)].groupby("epoch").value
            mean = 100 * g.mean()
            ax.plot(mean.index, mean.values, color=st["color"], ls=st["ls"], label=LEGEND_NAME[key])
            if g.size().max() > 1:
                ax.fill_between(mean.index, 100 * g.min(), 100 * g.max(), color=st["color"], alpha=0.2, lw=0)
            best = mean.idxmax()
            ax.plot(best, mean[best], marker=st["marker"], color=st["color"], ms=4, ls="none")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(panel, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    top_legend(fig, handles, labels, ncol=len(keys))
    save_figure(fig, "fig_training_curves", title="Validation mAP during training, all four models",
                sources=[path], cell="fig-training-curves", manuscript_ref="Fig. 3 · Section V-B (Training behavior)",
                replaces="Draft Fig. 3 (results.png of one 100-epoch run, captioned as 300 epochs)", status="manuscript",
                caption="Validation (a) mAP@0.5 and (b) mAP@0.5:0.95 during training. All models use the same recipe "
                        f"(batch {CFG['training']['batch_size']}, effective batch {CFG['training']['effective_batch']}, at most {CFG['training']['epochs']} epochs). "
                        "Markers show the epoch of the saved best model.")

run_figure(draw_training_curves)

# %% [markdown]
# ## 5 · Loss curves: is there overfitting? (supports Section V-B)
#
# Training loss (solid) and validation loss (dashed) for the baseline and the proposed model. If
# validation loss rises while training loss keeps falling, the model is overfitting.

# %% id=fig-loss-curves
def draw_loss_curves():
    path, tc = table("training_curves_long.csv")
    keys = [k for k in ("baseline", "p2_trfm") if k in tc.key.unique()] or list(tc.key.unique())[:2]
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.2), gridspec_kw={"wspace": 0.35})
    for ax, part, panel in zip(axes, ["box", "cls", "dfl"], ["(a) Box regression loss", "(b) Classification loss", "(c) Distribution focal loss"]):
        for key in keys:
            st = MODEL_STYLE[key]
            for phase, ls in (("train", "-"), ("val", "--")):
                g = tc[(tc.key == key) & (tc.metric == f"{phase}/{part}_loss")].groupby("epoch").value.mean()
                ax.plot(g.index, g.values, color=st["color"], ls=ls)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (unitless)")
        ax.set_title(panel, loc="left")
    handles = [Line2D([], [], color=MODEL_STYLE[k]["color"], label=LEGEND_NAME[k]) for k in keys]
    handles += [Line2D([], [], color=OI["black"], ls="-", label="training set"), Line2D([], [], color=OI["black"], ls="--", label="validation set")]
    top_legend(fig, handles, ncol=len(handles))
    save_figure(fig, "fig_loss_curves", title="Training and validation losses", sources=[path], cell="fig-loss-curves",
                manuscript_ref="Fig. 3 (second row) or supplementary · Section V-B", replaces="Loss panels of draft Fig. 3",
                status="manuscript",
                caption="Training (solid) and validation (dashed) losses of the baseline and the proposed model.")

run_figure(draw_loss_curves)

# %% [markdown]
# ## 6 · Ablation: the four models side by side, with 95% confidence intervals
#
# Bars show the official scores; error bars show the 95% bootstrap interval. Made for the
# validation set (manuscript) and, if evaluated, the test-dev set (supplementary).

# %% id=fig-ablation-bars
def make_ablation_bars(split):
    def draw():
        path, main = table(f"main_results_{split}.csv")
        keys = present_keys(main)
        metrics = [("P", "Precision"), ("R", "Recall"), ("mAP50", "mAP@0.5"), ("mAP50_95", "mAP@0.5:0.95")]
        fig, ax = plt.subplots(figsize=(SINGLE, 2.4))
        x = np.arange(len(metrics))
        width = 0.8 / max(len(keys), 1)
        top = 0
        for i, key in enumerate(keys):
            row = main[(main.group == "new") & (main.key == key)].iloc[0]
            st = MODEL_STYLE[key]
            vals, errs = zip(*[pct_err(row, m) for m, _ in metrics])
            err = np.array(errs).squeeze(-1).T
            ax.bar(x - 0.4 + width * (i + 0.5), vals, width, yerr=err, color=st["color"], hatch=st["hatch"],
                   edgecolor="#333333", linewidth=0.3, label=LEGEND_NAME[key], error_kw=dict(elinewidth=0.7, ecolor="#222222"))
            top = max(top, max(v + e for v, e in zip(vals, err[1])))
        ax.set_xticks(x, [label for _, label in metrics])
        ax.set_xlabel("Metric")
        ax.set_ylabel(f"Score on VisDrone {SPLIT_NAME[split]} set (%)")
        ax.set_ylim(0, max(top * 1.12, 1.0))
        ax.grid(axis="x", visible=False)
        top_legend(fig, *ax.get_legend_handles_labels(), ncol=2)
        save_figure(fig, f"fig_ablation_metrics_{split}", title=f"Ablation: all metrics, {SPLIT_NAME[split]} set",
                    sources=[path], cell="fig-ablation-bars",
                    manuscript_ref="NEW · Section VI (Ablation) — visual companion of Table V" if split == "val" else "Supplementary · test-dev results",
                    replaces="Tables III and V (as a chart; tables still produced in notebook 07)",
                    status="manuscript" if split == "val" else "supplementary",
                    caption=f"Precision, recall, mAP@0.5 and mAP@0.5:0.95 of the four variants on the VisDrone {SPLIT_NAME[split]} set. "
                            "Error bars: 95% bootstrap confidence intervals over images.")
    draw.__name__ = f"draw_ablation_metrics_{split}"
    return draw

for split in E["splits"]:
    run_figure(make_ablation_bars(split))

# %% [markdown]
# ## 7 · How large are the improvements, and are they real? (new figure)
#
# Each row compares two models. Dots show the difference in percentage points; bars show the 95%
# confidence interval. **Filled dot = the interval excludes 0** (a real improvement or loss). Hollow
# dot = the difference could be chance. This one figure answers the ablation questions the draft
# could not.

# %% id=fig-ablation-differences
FAMILY_FIG = {   # family -> (figure id prefix, title, manuscript reference)
    "core": ("fig_ablation_differences", "Paired differences between the four core variants", "NEW · Section VI (Ablation)"),
    "comparison": ("fig_comparison_differences", "Proposed model vs other detectors", "NEW · Section V-A (comparison with other detectors)"),
    "trfm_components": ("fig_trfm_components", "Contribution of each TRFM component", "NEW · Section VI (TRFM component ablation)"),
    "plugin": ("fig_trfm_plugin", "TRFM as a plug-in on YOLOv8n-P2", "NEW · Section VI (TRFM on another detector)"),
}

def make_difference_plot(split, family="core"):
    prefix, fam_title, fam_ref = FAMILY_FIG[family]
    def draw():
        path, pdiff = table(f"paired_differences_{split}.csv")
        d = pdiff[(pdiff.group == "new") & (pdiff.family == family)]
        comps = list(dict.fromkeys(d.comparison))
        if not comps:
            raise ValueError("no paired comparisons available (are all four models evaluated?)")
        fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.45 * len(comps) + 0.9), sharey=True, gridspec_kw={"wspace": 0.08})
        y = np.arange(len(comps))[::-1]
        for ax, metric, xlabel in zip(axes, ["mAP50", "mAP50_95"],
                                      ["Change in mAP@0.5 (percentage points)", "Change in mAP@0.5:0.95 (percentage points)"]):
            dd = d[d.metric == metric].set_index("comparison").reindex(comps)
            for yi, (comp, r) in zip(y, dd.iterrows()):
                st = MODEL_STYLE[r.model_a if family == "core" else r.model_b]
                col = st["color"]
                ax.errorbar(100 * r["diff"], yi, xerr=[[100 * (r["diff"] - r.ci_low)], [100 * (r.ci_high - r["diff"])]],
                            fmt=st["marker"], color=col, mfc=col if r.significant else "white", ms=5, capsize=2, lw=1)
            ax.axvline(0, color=OI["black"], lw=0.8)
            ax.set_xlabel(xlabel)
            ax.grid(axis="y", visible=False)
        axes[0].set_yticks(y, comps)
        axes[0].set_ylabel("Comparison")
        handles = [Line2D([], [], marker="o", ls="none", color=OI["black"], mfc=OI["black"], label="95% CI excludes 0"),
                   Line2D([], [], marker="o", ls="none", color=OI["black"], mfc="white", label="95% CI includes 0 (not significant)")]
        top_legend(fig, handles, ncol=2)
        save_figure(fig, f"{prefix}_{split}", title=f"{fam_title}, {SPLIT_NAME[split]} set",
                    sources=[path], cell="fig-ablation-differences",
                    manuscript_ref=fam_ref if split == "val" else "Supplementary",
                    replaces="Unsupported ablation claims in Section VI", status="manuscript" if split == "val" else "supplementary",
                    caption="Paired differences in mAP between model variants on the VisDrone "
                            f"{SPLIT_NAME[split]} set, with 95% bootstrap confidence intervals ({E['n_boot']} resamples of the images). "
                            "Filled markers: interval excludes zero.")
    draw.__name__ = f"draw_{prefix}_{split}"
    return draw

for family in FAMILY_FIG:
    for split in E["splits"]:
        run_figure(make_difference_plot(split, family))

# %% [markdown]
# ## 8 · Accuracy by object size (new figure; the core evidence for "tiny" objects)

# %% id=fig-size-ap
def short_bucket(name, n):
    head, _, rest = name.partition(" (")
    n_txt = f"{n / 1000:.1f}k" if n >= 1000 else str(n)
    return f"{head.capitalize()}\n{rest.rstrip(')').replace('>=', '≥').replace('-', '–')}\nn={n_txt}"

def draw_size_ap():
    path, sz = table(f"size_ap_{FIG_SPLIT}.csv")
    s = sz[sz.group == "new"]
    keys = [k for k in NEW_ORDER if k in s.key.unique()]
    buckets = list(E["size_buckets"])
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.6), gridspec_kw={"wspace": 0.25})
    width = 0.8 / max(len(keys), 1)
    x = np.arange(len(buckets))
    for ax, col, ylabel, panel in zip(axes, ["ap50", "ap50_95"], ["AP@0.5 (%)", "AP@0.5:0.95 (%)"], ["(a)", "(b)"]):
        for i, key in enumerate(keys):
            st = MODEL_STYLE[key]
            d = s[s.key == key].set_index("bucket").reindex(buckets)
            vals = 100 * d[col].to_numpy()
            err = None
            if f"{col}_ci_low" in d:
                err = np.vstack([vals - 100 * d[f"{col}_ci_low"].to_numpy(), 100 * d[f"{col}_ci_high"].to_numpy() - vals])
            ax.bar(x - 0.4 + width * (i + 0.5), vals, width, yerr=err, color=st["color"], hatch=st["hatch"],
                   edgecolor="#333333", linewidth=0.3, label=LEGEND_NAME[key], error_kw=dict(elinewidth=0.7, ecolor="#222222"))
        n = s[s.key == keys[0]].set_index("bucket").reindex(buckets).n_gt.astype(int)
        ax.set_xticks(x, [short_bucket(b, k) for b, k in zip(buckets, n)])
        ax.set_xlabel("Object size group (box area in the original image)")
        ax.set_ylabel(f"{ylabel}, {SPLIT_NAME[FIG_SPLIT]} set")
        ax.set_title(panel, loc="left")
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    top_legend(fig, handles, labels, ncol=len(keys))
    save_figure(fig, "fig_ap_by_object_size", title="Detection accuracy by object size", sources=[path], cell="fig-size-ap",
                manuscript_ref="NEW · Section V-A (supports the tiny-object claim)", replaces="—", status="manuscript",
                caption="AP by object size on the VisDrone validation set: (a) AP@0.5, (b) AP@0.5:0.95. Tiny < 16×16 px, "
                        "small < 32×32 px (COCO definition; includes tiny), medium 32–96 px, large ≥ 96×96 px. n = number of objects. "
                        "Error bars: 95% bootstrap confidence intervals.")

run_figure(draw_size_ap)

# %% [markdown]
# ## 9 · Per-class AP, baseline vs proposed (replaces the per-class claims of Section V-D)

# %% id=fig-per-class
def draw_per_class():
    path, pc = table(f"per_class_ap_{FIG_SPLIT}.csv")
    new = pc[pc.group == "new"]
    keys = [k for k in ("baseline", "p2_trfm") if k in new.key.unique()]
    if len(keys) < 2:
        raise ValueError("needs both the baseline and the proposed model")
    base, prop = (new[new.key == k].set_index("class_name") for k in keys)
    order = base.ap50.sort_values().index
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(SINGLE, 3.0))
    ax.hlines(y, 100 * base.ap50[order], 100 * prop.ap50[order], color="#BBBBBB", lw=1.6, zorder=1)
    for df, key, dy in ((base, "baseline", -0.13), (prop, "p2_trfm", 0.13)):
        st = MODEL_STYLE[key]
        v = 100 * df.ap50[order]
        ax.errorbar(v, y + dy, xerr=[v - 100 * df.ap50_ci_low[order], 100 * df.ap50_ci_high[order] - v], fmt=st["marker"],
                    color=st["color"], ms=4, capsize=1.5, lw=0.8, label=LEGEND_NAME[key], zorder=2)
    ax.set_yticks(y, [f"{c} (n={int(base.n_gt[c]):,})" for c in order])
    ax.set_xlabel(f"AP@0.5 on {SPLIT_NAME[FIG_SPLIT]} set (%)")
    ax.set_ylabel("Object class (number of objects)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    save_figure(fig, "fig_per_class_ap", title="Per-class AP@0.5, baseline vs proposed", sources=[path], cell="fig-per-class",
                manuscript_ref="NEW · Section V-D (per-class analysis)", replaces="Per-class statements in draft Section V-D",
                status="manuscript",
                caption="Per-class AP@0.5 of YOLOv12n and YOLOv12n-P2-TRFM on the VisDrone validation set, with 95% bootstrap "
                        "confidence intervals. Classes sorted by baseline AP; n = number of objects.")

run_figure(draw_per_class)

# %% [markdown]
# ## 10 · Precision–recall curves per class (replaces draft Fig. 6)
#
# The draft overlaid ten classes in ten colours, which is hard to read and not colour-blind safe.
# This version gives each class its own small panel, comparing baseline (grey) and proposed
# (vermillion). The panel title shows the AP change.

# %% id=fig-pr-curves
def draw_pr_curves():
    path, pr = table(f"pr_curves_{FIG_SPLIT}.csv.gz")
    p_pc, pc = table(f"per_class_ap_{FIG_SPLIT}.csv")
    keys = [k for k in ("baseline", "p2_trfm") if k in pr.key.unique()]
    runs = {k: first_run(pr, k) for k in keys}
    ap = pc[pc.group == "new"].set_index(["key", "class_name"]).ap50
    fig, axes = plt.subplots(2, 5, figsize=(DOUBLE, 3.4), sharex=True, sharey=True, gridspec_kw={"hspace": 0.55, "wspace": 0.22})
    for ax, cname in zip(axes.flat, CLASS_NAMES):
        for key in keys:
            st = MODEL_STYLE[key]
            d = pr[(pr.run_id == runs[key]) & (pr.class_name == cname)]
            ax.plot(d.recall, d.precision, color=st["color"], ls=st["ls"], lw=1.1, label=LEGEND_NAME[key])
        change = " → ".join(f"{100 * ap.get((k, cname), np.nan):.1f}" for k in keys)
        ax.set_title(f"{cname}\nAP@0.5: {change}", fontsize=7)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.label_outer()
    fig.supxlabel("Recall (share of true objects found)", fontsize=8)
    fig.supylabel("Precision (share of detections correct)", fontsize=8)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    top_legend(fig, handles, labels, ncol=len(keys))
    save_figure(fig, "fig_pr_curves_per_class", title="Precision–recall curves per class", sources=[path, p_pc],
                cell="fig-pr-curves", manuscript_ref="Fig. 6 · Section V-D", replaces="Draft Fig. 6 (BoxPR_curve.png)",
                status="manuscript",
                caption="Precision–recall curves at IoU 0.5 for each class on the VisDrone validation set; "
                        "panel titles give AP@0.5 (%) of the baseline → proposed model.")

run_figure(draw_pr_curves)

# %% [markdown]
# ## 11 · F1 score vs confidence threshold (replaces draft Fig. 7)

# %% id=fig-f1
def draw_f1():
    path, f1 = table(f"f1_curves_{FIG_SPLIT}.csv.gz")
    keys = [k for k in NEW_ORDER if k in f1[f1.group == "new"].key.unique()]
    fig, ax = plt.subplots(figsize=(SINGLE, 2.4))
    for key in keys:
        st = MODEL_STYLE[key]
        d = f1[(f1.run_id == first_run(f1, key))]
        ax.plot(d.confidence, d.mean_f1_smoothed, color=st["color"], ls=st["ls"], label=LEGEND_NAME[key])
        i = d.mean_f1_smoothed.idxmax()
        ax.plot(d.confidence[i], d.mean_f1_smoothed[i], marker=st["marker"], color=st["color"], ms=4, ls="none")
        if key == "p2_trfm":
            ax.annotate(f"max {d.mean_f1_smoothed[i]:.2f} at {d.confidence[i]:.2f}", (d.confidence[i], d.mean_f1_smoothed[i]),
                        xytext=(12, 6), textcoords="offset points", fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.set_xlabel("Confidence threshold")
    ax.set_ylabel("Mean F1 score over 10 classes")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, None)
    top_legend(fig, *ax.get_legend_handles_labels(), ncol=2)   # outside the plot: never covers a curve
    save_figure(fig, "fig_f1_confidence", title="Mean F1 vs confidence threshold", sources=[path], cell="fig-f1",
                manuscript_ref="Fig. 7 · Section V-D", replaces="Draft Fig. 7 (BoxF1_curve.png)", status="manuscript",
                caption="Mean F1 score over the ten classes as a function of the confidence threshold (validation set, seed-0 model of each variant). "
                        "Markers: maximum of each curve.")

run_figure(draw_f1)

# %% [markdown]
# ## 12 · Confusion matrices (replace draft Figs. 4 and 5)
#
# Only the normalised matrix is kept; the draft showed the same data twice. Each column is a true
# class and adds up to 100%. The bottom row ("background") is the share of objects the model
# missed entirely. The proposed model goes in the manuscript; the baseline is supplementary.

# %% id=fig-confusion
def make_confusion(key, status):
    def draw():
        path, cm = table(f"confusion_long_{FIG_SPLIT}.csv")
        run = first_run(cm[cm.group == "new"], key)
        if run is None:
            raise ValueError(f"no confusion matrix for {key}")
        labels = CLASS_NAMES + ["background"]
        mat = (cm[cm.run_id == run].pivot(index="predicted_class", columns="true_class", values="fraction_of_true")
               .reindex(index=labels, columns=labels) * 100)
        fig, ax = plt.subplots(figsize=(5.0, 4.4))
        im = ax.imshow(mat.to_numpy(float), cmap="Blues", vmin=0, vmax=100)
        for i in range(len(labels)):
            for j in range(len(labels)):
                v = mat.iat[i, j]
                if v == v and v >= 1:
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 55 else "#1A1A1A")
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("True class")
        ax.set_ylabel("Predicted class")
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("Share of true-class objects (%)")
        ax.set_title(f"{DISPLAY[key]} · confidence ≥ {E['cm_conf']}, IoU ≥ {E['cm_iou']}", loc="left")
        save_figure(fig, f"fig_confusion_matrix_{key}", title=f"Normalised confusion matrix, {DISPLAY[key]}", sources=[path],
                    cell="fig-confusion", manuscript_ref="Fig. 4 · Section V-C" if status == "manuscript" else "Supplementary",
                    replaces="Draft Figs. 4 and 5 (raw and normalised matrices)" if key == "p2_trfm" else "—", status=status,
                    caption=f"Normalised confusion matrix of {DISPLAY[key]} on the VisDrone validation set (columns sum to 100%). "
                            "The background row gives the share of objects that were not detected.")
    draw.__name__ = f"draw_confusion_{key}"
    return draw

run_figure(make_confusion("p2_trfm", "manuscript"))
run_figure(make_confusion("baseline", "supplementary"))

# %% [markdown]
# ## 13 · Accuracy vs computational cost (new figure)
#
# Adding the P2 head roughly doubles the computation. Reviewers will ask whether the accuracy gain
# is worth it, and this chart answers that directly. Labels show model size and measured speed on
# this GPU.

# %% id=fig-complexity
def draw_complexity():
    path, main = table(f"main_results_{FIG_SPLIT}.csv")
    m = main[(main.group == "new") & main.key.isin(COMPARE_ORDER)].copy()
    m["order"] = m.key.map({k: i for i, k in enumerate(COMPARE_ORDER)})
    m = m.sort_values("gflops_640")
    fig, ax = plt.subplots(figsize=(DOUBLE * 0.62, 2.8))
    for _, r in m.iterrows():
        st = MODEL_STYLE[r.key]
        v, err = pct_err(r, "mAP50_95")
        ax.errorbar(r.gflops_640, v, yerr=err, fmt=st["marker"], color=st["color"], ms=5, capsize=2, lw=0.9,
                    label=f"{DISPLAY[r.key]} ({r.params_M:.2f} M params, {r.fps_fp32:.0f} FPS)")
    m["y"] = 100 * m.mAP50_95
    lo_x, hi_x = m.gflops_640.min(), m.gflops_640.max()
    ax.set_xlim(lo_x - 1.0, hi_x + 1.0)
    lo_y = 100 * m.mAP50_95_ci_low.min()
    hi_y = 100 * m.mAP50_95_ci_high.max()
    ax.set_ylim(lo_y - 0.35 * (hi_y - lo_y + 0.5), hi_y + 0.35 * (hi_y - lo_y + 0.5))
    ax.set_xlabel("Computational cost (GFLOPs per 640×640 image)")
    ax.set_ylabel(f"mAP@0.5:0.95, {SPLIT_NAME[FIG_SPLIT]} set (%)")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7)
    save_figure(fig, "fig_accuracy_vs_complexity", title="Accuracy vs computational cost", sources=[path], cell="fig-complexity",
                manuscript_ref="NEW · Section V-A (efficiency and comparison)", replaces="'Lightweight' claim without measurements",
                status="manuscript",
                caption="mAP@0.5:0.95 versus GFLOPs for the four variants and the comparison detectors (error bars: 95% CI). "
                        f"Legend gives parameter count and inference speed (FP32, batch 1) on {CFG['versions'].get('name', 'the test GPU')}.")

run_figure(draw_complexity)

# %% [markdown]
# ## 14 · Qualitative examples: ground truth, baseline, proposed (replaces draft Fig. 8)
#
# The draft showed predictions only, so readers could not see what was missed. Here each row shows
# the same zoomed region three times: the true objects, the baseline's detections and the proposed
# model's detections (confidence ≥ 0.25). Blue boxes are correct and orange boxes are false
# detections (IoU ≥ 0.5, same class).
#
# **Images are chosen by a fixed rule, not by hand:** the two images where the proposed model finds
# the most extra objects, plus one random image (fixed seed). The rule is printed in the caption, so
# nobody can call it cherry-picking.

# %% id=fig-qualitative
def greedy_tp(pred, gt):
    """Mark each prediction correct if it matches an unmatched true box of the same class with IoU >= 0.5."""
    pred = pred.sort_values("conf", ascending=False)
    used, ok = set(), []
    G = gt[["x1", "y1", "x2", "y2"]].to_numpy()
    for _, p in pred.iterrows():
        best, best_j = 0.5, None
        for j, (g, c) in enumerate(zip(G, gt.cls)):
            if j in used or c != p.cls:
                continue
            iw = max(0, min(p.x2, g[2]) - max(p.x1, g[0])); ih = max(0, min(p.y2, g[3]) - max(p.y1, g[1]))
            inter = iw * ih
            iou = inter / ((p.x2 - p.x1) * (p.y2 - p.y1) + (g[2] - g[0]) * (g[3] - g[1]) - inter + 1e-9)
            if iou >= best:
                best, best_j = iou, j
        ok.append(best_j is not None)
        if best_j is not None:
            used.add(best_j)
    return pred.assign(tp=ok)

def best_window(gt, W, H, frac=0.42):
    """Square crop with the most small objects; ties (or no small objects) go to the crop with the most objects overall."""
    small = (gt.x2 - gt.x1) * (gt.y2 - gt.y1) < 32 * 32
    for f in (frac, 0.7, 1.0):                       # enlarge the crop if a small one would show nothing
        side = int(min(W, H) * f)
        best, best_xy = 0, None
        for x0 in np.linspace(0, W - side, 9).astype(int):
            for y0 in np.linspace(0, H - side, 7).astype(int):
                inside = (gt.x1 >= x0) & (gt.x2 <= x0 + side) & (gt.y1 >= y0) & (gt.y2 <= y0 + side)
                score = 1000 * int((inside & small).sum()) + int(inside.sum())
                if score > best:
                    best, best_xy = score, (x0, y0)
        if best_xy is not None:
            return best_xy[0], best_xy[1], side
    return 0, 0, int(min(W, H))

def draw_qualitative():
    gt_dir = Path(CFG["dataset"]["ground_truth_dir"])
    p_img, per_img = table(f"per_image_{FIG_SPLIT}.csv.gz")
    images = pd.read_csv(gt_dir / f"images_{FIG_SPLIT}.csv", dtype={"image_id": str}).set_index("image_id")
    gt = pd.read_csv(gt_dir / f"gt_{FIG_SPLIT}.csv.gz", dtype={"image_id": str})
    new = per_img[per_img.group == "new"]
    runs = {k: first_run(new, k) for k in ("baseline", "p2_trfm")}
    if None in runs.values():
        raise ValueError("needs both the baseline and the proposed model")
    preds = {k: pd.read_csv(P["eval"] / f"predictions_{r}_{FIG_SPLIT}.csv.gz", dtype={"image_id": str}) for k, r in runs.items()}
    tab = new[new.run_id.isin(runs.values())].pivot(index="image_id", columns="key", values="tp_iou50_conf025")
    n_gt = new.drop_duplicates("image_id").set_index("image_id").n_gt
    min_obj = 15 if CFG["mode"] == "full" else 5
    gain = ((tab["p2_trfm"] - tab["baseline"]) / n_gt.reindex(tab.index)).where(n_gt.reindex(tab.index) >= min_obj).dropna()
    picks = gain.sort_values(ascending=False).index[:2].tolist()
    rest = [i for i in gain.index if i not in picks]
    picks += list(np.random.default_rng(7).choice(rest, size=min(1, len(rest)), replace=False))
    fig, axes = plt.subplots(len(picks), 3, figsize=(DOUBLE, 2.6 * len(picks)), gridspec_kw={"wspace": 0.04, "hspace": 0.22})
    axes = np.atleast_2d(axes)
    for row, image_id in enumerate(picks):
        info = images.loc[image_id]
        img = Image.open(info.file).convert("RGB")
        g = gt[gt.image_id == image_id]
        x0, y0, side = best_window(g, info.img_w, info.img_h)
        inside = lambda d: d[(d.x2 > x0) & (d.x1 < x0 + side) & (d.y2 > y0) & (d.y1 < y0 + side)]
        crop = np.asarray(img.crop((x0, y0, x0 + side, y0 + side)))
        panels = [("Ground truth", inside(g), None)]
        for key in ("baseline", "p2_trfm"):
            pr = greedy_tp(preds[key][(preds[key].image_id == image_id) & (preds[key].conf >= 0.25)], g)
            panels.append((DISPLAY[key], inside(pr), key))
        for col, (name, boxes, key) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(crop, extent=(x0, x0 + side, y0 + side, y0))
            for b in boxes.itertuples():
                colour = OI["green"] if key is None else (OI["blue"] if b.tp else OI["orange"])
                ax.add_patch(Rectangle((b.x1, b.y1), b.x2 - b.x1, b.y2 - b.y1, fill=False, lw=0.8, edgecolor=colour))
            if key is None:
                label = f"Ground truth: {len(boxes)} objects\nimage {image_id}"
            else:
                label = f"{name}\n{int(boxes.tp.sum())} correct, {int((~boxes.tp).sum())} false"
            ax.set_title(label, fontsize=7, loc="left")
            ax.set_xlim(x0, x0 + side); ax.set_ylim(y0 + side, y0)
            ax.axis("off")
    handles = [Patch(fill=False, edgecolor=OI["green"], label="true object"),
               Patch(fill=False, edgecolor=OI["blue"], label="correct detection"),
               Patch(fill=False, edgecolor=OI["orange"], label="false detection")]
    top_legend(fig, handles, ncol=3)
    save_figure(fig, "fig_qualitative_examples", title="Qualitative comparison on validation images",
                sources=[p_img, gt_dir / f"gt_{FIG_SPLIT}.csv.gz"] + [P["eval"] / f"predictions_{r}_{FIG_SPLIT}.csv.gz" for r in runs.values()],
                cell="fig-qualitative", manuscript_ref="Fig. 8 · Section V-E", replaces="Draft Fig. 8 (val_batch0_pred.jpg)",
                status="manuscript", kind="image",
                caption="Zoomed regions of validation images: ground truth (left), YOLOv12n (middle) and YOLOv12n-P2-TRFM (right), "
                        "detections with confidence ≥ 0.25. Rows 1–2: images with the largest gain in correctly detected objects; "
                        "row 3: random image (fixed seed).")

run_figure(draw_qualitative)

# %% [markdown]
# ## 15 · For the authors only: what the draft's training logs really show
#
# This chart is **not for the manuscript**. It plots the old runs exactly as logged. The P2-TRFM run
# starts at ~29% mAP@0.5 at "epoch 1" and lasts 100 epochs, which is why the "300 epochs" claim
# cannot be supported.

# %% id=fig-legacy
def draw_legacy():
    path, lc = table("legacy_training_curves_long.csv")
    fig, ax = plt.subplots(figsize=(SINGLE, 2.5))
    for role in ["legacy_baseline_pretrained", "legacy_baseline_scratch", "legacy_trfm", "legacy_p2_trfm"]:
        d = lc[(lc.role == role) & (lc.metric == "metrics/mAP50(B)")]
        if d.empty:
            continue
        st = MODEL_STYLE[role]
        ax.plot(d.epoch, 100 * d.value, color=st["color"], ls=st["ls"], lw=1, label=DISPLAY[role])
        if role == "legacy_p2_trfm":
            ax.annotate(f"epoch 1 already at {100 * d.value.iloc[0]:.1f}%:\ncontinued from an earlier model",
                        (d.epoch.iloc[0], 100 * d.value.iloc[0]), xytext=(25, -38), textcoords="offset points",
                        fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.6))
    ax.set_xlabel("Epoch as logged in each run folder")
    ax.set_ylabel("mAP@0.5 on validation set (%)")
    ax.legend(loc="lower right", fontsize=7)
    save_figure(fig, "internal_legacy_training_history", title="Draft runs as logged (diagnostic)", sources=[path],
                cell="fig-legacy", manuscript_ref="NOT FOR MANUSCRIPT — explains audit finding", replaces="—",
                status="internal", caption="Validation mAP@0.5 of the draft's training runs as logged in the archive.")

run_figure(draw_legacy)

# %% [markdown]
# ## 16 · Figures that must be drawn by hand
#
# Diagrams (draft Figs. 1 and 2) can't be computed from data. Notebook 01 saved
# `architecture_layers.csv` (every layer with its output size), which makes redrawing Fig. 1
# accurately straightforward. These rows go into the manifest so nothing is forgotten.

# %% id=manual-figures
for fig_id, title, ref, note in [
    ("fig_architecture_MANUAL", "Overall architecture of YOLOv12n-P2-TRFM", "Fig. 1 · Section III-A",
     "Redraw as a vector diagram from tables/architecture_layers.csv (exp = p2_trfm). The draft figure shows an extra C3k2 "
     "block in the backbone, a wrong final P5 block (C3k2 in code) and P-level taps from the wrong stages."),
    ("fig_trfm_module_MANUAL", "Structure of the TRFM module", "Fig. 2 · Section III-C",
     "Content of the draft figure matches the code; remove the caption embedded in the image, add channel counts (C → C/4 → C) "
     "and use the same symbols as the equations."),
]:
    MANIFEST.append({"figure_id": fig_id, "title": title, "status": "manual", "manuscript_reference": ref,
                     "replaces_draft_item": ref.split(" ·")[0], "source_data": "outputs/tables/architecture_layers.csv; work/model_cfg/*.yaml",
                     "generating_notebook": "manual (draw.io / PowerPoint / Visio, export as PDF or ≥600 dpi)",
                     "generating_cell": "—", "lint_status": "n/a", "lint_notes": note, "mode": CFG["mode"]})

# %% [markdown]
# ## 17 · `figure_manifest.csv` and a final check that nothing was reused from the draft

# %% id=manifest
manifest = pd.DataFrame(MANIFEST)
manifest.to_csv(FIG_DIR / "figure_manifest.csv", index=False)

draft_hashes = set()
with zipfile.ZipFile(CFG["paths"]["manuscript"]) as z:
    for name in z.namelist():
        if name.startswith("word/media/"):
            draft_hashes.add(hashlib.md5(z.read(name)).hexdigest())
new_hashes = {hashlib.md5(p.read_bytes()).hexdigest() for p in FIG_DIR.glob("*.png")}
reused = draft_hashes & new_hashes
log(f"Figures: {int((manifest.status != 'FAILED').sum())} recorded, {int((manifest.lint_status == 'PASS').sum())} passed all checks, "
    f"{int((manifest.lint_status == 'WARN').sum())} with warnings, {int((manifest.status == 'FAILED').sum())} failed. "
    f"Images reused from the draft: {len(reused)}.")
manifest[["figure_id", "status", "manuscript_reference", "lint_status", "lint_notes"]]

# %% [markdown]
# ## What to check before moving on
#
# - [ ] No row has status **FAILED**. If one does, the message says which table is missing; re-run notebook 04.
# - [ ] `lint_status` is **PASS** for every manuscript figure. A **WARN** names the problem. Look at the
#   figure: some warnings (e.g. a label touching a bar) only need a small manual tweak in the cell above.
# - [ ] Open `outputs/figures/` and look at each PNG at 100% zoom. Text should be readable at that size.
# - [ ] "Images reused from the draft: 0".
#
# **Next:** `06_manuscript_results_audit.ipynb`.
