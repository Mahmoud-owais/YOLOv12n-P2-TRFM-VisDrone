"""Google Colab support: mount Drive, enter the pipeline folder, keep the dataset on Colab's fast local disk.

Reading ~17,000 small image/label files directly from Google Drive is very slow, so the dataset is stored
on Drive as ONE archive (datasets/VisDrone_yolo.tar, created by notebook 02) and unpacked to
/content/VisDrone at the start of every Colab session (about 1-3 minutes). On a normal PC nothing happens.
"""
import json
import os
import sys
import tarfile
from pathlib import Path

LOCAL_DATASET = Path("/content/VisDrone")      # fast local disk; erased when the Colab session ends
ARCHIVE_NAME = "VisDrone_yolo.tar"             # stored in <pipeline>/datasets/ on Drive


def in_colab():
    return "google.colab" in sys.modules


def setup(pipeline_dir):
    """Mount Drive (Colab only), enter the pipeline folder and make the local dataset copy available."""
    if in_colab():
        if not os.path.isdir("/content/drive/MyDrive"):
            from google.colab import drive
            drive.mount("/content/drive")
        if not os.path.isdir(pipeline_dir):
            raise FileNotFoundError(f"{pipeline_dir} not found. Upload the folder to Google Drive "
                                    "or change PIPELINE_DIR in this cell.")
        os.chdir(pipeline_dir)
        ensure_local_dataset()
    print("Working folder:", os.getcwd())


def archive_path(pipe_root="."):
    return Path(pipe_root) / "datasets" / ARCHIVE_NAME


def ensure_local_dataset(pipe_root="."):
    """Unpack the Drive dataset archive to the local disk once per session (full mode, Colab only)."""
    cfg_file = Path(pipe_root) / "pipeline_config.json"
    if not in_colab() or not cfg_file.exists():
        return False
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    if cfg.get("mode") != "full" or Path(cfg["paths"]["dataset_root"]) != LOCAL_DATASET:
        return False
    if (LOCAL_DATASET / "images" / "val").is_dir():
        return True
    tar = archive_path(pipe_root)
    if not tar.exists():
        return False                      # notebook 02 has not prepared the dataset yet
    print(f"Unpacking {tar.name} to {LOCAL_DATASET} (fast local disk) ...")
    with tarfile.open(tar) as t:
        t.extractall(LOCAL_DATASET.parent)
    return True


def save_archive(dataset_root, pipe_root="."):
    """Store the prepared dataset on Drive as a single archive (done once by notebook 02)."""
    tar = archive_path(pipe_root)
    if tar.exists():
        return tar
    tar.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar.with_suffix(".tar.partial")
    with tarfile.open(tmp, "w") as t:
        for sub in ("images", "labels"):
            t.add(Path(dataset_root) / sub, arcname=f"{LOCAL_DATASET.name}/{sub}",
                  filter=lambda ti: None if ti.name.endswith(".cache") else ti)
    tmp.rename(tar)
    return tar
