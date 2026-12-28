# YOLO-P2-TRFM-VisDrone

Research implementation for **Tiny Object Detection in UAV Imagery with Lightweight YOLO Detectors: A Controlled Study of High-Resolution Heads and Feature Recovery**.

Mahmoud Owais and Mourad Raafrat Mouhamed

## Overview

This repository contains the experiment source, a verified modified Ultralytics 8.4.84 fork, eleven model definitions and the archived outputs of nineteen training runs. The experiments measure the effect of the P2 modification (an added stride-4 prediction head, an added neck level, and a re-routed bottom-up path) and of the Tiny Recovery Fusion Module (TRFM), and test TRFM on YOLOv8n-P2. The three parts of the P2 modification were not tested separately.

## Reported results

The following values are calculated from the archived independent evaluator outputs (percentages rounded to one decimal). They are previously recorded results, not scores newly obtained while packaging this repository.

| Model | Validation mAP50 | Validation mAP50–95 | Test-dev mAP50 | Test-dev mAP50–95 | Parameters (M) |
|---|---:|---:|---:|---:|---:|
| YOLOv12n | 26.5 | 14.6 | 22.1 | 11.7 | 2.540 |
| YOLOv12n-TRFM | 27.0 | 14.9 | 22.3 | 11.8 | 2.575 |
| YOLOv12n-P2 | 30.9 | 17.6 | 24.5 | 13.3 | 2.927 |
| YOLOv12n-P2-TRFM | 32.1 | 18.3 | 25.1 | 13.7 | 2.936 |
| YOLOv8n-P2 | 32.5 | 18.5 | 25.5 | 13.9 | 2.928 |
| YOLOv8n-P2 + TRFM | 32.8 | 18.7 | 25.9 | 14.1 | 2.933 |


Both the built-in Ultralytics and independent evaluator columns are provided in the original tables. For comparison with the manuscript use the stated metric basis; do not mix them. This is a within-study controlled comparison, not a claim of state-of-the-art superiority.

The result tables also contain four rows in the group `legacy`, labelled "draft" or "not used in draft". They come from an earlier draft of the study, were trained under a different recipe, and are not part of the paper. Only the rows in the group `new` are reported.

## Statistical tests

Confidence intervals come from an image-level bootstrap (1,000 resamples, seed 12345; 300 resamples, seed 12346, for the size-resolved AP). `holm/holm_correction.py` applies the Holm correction used in the paper to the archived tables: 13 paired comparisons, separately for each metric and split, with two-sided p = 2(k+1)/(B+1) and B = 1,000. `holm/holm_results.csv` holds the result. To reproduce it (needs pandas and openpyxl):

`python holm/holm_correction.py reference_results/tables`

## Repository contents

| Path | Purpose |
|---|---|
| RUN_REPRODUCTION.ipynb | Public notebook: configuration, model setup, dataset processing, all 19 training runs, evaluation and plots |
| notebooks/ | The six reproduction stages, split into notebooks |
| configs/models/ | 11 original model definitions |
| input/results/yolov12_project/ultralytics/ | Verified source of the modified Ultralytics package |
| tools/trfm_variants.py | Original component ablations |
| reference_results/tables/ | Archived results workbook, AP, paired comparisons, PR/F1, object-size AP and other numerical tables |
| reference_results/runs/ | 19 original epoch-wise results CSV files and recorded training arguments |
| holm/ | Holm correction script and results |
| provenance/ | Recorded settings, environment, source checksum and original scientific source scripts |
| verify_release.py | Offline static validation |
| datasets/README.md | Data preparation instructions |

## Reproduction

1. Clone the repository. Use Python and a PyTorch/CUDA stack compatible with the recorded environment, preferably Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0 and NVIDIA L4.
2. Install GPU-compatible PyTorch and torchvision using the official PyTorch installation instructions. From the repository root, install the remaining dependencies:

   `python -m pip install -r requirements.txt`

3. Run the offline checks:

   `python verify_release.py`

4. Obtain VisDrone2019-DET, as described in datasets/README.md. The notebook can download and convert the archive if it is not present.
5. Launch Jupyter from the repository root and open **RUN_REPRODUCTION.ipynb**. On Colab, mount Drive if needed and set PROJECT_DIR in the first cell to the extracted repository directory. Select an appropriate GPU. Run all cells. The notebook explicitly imports the bundled fork instead of the unmodified pip-installed version.
6. Choose `PIPELINE_MODE=smoke` in the environment for a synthetic three-epoch pipeline test; these scores are not research results. The default mode is `full`. Training all 19 full runs requires substantial GPU time; interrupted runs can resume from their own stored checkpoints.
7. Generated work and results are written under work/ and outputs/ (separate from reference_results/). The archived results will not be overwritten.

The controlled experiments use scratch initialization, 640 × 640 input, batch size 16, nominal batch 64, up to 150 epochs, patience 30, AdamW, seeds 0/1/2 for the four core models and seed 0 for the seven additional variants. Evaluation uses validation and held-out VisDrone test-dev; conf=0.001, NMS IoU=0.7, max_det=300 and the original 101-point independent AP/Bootstrap implementation. This is **not** an official VisDrone challenge evaluation. Consult provenance/training_config_snapshot.json for the recorded settings and environment.

## Source integrity and limitations

The included source of the TRFM block matches the SHA-256 recorded by the original experiments:

`734768547e787c331920ff8436cfb0758f188a39ec619fb918cbbc8be6e7abf2`

The dataset, private draft manuscript, old archive runs, caches, and weights are not redistributed. The public notebook removes manuscript-dependent and legacy-only stages; the original core scientific routines and results are retained. The bundle was checked offline, but the adapted notebook has not yet been run end-to-end on the original GPU. Best checkpoints must be added separately to a GitHub release once verified against the recorded hashes.

## Citation

If you use this code, please cite the accompanying paper; see CITATION.cff. The DOI will be added after publication. NOTICE.md gives the attribution and license of the bundled Ultralytics source.
