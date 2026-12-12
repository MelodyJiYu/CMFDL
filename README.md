# CMFDL — Adaptive SIFT–ORB Copy-Move Forgery Detection

CMFDL detects duplicated content within a single image. It runs ORB first and uses a validation-selected routing rule to decide when to run SIFT and verify the combined matches. The detector returns an image-level decision, the execution route, the ORB score, the SIFT call flag and elapsed inference time.

## 1. Requirements: software

The archived experiment used macOS on Apple Silicon, Python 3.10.22, OpenCV 4.13.0, NumPy 2.2.6 and 10 OpenCV CPU threads. The Python implementation runs on CPU. Matplotlib is used for experiment figures.

Run from a terminal with Python 3.10 or 3.12:

```bash
git clone https://github.com/MelodyJiYu/CMFDL.git
cd CMFDL
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. On macOS or Linux, use `python3` for the environment creation command if needed.

## 2. Pretrained models

The released model is a classical feature detector with a calibrated fusion policy. All parameters needed for inference ship in the repository. The test command reads the `config` section of the [frozen parameter file](results/member2_frozen_test/frozen_config.json). The same file records the original software versions and SHA-256 checksums. SIFT and ORB use OpenCV implementations and require no neural-network checkpoint.

| Frozen parameter | Value | Role |
|---|---|---|
| early_threshold | 0.55 | Accept an ORB-positive detection early when its score reaches this value |
| fallback | guarded_fusion | Run SIFT and verify the combined matches on the remaining images |
| min_unique_support | 1 | Require at least one exclusive inlier from each detector when rescuing a joint miss |
| fusion_ratio | 0.40 | Minimum fused inlier ratio for that rescue branch |

The policy was selected using 157 MICC-F220 validation images and frozen before the reserved test evaluation. [Algorithm and decision rules](adaptive_fusion_methodology.md) · [Validation parameter search](results/member2_adaptive_validation/parameter_search.csv)

## 3. Preparation for testing

**Quick test without downloading a dataset.** Generate a synthetic original and a forged copy, then run the frozen detector on each:

```bash
python make_test_image.py
python test_detector.py --image data/original.png
python test_detector.py --image data/forged.png
```

Expected decisions for this example are `false` and `true`, respectively. Substitute any local image path to test your own file. The command prints JSON. To view matching evidence and the execution route in an offline HTML page, run:

```bash
python demo_detection.py data/original.png data/forged.png --out outputs/demo.html
```

**Reserved test split.** Obtain MICC-F220 from the [dataset authors](https://github.com/lambertoballan/sift-forensic#datasets). Extract the JPEGs directly into `data/MICC-F220/`, preserving filenames. The following command uses the 63 test entries in the [published split](results/micc_split.csv). It prints metrics and saves a new per-image CSV. Choose an unused output filename on subsequent runs.

```bash
python test_detector.py --test-dir data/MICC-F220 --output outputs/test_predictions.csv
```

**Verify archived results.** This command checks frozen-file hashes and recalculates the archived metrics from predictions. It works without the image dataset:

```bash
python evaluation.py
```

## Results on the 63-image reserved split

| Method | Accuracy | Precision | Recall | F1 | Mean ms/image | SIFT calls |
|---|---:|---:|---:|---:|---:|---:|
| Simple OR (always runs both detectors) | 96.83% | 100% | 93.33% | 96.55% | 84.31 | 63 |
| Frozen adaptive policy | 96.83% | 100% | 93.33% | 96.55% | 69.90 | 45 |

Both methods detected 28 of 30 forged images and correctly classified all 33 authentic images. On this split the adaptive policy made 18 fewer SIFT calls and reduced mean runtime by 17.09%. Timings come from a single measurement pass on the same device and exclude image loading. [Archived metrics](results/member2_frozen_test/metrics.csv) · [Per-image results](results/member2_frozen_test/predictions.csv) · [Experiment notes](fusion_experiment_log.md)
