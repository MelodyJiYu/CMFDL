# Copy-Move Forgery Detection — Member 1 Baselines

## 按功能查找

| 功能 | 入口 |
|---|---|
| 基线检测与实验记录 | [检测脚本](baseline.py) · [实验记录](baseline_experiment_log.md) |
| 自适应融合与冻结实验 | [接口说明](README_adaptive_fusion.md) · [方法原理](adaptive_fusion_methodology.md) · [实验记录](fusion_experiment_log.md) |
| 评价、鲁棒性测试与绘图 | [运行说明](README_evaluation.md) · [五方法对照](results/member2_frozen_test/metrics.csv) |
| 单图检测与案例演示 | [运行脚本](demo_detection.py) · [演示命令](README.md#3-preparation-for-testing) |

This module provides **SIFT** and **ORB** baselines for image-level copy-move forgery detection. It is part of the group project **Adaptive SIFT–ORB Fusion for Copy-Move Image Forgery Detection**.

The baseline detects repeated local features **within the same image**, filters matches, and fits one dominant partial affine transformation using RANSAC. Member 2 can reuse the returned match evidence to develop an adaptive fusion method.

> **Scope:** This implementation currently produces an image-level `detected` decision, matching keypoints, and a geometric transformation. It **does not** produce a pixel-level forgery mask or reliably distinguish the original source region from the pasted target.

## 1. Environment

Locally tested on Windows with:

- Python 3.10.10
- OpenCV (`cv2`) 4.13.0
- NumPy 2.2.6
- CPU inference; **no GPU, PyTorch, CUDA, or WSL required**

Check the existing environment without downloading additional packages:

```cmd
python -c "import cv2,numpy; print(cv2.__version__,numpy.__version__); print('SIFT:',hasattr(cv2,'SIFT_create'),'ORB:',hasattr(cv2,'ORB_create'))"
```

Only if missing, install `opencv-python` and `numpy` in the intended Python environment.

## 2. Project files

```text
cv_final/
├── baseline.py                 # Unified SIFT/ORB detection API and CLI
├── export_matches.py           # Exports matching evidence as JSON
├── evaluate_dataset.py         # Runs both baselines on MICC-F220
├── split_dataset.py            # Source-group-aware validation/test split
├── analyze_split.py            # Split-level SIFT/ORB metrics
├── analyze_fusion_baseline.py  # Simple OR / AND baselines
├── analyze_failures.py         # Error-case statistics
├── data/
│   ├── original.png            # Optional synthetic smoke test
│   ├── forged.png              # Optional synthetic smoke test
│   └── MICC-F220/              # Dataset images (not included in code handoff)
└── results/
    ├── micc_full_results.csv
    ├── micc_split.csv
    ├── micc_split_summary.csv
    ├── micc_fusion_baselines.csv
    ├── micc_failure_analysis.csv
    └── ...                    # Optional visualizations and JSON exports
```

Run commands from the `cv_final` project directory. The images and CSV files are separate from the code and need to be present for the corresponding commands to work.

## 3. Quick start

### Test one image

```cmd
python baseline.py --image data/MICC-F220/DSC_1535tamp27.jpg --method sift
python baseline.py --image data/MICC-F220/DSC_1535tamp27.jpg --method orb
```

`--method both` runs both methods. Omitting `--image` runs the synthetic smoke-test images `data/original.png` and `data/forged.png`.

Visualizations are saved under `results/` with names such as `DSC_1535tamp27_sift.png`.

**Debug visualization note:** The original unified `draw_result()` drew inlier matches only if `detected=True`. During failure analysis, Member 1 changed that condition to `if result["inlier_matches"]:` so that valid RANSAC matches are also visible for negative decisions. This change affects drawings only, not the detector decision or reported CSV metrics.

### Python API

```python
import cv2
from baseline import detect_copy_move

image = cv2.imread("data/MICC-F220/DSC_1535tamp27.jpg")
sift_result = detect_copy_move(image, method="sift")
orb_result = detect_copy_move(image, method="orb")

print(sift_result["detected"], sift_result["n_inliers"])
```

The input is a NumPy image in OpenCV BGR format (grayscale is also supported). Methods: `"sift"` or `"orb"`.

Main return fields:

| Field | Meaning |
|---|---|
| `detected` | Image-level Boolean detection decision |
| `keypoints` | OpenCV `KeyPoint` objects |
| `good_matches` | Filtered OpenCV `DMatch` objects |
| `inlier_matches` | RANSAC-confirmed `DMatch` objects |
| `transformation` | 2×3 partial-affine matrix, or `None` |
| `n_keypoints`, `n_good_matches`, `n_inliers` | Counts |
| `inlier_ratio` | RANSAC inliers / filtered matches |
| `runtime_s` | Measured per-image runtime in seconds |

### Export data for adaptive fusion

```cmd
python export_matches.py --image data/MICC-F220/DSC_1535tamp27.jpg
```

The command saves `results/DSC_1535tamp27_matches.json` containing SIFT and ORB statistics, transforms, and arrays of matching point coordinates. Use `--out path\to\output.json` to choose an output file.

The JSON `src` / `dst` coordinate names refer to **match orientation only**; they do **not** identify the original and tampered regions. Even when `detected=False`, matching evidence is retained. The JSON export has been locally verified on `DSC_1535tamp27.jpg` (SIFT: 7 inliers; ORB: 6 inliers), not exhaustively tested on all 220 images.

## 4. Baseline algorithm

1. Extract up to 2,000 SIFT or ORB keypoints.
2. Match descriptors against descriptors from the **same image** (SIFT: L2, ORB: Hamming distance).
3. Exclude identical and nearby points (distance below 40 pixels); use nearest-neighbor ratio test (`0.75`) and one-direction deduplication.
4. Fit one partial affine transformation with RANSAC (reprojection threshold: 3 pixels).
5. Return `detected=True` only if a transform exists, **at least 8 inlier matches** are found, and the inlier ratio is **at least 0.30**.

These are **initial fixed baselines**, not optimized thresholds. A single transform may miss images containing several pasted regions or complex geometric changes. `nfeatures=2000` also means only a limited set of keypoints is considered.

## 5. MICC-F220 dataset and evaluation

The local dataset has **220 JPEG images: 110 authentic and 110 tampered**, with file names such as `CRW_4853_scale.jpg` and `CRW_4853tamp132.jpg`. The current scripts infer image-level labels from the substring `tamp`. Member 1 verified the 110/110 counts.

The dataset is split by inferred original-image group, so files such as `CRW_4853_scale.jpg` and `CRW_4853tamp*.jpg` remain in the same partition:

| Split | Authentic | Tampered | Total |
|---|---:|---:|---:|
| Validation | 77 | 80 | 157 |
| Test | 33 | 30 | 63 |

Group IDs were inferred from file names (110 groups, none lacking an authentic counterpart, no group-ID overlap). This is not an image-by-image forensic verification of group provenance.

Run evaluation commands:

```cmd
python evaluate_dataset.py             # 10-image smoke test
python evaluate_dataset.py --all       # Full 220-image baseline
python split_dataset.py               # Create grouped split CSV (seed 42)
python analyze_split.py               # Summarize SIFT/ORB on the split
python analyze_fusion_baseline.py     # OR/AND decision-level baselines
python analyze_failures.py            # List and categorize failed cases
```

`split_dataset.py` is randomized with seed 42; keep `results/micc_split.csv` fixed for reproducible comparisons. `analyze_split.py` and fusion analysis use the **already saved** `micc_full_results.csv`, without rerunning feature extraction.

**Research integrity:** The full dataset was explored before the split was formalized; hence this test partition is not a fully untouched blind test. For model selection, use the validation partition only. Report fixed test results transparently, and consider a genuinely external dataset for confirmation.

## 6. Baseline results (MICC-F220)

All values below are from Member 1's local runs using default thresholds (`min_inliers=8`, `min_ratio=0.30`).

| Split | Method | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| Validation (157) | SIFT | 85.35% | 95.24% | 75.00% | 83.92% |
| Validation (157) | ORB | 84.71% | 100.00% | 70.00% | 82.35% |
| Validation (157) | OR fusion | 86.62% | 95.38% | 77.50% | 85.52% |
| Validation (157) | AND fusion | 83.44% | 100.00% | 67.50% | 80.60% |
| Test (63) | SIFT | 88.89% | 100.00% | 76.67% | 86.79% |
| Test (63) | ORB | 77.78% | 100.00% | 53.33% | 69.57% |
| Test (63) | OR fusion | 96.83% | 100.00% | 93.33% | 96.55% |
| Test (63) | AND fusion | 69.84% | 100.00% | 36.67% | 53.66% |

**OR/AND fusion here means a Boolean combination of existing image-level predictions**, not the proposed adaptive keypoint/matching fusion algorithm. It is a comparator, not the project's innovation result. Simple OR fusion requires both baselines to be run, so its end-to-end runtime is not the runtime of one algorithm.

See `baseline_experiment_log.md` for error analyses, timings, caveats, and the full original 220-image confusion matrices.

## 7. Notes for Member 2 and Member 3

- **Member 2:** Start with `detect_copy_move()` or exported JSON. Compare against SIFT, ORB, simple OR and simple AND; tune fusion rules only on validation. Check whether independently estimated transformations are geometrically consistent and whether both methods support the same *spatial pair*, not merely similar matrix numbers.
- **Member 3:** Use `micc_split.csv` for the fixed split; `micc_full_results.csv` for image-level predictions; `micc_fusion_baselines.csv` for simple fusion outputs. Image-level Precision/Recall/F1 are supported. Pixel-level IoU and localization metrics require an additional predicted region mask and suitable ground truth, which this version does not provide.

## 8. Known limitations

- Fixed thresholds and one dominant geometric transformation.
- Repetitive architectural patterns or natural duplicate objects may cause false matches.
- Weak-texture or heavily transformed copies can yield too few inliers.
- Detection does not prove which region was pasted, and is not a full manipulation localization method.
- Only limited local smoke tests were used before the MICC-F220 study.
- Full-dataset exploration and an individual test-set failure case were inspected before final method design; future claims of strictly blind evaluation need a new held-out source.

