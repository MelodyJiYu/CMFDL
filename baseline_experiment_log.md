# Member 1 — Baseline Implementation and Experiment Log

**Project:** Adaptive SIFT–ORB Fusion for Copy-Move Image Forgery Detection  
**Role:** Member 1 — Dataset Preparation, SIFT/ORB Baselines and Initial Evaluation  
**Date:** 8 December 2026  
**Stage:** Completed initial baseline development and MICC-F220 exploratory evaluation; adaptive fusion is not yet implemented here.

## 1. Objectives and deliverables

Member 1 implemented a reusable SIFT/ORB baseline for identifying potential copy-move manipulation within an image, performed initial validation, prepared the MICC-F220 dataset, defined a group-aware validation/test split, and exported geometric matching evidence for the adaptive fusion module.

**Implemented artifacts:**

- `baseline.py`: SIFT/ORB feature extraction, image self-matching, ratio filtering, RANSAC, image-level decision and optional visualization.
- `export_matches.py`: JSON export of match pairs, inlier pairs, geometric transforms and statistics.
- `evaluate_dataset.py`: Batch evaluation and per-image result CSV.
- `split_dataset.py`: Scene/group-level validation/test split without copying images.
- `analyze_split.py`, `analyze_fusion_baseline.py`, `analyze_failures.py`: Metric reporting, simple prediction-level fusion and error analysis.

## 2. Environment and implementation

- Windows; Python 3.10.10; OpenCV 4.13.0; NumPy 2.2.6.
- CPU only; no PyTorch, GPU toolkit or additional dataset-processing frameworks required.
- Keypoint budget: 2,000 per image per algorithm.
- SIFT descriptor matching with L2 distance; ORB with Hamming distance.
- Self-matching: exclude same keypoint, reject matches closer than 40 px, nearest-neighbor ratio threshold of 0.75, and remove one direction of symmetric pairs.
- Geometry: `cv2.estimateAffinePartial2D()` with RANSAC and a 3-pixel reprojection threshold.
- Initial detection decision: `n_inliers >= 8` **and** `inlier_ratio >= 0.30` with a valid estimated transformation.

These parameter choices are initial baseline settings and were **not optimized on a held-out validation set**.

## 3. Initial functionality tests

### 3.1 Synthetic copy-move image

An artificial 512×512 test image was constructed by copying a textured patch from `(80, 80)` to `(320, 300)`; the true shift was `(240, 220)` pixels. A binary mask of the pasted area was created for debugging.

| Method | Keypoints | Good matches | RANSAC inliers | Estimated translation parameters |
|---|---:|---:|---:|---|
| SIFT | 208 | 100 | 100 | approx. (239.979, 219.902) |
| ORB | 1,748 | 484 | 273 | approx. (240.213, 220.203) |

Both methods detected the tampered synthetic image and rejected its corresponding authentic image. The 100% SIFT inlier ratio on this one synthetic sample is **not** a dataset-level accuracy score.

### 3.2 Real street-image copy-move test

A real photograph with a repeated-window building facade was used. A 200×120 rectangular region containing a vehicle and surrounding pixels was pasted at another location; the true translation was `(220, 160)` pixels.

| Method | Authentic decision | Tampered decision | Tampered inliers | Tampered inlier ratio | Estimated translation parameters |
|---|---|---|---:|---:|---|
| SIFT | No detection | Detected | 69 | 40.6% | approx. (220.002, 160.009) |
| ORB | No detection | Detected | 71 | 46.1% | approx. (219.890, 162.433) |

Both methods gave the expected image-level labels in this small local test. Repeated windows generated candidate matches in the authentic image but did not pass the final decision rule. Affine translation parameters alone should not be interpreted as the per-pixel localization error, especially when the matrix also includes rotation or scale.

## 4. MICC-F220 dataset

The downloaded/extracted local directory `data/MICC-F220/` contained:

- 110 authentic JPEG images.
- 110 tampered JPEG images.
- 220 images total.

The current scripts infer image-level ground-truth labels from file names containing `tamp`. Common source stems, such as `CRW_4853`, link authentic images with their multiple tampered variants. The grouping audit found **110 source IDs, 0 groups without an authentic image, and 0 overlapping source IDs** across partitions.

| Partition | Authentic | Tampered | Total |
|---|---:|---:|---:|
| Validation | 77 | 80 | 157 |
| Test | 33 | 30 | 63 |

The split is group-aware and reproducible using seed 42. This is a **file-name-derived provenance grouping**, not manually verified at the pixel level. The entire dataset was explored before the formal split; therefore the test partition is not fully blind, and a new external dataset would strengthen generalization claims.

## 5. Full-dataset unoptimized baselines

The following results were obtained from one run on all 220 MICC-F220 images before later group-based analyses:

| Metric | SIFT | ORB |
|---|---:|---:|
| Accuracy | 86.36% | 82.73% |
| Precision | 96.51% | 100.00% |
| Recall | 75.45% | 65.45% |
| F1-score | 84.69% | 79.12% |
| True positives (TP) | 83 | 72 |
| True negatives (TN) | 107 | 110 |
| False positives (FP) | 3 | 0 |
| False negatives (FN) | 27 | 38 |

These are exploratory baseline results for the current parameter choices, **not** optimized model performance.

### 5.1 Prediction complementarity (all 220 images)

| Outcome | Images |
|---|---:|
| Both correct | 172 |
| Only SIFT correct | 18 |
| Only ORB correct | 10 |
| Both incorrect | 20 |

Among the **110 tampered images**, 65 were found by both methods, 18 only by SIFT, 7 only by ORB, and 20 by neither. Among the **110 authentic images**, 107 were correctly rejected by both and the remaining 3 were correctly rejected only by ORB.

This indicates potential complementarity, but does not guarantee that any learned or adaptive fusion strategy will outperform the baselines.

## 6. Split-level performance

| Split | Method | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| Validation (157) | SIFT | 85.35% | 95.24% | 75.00% | 83.92% |
| Validation (157) | ORB | 84.71% | 100.00% | 70.00% | 82.35% |
| Validation (157) | Simple OR | 86.62% | 95.38% | 77.50% | 85.52% |
| Validation (157) | Simple AND | 83.44% | 100.00% | 67.50% | 80.60% |
| Test (63) | SIFT | 88.89% | 100.00% | 76.67% | 86.79% |
| Test (63) | ORB | 77.78% | 100.00% | 53.33% | 69.57% |
| Test (63) | Simple OR | 96.83% | 100.00% | 93.33% | 96.55% |
| Test (63) | Simple AND | 69.84% | 100.00% | 36.67% | 53.66% |

**Important distinction:** Simple OR/AND are logical combinations of existing `detected` labels. They are **not** the team's proposed adaptive feature fusion. The exceptionally high simple-OR test F1 is specific to this 63-image partition and should not be generalized without additional evaluation. In particular, validation and test results differ substantially.

### 6.1 Runtime measurements

The CSV analysis reported mean runtimes:

| Method | Validation | Test |
|---|---:|---:|
| SIFT | 0.0708 s/image | 0.0683 s/image |
| ORB | 0.0400 s/image | 0.0381 s/image |

These are local measurements under the existing implementation, not a standardized multi-run speed benchmark. A sequential simple OR fusion must run both algorithms; its computation cannot be equated to the standalone ORB timing.

### 6.2 Test confusion matrices

| Method | TP | TN | FP | FN |
|---|---:|---:|---:|---:|
| SIFT | 23 | 33 | 0 | 7 |
| ORB | 16 | 33 | 0 | 14 |
| Simple OR | 28 | 33 | 0 | 2 |
| Simple AND | 11 | 33 | 0 | 19 |

## 7. Failure-case analysis

Across 110 tampered images, both algorithms missed 20 examples (18 in validation, 2 in test).

| Immediate rejection reason among joint misses | SIFT | ORB |
|---|---:|---:|
| Both inlier count and ratio insufficient | 7 | 12 |
| Inlier count only insufficient | 12 | 6 |
| Inlier ratio only insufficient | 1 | 2 |

These categories identify which **decision thresholds** failed, not necessarily the root cause. Weak or repeated image features, matching ambiguity, insufficient keypoint coverage, and errors in geometry estimation may also contribute.

### 7.1 Validation example: `DSC_1535tamp27.jpg`

A waterfront photograph with sailboats. Both SIFT and ORB matched spatially similar sailboat-related regions, but neither passed the image-level threshold.

| Statistic | SIFT | ORB |
|---|---:|---:|
| Good matches | 28 | 11 |
| RANSAC inliers | 7 | 6 |
| Inlier ratio | 25.0% | 54.55% |
| Decision | Not detected | Not detected |

SIFT estimated a partial affine matrix near `[[1.2028, -0.0079, -694.51], [0.0079, 1.2028, -58.58]]`; ORB estimated `[[1.2241, 0.0254, -720.99], [-0.0254, 1.2241, -43.13]]`.

The visualized inlier pairs occur in broadly corresponding left/right regions. Their agreement suggests a hypothesis for Member 2: **evaluate whether spatial and geometric agreement can rescue low-evidence cases**. It is not proof that both methods identified the ground-truth forgery, and the inlier counts cannot simply be added without deduplication and renewed geometric verification.

### 7.2 Previously inspected test example: `CRW_4901_JFRtamp132.jpg`

| Statistic | SIFT | ORB |
|---|---:|---:|
| Good matches | 29 | 56 |
| RANSAC inliers | 7 | 16 |
| Inlier ratio | 24.1% | 28.6% |
| Decision | Not detected | Not detected |

Both matched a similar pair of framed-photo regions and estimated approximately 20° rotations. This was an **exploratory inspection of an image in the test partition**. It should not be used to choose thresholds or fusion rules; additional unseen data will be needed for stronger claims of generalization.

### 7.3 Second jointly missed test example

`CRW_4901_JFRtamp27.jpg`: SIFT 9 inliers / 28.1%; ORB 11 inliers / 28.2%. Both passed the count threshold but failed the fixed 30% inlier-ratio threshold. Again, thresholds failing do not by themselves prove that the underlying matching geometry is correct.

## 8. Data output and integration

Member 2 can either import:

```python
from baseline import detect_copy_move
result = detect_copy_move(image, method="sift")
```

or run:

```cmd
python export_matches.py --image data/MICC-F220/DSC_1535tamp27.jpg
```

The JSON has `methods.sift` and `methods.orb` objects with a Boolean result, match counts, inlier ratios, transformation matrices and coordinate pairs for all filtered matches and RANSAC inliers. The words `src` and `dst` indicate match endpoints, **not** confirmed copy source versus pasted destination. This export was locally verified for the validation example above, but not batch-validated across every image.

For independent comparisons, use the fixed `results/micc_split.csv`. Do not change the published baseline CSV predictions after inspecting outcomes; if re-running with different settings, save outputs under new filenames and record the changed parameters.

## 9. Known limitations and next steps

1. Current output is image-level detection plus point correspondences; **pixel-level IoU requires region localization and mask outputs**.
2. Fixed 8-inlier / 30%-ratio criteria are baseline heuristics, not validated optimums.
3. One dominant RANSAC transformation may miss multiple copies or more complex edits.
4. Similar natural objects can create false matches; matching geometry needs independent scrutiny.
5. Although the split avoids identical inferred source groups crossing partitions, the dataset was already explored before splitting, so a fresh external dataset is preferable for a truly untouched final test.
6. Member 2 should use validation data to build and assess the adaptive strategy, and compare against SIFT, ORB and simple OR/AND baselines; report any additional runtime cost.
7. Member 3 should reuse the dataset labels and saved per-image predictions, verify metric calculations, and avoid describing the image-level result as pixel-level localization performance.

## 10. Conclusion

The baseline implementation and dataset/evaluation workflow are operational. On MICC-F220, SIFT generally achieved better recall than ORB, while ORB avoided all false positives in the observed runs. Their errors were partly complementary: simple decision-level OR fusion increased recall, but the planned adaptive method remains unimplemented and unvalidated. Failure-case inspection suggests that matching evidence can exist below fixed detection thresholds. This provides a concrete, testable direction for further work without claiming a performance improvement that has not yet been experimentally demonstrated.
