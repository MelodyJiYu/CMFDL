# Member 2 — Adaptive Fusion Implementation and Experiment Log

**Project:** Adaptive SIFT–ORB Fusion for Copy-Move Image Forgery Detection  
**Role:** Member 2 (B) — Match-Level Fusion, Adaptive Routing and Experimental Validation  
**Date:** 9 December 2026  
**Stage:** Frozen-policy evaluation completed; documentation and integration handoff.

## 1. Objectives and deliverables

Member 2 reused Member 1's `baseline.py` and original group-aware MICC-F220 split, implemented fixed spatial match fusion and an ORB-first adaptive policy, selected parameters on validation, conducted ablation experiments, and evaluated the frozen policy on the reserved test partition.

- `recheck_baselines.py`: local baseline recheck.
- `adaptive_fusion.py`: fixed coordinate-level fusion and match visualization.
- `evaluate_match_fusion.py`: validation evaluation and changes relative to Simple OR.
- `adaptive_policy.py`: heuristic confidence, routing, guarded fallback, validation parameter search and timing.
- `member2_finalize.py`: frozen-policy ablation and reserved test evaluation.
- `README_adaptive_fusion.md` and `adaptive_fusion_methodology.md`: reproduction and integration instructions, algorithm description.

## 2. Environment and data protocol

- Apple Silicon macOS 26.0.1 (arm64); Python 3.10.22; OpenCV 4.13.0 (`opencv-python==4.13.0.92`); NumPy 2.2.6.
- CPU; OpenCV threads = 10; RNG seed = 42, reset at relevant detection calls.
- Original `results/micc_split.csv` retained: validation 157 (80 tampered, 77 authentic); test 63 (30 tampered, 33 authentic). Filename-derived source groups are disjoint across partitions.
- All Member 2 parameter selection used validation only. Member 1 had explored the full dataset and inspected test examples before final method design, so this is a reserved-partition evaluation, not a fully blind external test.
- Timing in the adaptive validation and frozen test runs uses separate method executions, warm-up and rotated method order; image loading and visualization are excluded. One timed pass per method, not a repeated benchmark. Simple OR always executes both detectors; it is not a short-circuit OR comparator.
- Local baseline predictions differ from Member 1's Windows runs; use the same-pass Mac values for final comparisons rather than mixing platforms or timing batches.

## 3. Development and fixed match fusion

The first two-image baseline smoke test contained only authentic images; its F1 of zero is not a meaningful estimate of detection performance. Full validation recheck: SIFT F1 88.00%, ORB F1 80.88%, Simple OR F1 88.00%, Simple AND F1 80.88%.

Fixed match fusion extracts candidate endpoint coordinates from the baseline results, merges pairs within 3 pixels at both endpoints (including reversed order), tracks detector membership, and refits a single partial affine transformation with RANSAC. Final inliers count each undirected pair once. The initial decision uses at least 8 inliers and ratio at least 0.30; reprojection threshold is 3 pixels.

Four balanced smoke images yielded 4/4 correct for SIFT and fixed fusion, and 2/4 for ORB. For `CRW_4853tamp1.jpg`, 18 SIFT + 10 ORB pairs were reduced to 25 unique pairs, with 10 inliers and ratio 0.40. SIFT already detected this sample on the Mac; it is not a rescued case relative to SIFT.

Full validation fixed fusion: TP 69, FP 7, FN 11, TN 70, F1 88.46%. Relative to Simple OR, it rescued 3 false negatives, added no false negatives, added 4 false positives and removed 1 false positive. This motivated stricter conditional verification and adaptive routing.

## 4. Adaptive policy and configuration selection

ORB runs first. The confidence score is `Q = 0.4*min(N/20,1) + 0.4*R + 0.2*M`, where N is ORB inlier count, R is ORB inlier ratio and M is clipped `1 - mean(inlier Hamming distances)/256` (0 when no inliers). Q is a heuristic, not a calibrated probability.

An ORB positive with Q >= 0.55 exits immediately. Otherwise SIFT runs and candidate matches are fused. In the selected `guarded_fusion` fallback, if either baseline is positive, the final decision follows the fixed match fusion decision (8 inliers and 0.30 ratio); this can reject a baseline positive. If both baselines are negative, a rescue additionally requires fused ratio >= 0.40 and at least one unique inlier from each detector. See `adaptive_fusion_methodology.md` for exact branch logic.

Validation search covered 52 configurations, using thresholds None/0.55/0.70/0.85, OR fallback or guarded union/fusion, support minima 1/2/3 and ratios 0.30/0.40. Selection: recall >= SIFT; maximize F1; minimize SIFT invocation; maximize precision; stable ordering breaks remaining ties. Threshold 0 and zero unique support were evaluated later as ablations, not part of this search grid.

Selected configuration: `early_threshold=0.55`, `fallback=guarded_fusion`, `min_unique_support=1`, `fusion_ratio=0.40`. Calibration-to-execution mismatches: 0.

### 4.1 Validation comparison (157 images; same timing pass)

| Method | Accuracy | Precision | Recall | F1 | TP | FP | FN | TN | Mean time (ms) | SIFT calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SIFT-only | 88.54% | 94.29% | 82.50% | 88.00% | 66 | 4 | 14 | 73 | 58.19 | 157 |
| ORB-only | 83.44% | 98.21% | 68.75% | 80.88% | 55 | 1 | 25 | 76 | 31.69 | 0 |
| Simple OR | 88.54% | 94.29% | 82.50% | 88.00% | 66 | 4 | 14 | 73 | 88.85 | 157 |
| Fixed match-level fusion | 88.54% | 90.79% | 86.25% | 88.46% | 69 | 7 | 11 | 70 | 90.57 | 157 |
| Full adaptive | 89.17% | 94.37% | 83.75% | 88.74% | 67 | 4 | 13 | 73 | 71.97 | 105 |

Adaptive vs always-run Simple OR: F1 +0.74 percentage points; mean runtime -19.00%; 52 of 157 SIFT calls avoided (33.12%). Relative to fixed match fusion, adaptive reduced FP from 7 to 4 but also reduced TP from 69 to 67. This is a trade-off, not an improvement in every metric.

## 5. Ablation study (validation, 157 images)

| Method | Accuracy | Precision | Recall | F1 | TP | FP | FN | TN | Mean time (ms) | SIFT calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full adaptive | 89.17% | 94.37% | 83.75% | 88.74% | 67 | 4 | 13 | 73 | 72.06 | 105 |
| No early exit | 89.17% | 94.37% | 83.75% | 88.74% | 67 | 4 | 13 | 73 | 89.68 | 157 |
| No confidence gate | 89.17% | 94.37% | 83.75% | 88.74% | 67 | 4 | 13 | 73 | 70.51 | 101 |
| No unique support | 89.17% | 94.37% | 83.75% | 88.74% | 67 | 4 | 13 | 73 | 71.77 | 105 |
| Relaxed fusion ratio | 87.26% | 90.54% | 83.75% | 87.01% | 67 | 7 | 13 | 70 | 72.04 | 105 |
| OR fallback | 88.54% | 94.29% | 82.50% | 88.00% | 66 | 4 | 14 | 73 | 71.91 | 105 |

- Early exit: same aggregate detection metrics; SIFT calls 157 -> 105, runtime -19.65% compared with no early exit.
- Confidence gate: disabling the threshold (accepting any ORB positive for early exit) yielded identical aggregate metrics and four fewer SIFT calls; additional benefit of the confidence threshold was not established.
- Unique support: removing the minimum unique support requirement did not change aggregate metrics; independent benefit was not established.
- Conditional ratio: reducing the rescue threshold from 0.40 to 0.30 increased FP from 4 to 7 without increasing TP; F1 fell from 88.74% to 87.01%.
- Guarded fusion fallback vs OR fallback: one extra TP and unchanged FP in validation, F1 +0.74 percentage points.

The full candidate was retained as planned, rather than reselecting it after ablation. Validation replay mismatches = 0 (labels, adaptive decisions and SIFT call indicators). The freeze manifest records code/split hashes, environment and development output hashes. The successful subsequent test run indicates the script's freeze checks passed; the actual manifest file must be retained for audit.

## 6. Reserved test evaluation (63 images)

| Method | Accuracy | Precision | Recall | F1 | TP | FP | FN | TN | Mean time (ms) | SIFT calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SIFT-only | 88.89% | 100.00% | 76.67% | 86.79% | 23 | 0 | 7 | 33 | 53.47 | 63 |
| ORB-only | 80.95% | 100.00% | 60.00% | 75.00% | 18 | 0 | 12 | 33 | 30.55 | 0 |
| Simple OR | 96.83% | 100.00% | 93.33% | 96.55% | 28 | 0 | 2 | 33 | 84.31 | 63 |
| Fixed match-level fusion | 84.13% | 100.00% | 66.67% | 80.00% | 20 | 0 | 10 | 33 | 85.27 | 63 |
| Full adaptive | 96.83% | 100.00% | 93.33% | 96.55% | 28 | 0 | 2 | 33 | 69.90 | 45 |

The frozen adaptive method tied the always-run Simple OR comparator in aggregate F1 (96.55%), accuracy (96.83%), precision (100%) and recall (93.33%). It reduced mean runtime from 84.31 to 69.90 ms (17.09%) and SIFT calls from 63 to 45 (28.57% avoided). The observed F1 gain versus SIFT-only was 9.76 percentage points, and versus ORB-only 21.55 percentage points. Adaptive is slower than either single detector. Fixed match fusion alone performed poorly on the reserved test partition (F1 80.00%); the results support a conditional approach rather than unconditional merging.

No additional recall benefit over Simple OR was observed in the test aggregate. There were 2 false negatives and 0 false positives among 30 tampered and 33 authentic images. Equal aggregate confusion matrices do not establish identical per-image predictions: compare the actual local `predictions.csv` before making a case-level claim.

## 7. Limitations and next steps

- Small, previously explored dataset; no external blind dataset or confidence intervals. Differences are descriptive, not statistically established generalization improvements.
- Runtime comparisons are single-pass local CPU measurements. No claim of speed superiority over optimized short-circuit OR or single detectors. A short-circuit OR and repeated timing would strengthen future comparison; do not tune the frozen model on these test results.
- The confidence and unique-support modules did not demonstrate independent gains in validation ablations.
- One dominant partial affine model; possible failures on multiple copied regions, repetitive patterns and weak texture. Match visualizations are sparse evidence, not pixel-level segmentation or proof of source/destination direction. No IoU results.
- Dedicated rotation, scaling and JPEG stress tests were not performed in Member 2's supplied run; these are optional future work, not completed experiments.

## 8. Handoff and provenance

Member 3 should use the Mac same-pass validation and frozen test summaries for unified figures. Preserve the original Member 1 logs separately. Use `results/member2_adaptive_validation/`, `results/member2_ablation_validation/` and `results/member2_frozen_test/` with their local predictions and configuration files. Do not modify frozen code or overwrite test outputs.

This document transcribes aggregate metrics from Member 2's supplied terminal log (`Pasted text(2).txt`) and describes the inspected Python source. The local per-image CSV files and frozen manifest were not included in the supplied terminal log; this document does not fabricate their content or identify the two test misses by filename.
