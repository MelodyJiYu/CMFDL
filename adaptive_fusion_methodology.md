# Member 2 — Proposed Method and Algorithm Flow

## 1. Method

The proposed method adapts the computation path to ORB evidence rather than dynamically changing descriptor weights. SIFT and ORB descriptors are matched separately using L2 and Hamming distances. Their candidate endpoint coordinates are merged after detecting duplicates in either orientation. Greedy spatial deduplication uses a 3-pixel maximum endpoint distance. Both directions of each retained pair propose a partial affine RANSAC model; the final inlier count counts each undirected pair once based on the smaller directional reprojection error (threshold 3 px). One dominant transformation is fitted.

The ORB heuristic is

`Q = 0.4 min(N/20, 1) + 0.4 R + 0.2 M`

where N is the number of ORB inlier matches, R the ORB inlier ratio, and M = clip(1 − mean Hamming distance among ORB inliers / 256, 0, 1), or 0 if no inliers. Q is a routing score, not a calibrated probability.

Let B be the logical OR of the standalone baseline decisions and F be the fixed fused decision (valid transformation, >=8 unique inlier pairs, inlier ratio >=0.30). Let U_S and U_O be counts of retained fused inliers whose recorded membership is exclusive to SIFT and ORB respectively. The frozen decision rule is:

1. If ORB is positive and Q >=0.55, return positive without SIFT.
2. Otherwise run SIFT and compute F. If B is true, return F.
3. If B is false, return positive only if F is true, fused ratio >=0.40, and min(U_S, U_O) >=1.

The guarded rule can reject a standalone positive and can also rescue jointly missed cases. The 0.40 threshold applies only to rescue cases. The support counts denote detector-exclusive evidence after deduplication, not statistical independence.

## 2. Flowchart

```mermaid
flowchart TD
    A[Input image] --> O[Run ORB and RANSAC]
    O --> Q[Compute ORB confidence Q]
    Q --> G{ORB positive and Q >= 0.55?}
    G -->|Yes| P[Positive: skip SIFT]
    G -->|No| S[Run SIFT]
    S --> M[Merge candidate coordinates and deduplicate]
    M --> R[Refit partial affine RANSAC]
    R --> B{Either standalone baseline positive?}
    B -->|Yes| F[Return fixed fused decision F]
    B -->|No| C{F true, ratio >= 0.40, exclusive support >= 1 each?}
    C -->|Yes| Y[Positive: guarded rescue]
    C -->|No| N[Negative]
    P --> Z[Image-level decision and runtime]
    F --> Z
    Y --> Z
    N --> Z
```

## 3. Supported contributions

- Adaptive computation: skip SIFT when ORB evidence meets the routing rule. Validation ablation: 33.12% fewer SIFT calls, identical aggregate detection metrics versus no early exit.
- Conditional geometric verification: stricter rescue ratio reduced validation false positives from 7 to 4 at unchanged TP.
- Guarded match-level fusion: validation F1 increased from 88.00% to 88.74% versus OR fallback; reserved test F1 tied always-run OR at 96.55% with lower observed runtime.

The additional benefits of the confidence gate and unique-support requirement individually were not demonstrated by validation ablation. Do not claim first-in-literature novelty, statistical significance or pixel-level localization.
