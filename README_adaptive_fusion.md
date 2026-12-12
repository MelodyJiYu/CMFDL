# Member 2 — Adaptive SIFT–ORB Fusion

This document supplements Member 1's `README.md`; do not replace that file. Member 2 provides fixed spatial match fusion and an ORB-first guarded policy for **image-level** copy-move detection.

## Environment

```bash
conda activate cmfd
python -c "import cv2,numpy; print(cv2.__version__,numpy.__version__)"
```

Original run: Python 3.10.22, OpenCV 4.13.0, NumPy 2.2.6, macOS arm64, 10 OpenCV threads, RNG seed 42. For a new environment install `opencv-python==4.13.0.92 numpy==2.2.6`. Keep all Python scripts next to `baseline.py` and preserve `data/MICC-F220/` and `results/micc_split.csv`.

## Integration API

```python
import cv2
from adaptive_policy import adaptive_fusion

cv2.setNumThreads(10)
config = dict(early_threshold=0.55, fallback="guarded_fusion",
              min_unique_support=1, fusion_ratio=0.40)
image = cv2.imread("path/to/image.jpg")
if image is None:
    raise ValueError("Cannot read image")
result = adaptive_fusion(image, config)
print(result)
```

Returns `detected` (bool), `route` (`orb_early` or `sift_fallback`), `sift_called` (0/1), `orb_score` and `runtime_s`. The score is not a probability. The adaptive API does not return masks or match coordinates. For a fixed-fusion diagnostic visualization, use `simple_fusion(image)` and `draw_fusion(image, result)` from `adaptive_fusion.py`; do not present that output as the exact adaptive decision evidence.

## Experiment commands (record of completed run)

```bash
python recheck_baselines.py --limit 2
python recheck_baselines.py
python adaptive_fusion.py --limit 2 --threads 10
python evaluate_match_fusion.py --threads 10
python adaptive_policy.py --limit 2 --threads 10
python adaptive_policy.py --threads 10
python member2_finalize.py --stage smoke --threads 10
python member2_finalize.py --stage ablation --threads 10
python member2_finalize.py --stage test --threads 10
```

These commands document the completed experiment, not instructions to overwrite existing evidence. For the existing project, do not rerun calibration, ablation or test. The finalizer refuses to overwrite an existing test directory or existing freeze manifest, and requires matching original environment and code/split hashes. Cross-platform replication should be separately labeled and archived; never bypass checks or mix those timings with original Mac results.

## Files to hand off

| File or directory | Purpose |
|---|---|
| `recheck_baselines.py` | Baseline recheck |
| `adaptive_fusion.py` | Fixed match fusion and visualization |
| `evaluate_match_fusion.py` | Fixed fusion evaluation and failure changes |
| `adaptive_policy.py` | Core adaptive inference and calibration |
| `member2_finalize.py` | Ablation and frozen test |
| `results/member2_adaptive_validation/` | Calibration evidence, parameter search, predictions, summary |
| `results/member2_ablation_validation/` | Ablation predictions, metrics, summary, frozen config |
| `results/member2_frozen_test/` | Test predictions, metrics, summary, frozen config |
| `results/member2_match_fusion_validation/` | Fixed-fusion predictions and change lists |
| `results/member2_validation_recheck/` | Original local baseline recheck |
| `results/member2_fusion_smoke/` | Diagnostic images from fixed fusion |
| `fusion_experiment_log.md` | Full result tables and limitations |
| `adaptive_fusion_methodology.md` | Algorithm, formulas, and Mermaid flowchart |

Include actual local output directories in the team archive (exclude `.venv`, `__pycache__` and duplicate dataset copies). Preserve the original `README.md` and `baseline_experiment_log.md`.

## Main result

On the reserved 63-image partition, adaptive F1 = 96.55% (equal to always-run Simple OR), accuracy = 96.83%, runtime = 69.90 ms/image (vs 84.31 ms), SIFT calls = 45/63 (vs 63/63). This is an observed accuracy–efficiency trade-off on this partition, not a fully blind external benchmark. See experiment log for ablation and caveats.
