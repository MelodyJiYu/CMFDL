"""Export SIFT/ORB copy-move matching evidence for downstream fusion.

Requires baseline.py, OpenCV and NumPy already in the project.
Only exports requested images; does not copy images or install anything.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from baseline import detect_copy_move


def match_to_dict(match, keypoints):
    p1 = keypoints[match.queryIdx].pt
    p2 = keypoints[match.trainIdx].pt
    return {
        "src": [round(float(p1[0]), 3), round(float(p1[1]), 3)],
        "dst": [round(float(p2[0]), 3), round(float(p2[1]), 3)],
        "distance": round(float(match.distance), 4),
    }


def export_method(image, method):
    result = detect_copy_move(image, method=method)
    keypoints = result["keypoints"]
    matrix = result["transformation"]
    return {
        "method": method,
        "detected": bool(result["detected"]),
        "n_keypoints": int(result["n_keypoints"]),
        "n_good_matches": int(result["n_good_matches"]),
        "n_inliers": int(result["n_inliers"]),
        "inlier_ratio": round(float(result["inlier_ratio"]), 6),
        "runtime_s": round(float(result["runtime_s"]), 6),
        "transformation": matrix.tolist() if matrix is not None else None,
        "inlier_matches": [match_to_dict(m, keypoints) for m in result["inlier_matches"]],
        # For future debugging/fusion; not necessarily geometrically valid.
        "good_matches": [match_to_dict(m, keypoints) for m in result["good_matches"]],
    }


def main():
    parser = argparse.ArgumentParser(description="Export SIFT/ORB copy-move matches")
    parser.add_argument("--image", type=Path, required=True, help="Image path")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"Cannot read image: {args.image}")

    output = {
        "image": args.image.name,
        "image_size": {"width": int(image.shape[1]), "height": int(image.shape[0])},
        "baseline_config": {
            "min_inliers": 8,
            "min_ratio": 0.30,
            "note": "Detection thresholds are defaults in the current baseline.py; verify if changed.",
        },
        "methods": {
            method: export_method(image, method)
            for method in ("sift", "orb")
        },
    }

    out = args.out or Path("results") / f"{args.image.stem}_matches.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, result in output["methods"].items():
        print(f"{name.upper()}: detected={result['detected']}, "
              f"inliers={result['n_inliers']}, ratio={result['inlier_ratio']:.3f}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
