import argparse
import time
from pathlib import Path

import cv2
import numpy as np


METHODS = {
    "sift": (cv2.SIFT_create, cv2.NORM_L2),
    "orb": (cv2.ORB_create, cv2.NORM_HAMMING),
}


def detect_copy_move(image, method="sift", min_inliers=8, min_ratio=0.30):
    """Detect one dominant copy-move transformation in a BGR or grayscale image."""
    method = method.lower()
    if method not in METHODS:
        raise ValueError("method must be 'sift' or 'orb'")
    if image is None:
        raise ValueError("image is empty")

    start = time.perf_counter()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    create_detector, norm = METHODS[method]
    detector = create_detector(nfeatures=2000)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    keypoints = keypoints or []
    matches = []
    inlier_matches = []
    matrix = None

    if descriptors is not None and len(keypoints) >= 3:
        matcher = cv2.BFMatcher(norm)
        # k=8 because each point matches itself and nearby features first.
        knn_matches = matcher.knnMatch(descriptors, descriptors, k=min(8, len(keypoints)))
        for neighbors in knn_matches:
            valid = []
            for m in neighbors:
                if m.queryIdx == m.trainIdx:
                    continue
                p1 = np.asarray(keypoints[m.queryIdx].pt)
                p2 = np.asarray(keypoints[m.trainIdx].pt)
                if np.linalg.norm(p1 - p2) < 40:
                    continue
                valid.append(m)
            if len(valid) < 2:
                continue
            best, second = valid[:2]
            if best.distance < 0.75 * second.distance and best.queryIdx < best.trainIdx:
                matches.append(best)

        if len(matches) >= 3:
            src = np.float32([keypoints[m.queryIdx].pt for m in matches])
            dst = np.float32([keypoints[m.trainIdx].pt for m in matches])
            matrix, inlier_mask = cv2.estimateAffinePartial2D(
                src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0
            )
            if matrix is not None and inlier_mask is not None:
                inlier_matches = [m for m, keep in zip(matches, inlier_mask.ravel()) if keep]

    inlier_ratio = len(inlier_matches) / len(matches) if matches else 0.0
    # Simple starting rule only; tune on validation data, not test data.
    detected = bool(
        matrix is not None
        and len(inlier_matches) >= min_inliers
        and inlier_ratio >= min_ratio
    )
    return {
        "method": method,
        "detected": detected,
        "keypoints": keypoints,
        "good_matches": matches,
        "inlier_matches": inlier_matches,
        "transformation": matrix,
        "n_keypoints": len(keypoints),
        "n_good_matches": len(matches),
        "n_inliers": len(inlier_matches),
        "inlier_ratio": inlier_ratio,
        "runtime_s": time.perf_counter() - start,
    }


def draw_result(image, result):
    out = image.copy()
    if result["inlier_matches"]:
        keypoints = result["keypoints"]
        for m in result["inlier_matches"]:
            p1 = tuple(np.rint(keypoints[m.queryIdx].pt).astype(int))
            p2 = tuple(np.rint(keypoints[m.trainIdx].pt).astype(int))
            cv2.circle(out, p1, 3, (0, 255, 0), -1)
            cv2.circle(out, p2, 3, (0, 0, 255), -1)
            cv2.line(out, p1, p2, (255, 0, 0), 1)
    label = f"{result['method'].upper()} - {'DETECTED' if result['detected'] else 'NOT DETECTED'}"
    cv2.putText(out, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out


def run(image_path, method, output_dir):
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"[SKIP] Cannot read: {image_path}")
        return
    result = detect_copy_move(image, method)
    path = output_dir / f"{image_path.stem}_{method}.png"
    cv2.imwrite(str(path), draw_result(image, result))
    print(f"{image_path.name} / {method.upper()} | detected={result['detected']} | "
          f"keypoints={result['n_keypoints']} | matches={result['n_good_matches']} | "
          f"inliers={result['n_inliers']} | ratio={result['inlier_ratio']:.2f} | "
          f"time={result['runtime_s']:.3f}s")
    print(f"  matrix={None if result['transformation'] is None else result['transformation'].tolist()}")
    print(f"  saved={path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--method", choices=["sift", "orb", "both"], default="both")
    args = parser.parse_args()
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)
    paths = [args.image] if args.image else [Path("data/original.png"), Path("data/forged.png")]
    methods = ["sift", "orb"] if args.method == "both" else [args.method]
    for path in paths:
        for method in methods:
            run(path, method, output_dir)
