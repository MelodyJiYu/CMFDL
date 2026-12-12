"""Member B: fixed match-level SIFT/ORB fusion (development v1).

This is the always-run comparison method, not yet adaptive.
The original baseline.py remains unchanged.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from baseline import detect_copy_move


def extract_pairs(result, inliers_only=False):
    """Convert OpenCV DMatch indices to (N, 2, 2) image coordinates."""
    kp = result['keypoints']
    matches = result['inlier_matches' if inliers_only else 'good_matches']
    return np.asarray([(kp[m.queryIdx].pt, kp[m.trainIdx].pt)
                       for m in matches], dtype=np.float32).reshape(-1, 2, 2)


def merge_pairs(sift_pairs, orb_pairs, tolerance=3.0):
    """Greedy spatial deduplication; a reversed pair is the same evidence.

    Fixed SIFT-then-ORB order, with source membership retained for inspection.
    The tolerance is in original image pixels.
    """
    if tolerance < 0:
        raise ValueError('tolerance must be nonnegative')
    pairs, sources = [], []
    for method, batch in [('sift', sift_pairs), ('orb', orb_pairs)]:
        for pair in batch:
            if pairs:
                previous = np.asarray(pairs)
                direct = np.linalg.norm(previous - pair, axis=2).max(axis=1)
                reverse = np.linalg.norm(previous - pair[::-1], axis=2).max(axis=1)
                distances = np.minimum(direct, reverse)
                j = int(np.argmin(distances))
                if distances[j] <= tolerance:
                    sources[j].add(method)
                    continue
            pairs.append(pair.copy())
            sources.append({method})
    return np.asarray(pairs, dtype=np.float32).reshape(-1, 2, 2), sources


def verify_pairs(pairs, reproj_threshold=3.0):
    """Fit one partial affine transform; evaluate each undirected pair once.

    Both orientations are used to propose a model because query/train order
    need not be consistent across detectors. Final counts use unique pairs,
    not the doubled RANSAC input. This is a heuristic, not multi-region fitting.
    """
    if len(pairs) < 3:
        return None, np.zeros(len(pairs), dtype=bool), pairs.copy()
    src = np.concatenate([pairs[:, 0], pairs[:, 1]])
    dst = np.concatenate([pairs[:, 1], pairs[:, 0]])
    cv2.setRNGSeed(42)
    matrix, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                           ransacReprojThreshold=reproj_threshold)
    if matrix is None or not np.isfinite(matrix).all():
        return None, np.zeros(len(pairs), dtype=bool), pairs.copy()
    def orient(m):
        a, b = pairs[:, 0], pairs[:, 1]
        direct = np.linalg.norm(a @ m[:, :2].T + m[:, 2] - b, axis=1)
        reverse = np.linalg.norm(b @ m[:, :2].T + m[:, 2] - a, axis=1)
        swap = reverse < direct
        oriented = pairs.copy()
        oriented[swap] = oriented[swap, ::-1]
        return np.minimum(direct, reverse) <= reproj_threshold, oriented
    mask, oriented = orient(matrix)
    return matrix, mask, oriented


def simple_fusion(image, min_inliers=8, min_ratio=0.30, tolerance=3.0):
    """Always run both methods, merge candidate pairs, and reverify geometry."""
    start = time.perf_counter()
    cv2.setRNGSeed(42)
    sift = detect_copy_move(image, method='sift')
    cv2.setRNGSeed(42)
    orb = detect_copy_move(image, method='orb')
    sp, op = extract_pairs(sift), extract_pairs(orb)
    pairs, sources = merge_pairs(sp, op, tolerance)
    matrix, mask, oriented = verify_pairs(pairs)
    n = int(mask.sum())
    ratio = n / len(pairs) if len(pairs) else 0.0
    detected = bool(matrix is not None and n >= min_inliers and ratio >= min_ratio)
    return {
        'method': 'simple_match_fusion', 'detected': detected,
        'n_good_matches': len(pairs), 'n_inliers': n, 'inlier_ratio': ratio,
        'transformation': matrix, 'matched_pairs': oriented,
        'inlier_pairs': oriented[mask],
        'inlier_sources': [sorted(s) for s, keep in zip(sources, mask) if keep],
        'sift_detected': bool(sift['detected']), 'orb_detected': bool(orb['detected']),
        'sift_candidates': len(sp), 'orb_candidates': len(op),
        'sift_inliers': sift['n_inliers'], 'orb_inliers': orb['n_inliers'],
        'duplicates_removed': len(sp) + len(op) - len(pairs),
        'shared_pairs': sum(len(s) == 2 for s in sources),
        'runtime_s': time.perf_counter() - start,
    }


def draw_fusion(image, result):
    out = image.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    colors = {('sift',): (255, 120, 0), ('orb',): (0, 180, 255),
              ('orb', 'sift'): (0, 220, 0)}
    for pair, sources in zip(result['inlier_pairs'], result['inlier_sources']):
        p, q = [tuple(map(int, np.rint(pt))) for pt in pair]
        color = colors[tuple(sources)]
        cv2.line(out, p, q, color, 1, cv2.LINE_AA)
        cv2.circle(out, p, 3, color, -1)
        cv2.circle(out, q, 3, color, -1)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--limit', type=int, default=4, help='Number per class, validation only')
    p.add_argument('--threads', type=int, default=10)
    args = p.parse_args()
    if args.limit < 1 or args.threads < 1:
        p.error('limit and threads must be positive')
    cv2.setNumThreads(args.threads)
    root = Path(__file__).resolve().parent
    with (root / 'results/micc_split.csv').open(encoding='utf-8-sig', newline='') as f:
        val = [r for r in csv.DictReader(f) if r['split'] == 'validation']
    chosen = [r for r in val if r['true_label'] == '0'][:args.limit]
    chosen += [r for r in val if r['true_label'] == '1'][:args.limit]
    out = root / 'results/member2_fusion_smoke'
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    print('OpenCV:', cv2.__version__, 'threads:', cv2.getNumThreads())
    for r in chosen:
        image = cv2.imread(str(root / 'data/MICC-F220' / r['filename']))
        if image is None:
            raise RuntimeError('Cannot read ' + r['filename'])
        result = simple_fusion(image)
        row = {'filename': r['filename'], 'true_label': int(r['true_label'])}
        row.update({k: v for k,v in result.items() if k not in
                    ('transformation', 'matched_pairs', 'inlier_pairs', 'inlier_sources')})
        rows.append(row)
        print(f"{r['filename']} | true={row['true_label']} | SIFT={result['sift_detected']} ORB={result['orb_detected']} | "
              f"pairs={result['sift_candidates']}+{result['orb_candidates']} -> {result['n_good_matches']} | "
              f"inliers={result['n_inliers']} ratio={result['inlier_ratio']:.3f} | fusion={result['detected']}")
        path = out / (Path(r['filename']).stem + '_fusion.png')
        if not cv2.imwrite(str(path), draw_fusion(image, result)):
            raise RuntimeError('Cannot write ' + str(path))
    with (out / 'smoke_results.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / 'config.json').write_text(json.dumps({'scope':'validation smoke only', 'limit_per_class':args.limit,
         'opencv':cv2.__version__, 'numpy':np.__version__, 'threads':cv2.getNumThreads(), 'rng_seed':42,
         'tolerance_px':3.0, 'min_inliers':8, 'min_ratio':0.30, 'reproj_threshold_px':3.0}, indent=2))
    print('Saved:', out)


if __name__ == '__main__':
    main()
