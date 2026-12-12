"""Member B: replay frozen validation baseline without changing Member A's files."""
import argparse
import csv
import json
import platform
from pathlib import Path

import cv2
import numpy as np
from baseline import detect_copy_move


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--limit', type=int, default=None, help='Smoke-test first N validation images only')
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error('--limit must be positive')
    root = Path(__file__).resolve().parent
    with (root / 'results/micc_split.csv').open(encoding='utf-8-sig', newline='') as f:
        split = list(csv.DictReader(f))
    validation = [r for r in split if r['split'] == 'validation']
    if len(validation) != 157 or {r['group_id'] for r in validation} & {r['group_id'] for r in split if r['split'] == 'test'}:
        raise RuntimeError('Unexpected validation size or overlapping group IDs')
    if args.limit is not None:
        validation = validation[:args.limit]
    out = root / 'results' / ('member2_validation_smoke' if args.limit is not None else 'member2_validation_recheck')
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    rows = []
    for i, row in enumerate(validation, 1):
        image = cv2.imread(str(root / 'data/MICC-F220' / row['filename']))
        if image is None:
            raise RuntimeError('Cannot read ' + row['filename'])
        for method in ('sift', 'orb'):
            cv2.setRNGSeed(42)
            r = detect_copy_move(image, method=method)
            rows.append(dict(filename=row['filename'], group_id=row['group_id'], true_label=int(row['true_label']), method=method,
                             predicted_label=int(r['detected']), keypoints=r['n_keypoints'], good_matches=r['n_good_matches'],
                             inliers=r['n_inliers'], inlier_ratio=r['inlier_ratio'], runtime_s=r['runtime_s']))
        if i % 10 == 0 or i == len(validation):
            print(f'{i}/{len(validation)} images', flush=True)
    with (out / 'predictions.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {'scope': 'validation smoke only' if args.limit is not None else 'validation', 'n_images': len(validation),
               'python': platform.python_version(), 'platform': platform.platform(), 'opencv': cv2.__version__, 'numpy': np.__version__,
               'opencv_threads': cv2.getNumThreads(), 'opencv_rng_seed_per_call': 42, 'methods': {}}
    def metrics(ys, ps, ts):
        tp = sum(y == 1 and pred == 1 for y,pred in zip(ys,ps)); fp = sum(y == 0 and pred == 1 for y,pred in zip(ys,ps))
        fn = sum(y == 1 and pred == 0 for y,pred in zip(ys,ps)); tn = len(ys)-tp-fp-fn
        return dict(tp=tp, fp=fp, fn=fn, tn=tn, accuracy=(tp+tn)/len(ys), precision=tp/(tp+fp) if tp+fp else 0,
                    recall=tp/(tp+fn) if tp+fn else 0, f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0, mean_runtime_s=sum(ts)/len(ts))
    for method in ('sift','orb'):
        subset = [r for r in rows if r['method']==method]
        summary['methods'][method] = metrics([r['true_label'] for r in subset],[r['predicted_label'] for r in subset],[r['runtime_s'] for r in subset])
    pairs = list(zip(rows[::2], rows[1::2]))
    for name, combine in [('simple_or',max),('simple_and',min)]:
        summary['methods'][name] = metrics([a['true_label'] for a,b in pairs], [combine(a['predicted_label'],b['predicted_label']) for a,b in pairs], [a['runtime_s']+b['runtime_s'] for a,b in pairs])
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2)); print('Saved:', out)

if __name__ == '__main__':
    main()
