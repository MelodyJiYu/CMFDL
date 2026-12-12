"""Evaluate fixed match-level fusion v1 on the original validation split only."""
import argparse
import csv
import json
import platform
from pathlib import Path
import cv2
import numpy as np
from adaptive_fusion import simple_fusion


def metrics(rows, field, timing=None):
    tp = sum(r['true_label'] == 1 and r[field] for r in rows)
    fp = sum(r['true_label'] == 0 and r[field] for r in rows)
    fn = sum(r['true_label'] == 1 and not r[field] for r in rows)
    tn = len(rows) - tp - fp - fn
    out = dict(tp=tp, fp=fp, fn=fn, tn=tn, accuracy=(tp+tn)/len(rows),
               precision=tp/(tp+fp) if tp+fp else 0.0,
               recall=tp/(tp+fn) if tp+fn else 0.0,
               f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0)
    if timing:
        out['mean_runtime_s'] = sum(r[timing] for r in rows)/len(rows)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--threads', type=int, default=10)
    p.add_argument('--limit', type=int, default=None, help='Smoke test: number per class')
    a = p.parse_args()
    if a.threads < 1 or (a.limit is not None and a.limit < 1):
        p.error('threads and limit must be positive')
    root = Path(__file__).resolve().parent
    cv2.setNumThreads(a.threads)
    with (root/'results/micc_split.csv').open(encoding='utf-8-sig', newline='') as f:
        split = list(csv.DictReader(f))
    val = [r for r in split if r['split']=='validation']
    if len(val)!=157 or len({r['filename'] for r in val})!=157 or {r['group_id'] for r in val}&{r['group_id'] for r in split if r['split']=='test'}:
        raise RuntimeError('Validation split or group isolation check failed')
    if a.limit is not None:
        val = [r for r in val if r['true_label']=='0'][:a.limit]+[r for r in val if r['true_label']=='1'][:a.limit]
    out = root/'results'/('member2_match_fusion_eval_smoke' if a.limit is not None else 'member2_match_fusion_validation')
    out.mkdir(parents=True, exist_ok=True)
    rows=[]
    for i, r in enumerate(val, 1):
        img = cv2.imread(str(root/'data/MICC-F220'/r['filename']))
        if img is None: raise RuntimeError('Cannot read '+r['filename'])
        v = simple_fusion(img)
        s,o,f = (int(v[k]) for k in ('sift_detected','orb_detected','detected'))
        y = int(r['true_label'])
        rows.append(dict(filename=r['filename'],group_id=r['group_id'],true_label=y,sift=s,orb=o,simple_or=max(s,o),simple_and=min(s,o),match_fusion=f,
                         sift_candidates=v['sift_candidates'],orb_candidates=v['orb_candidates'],sift_inliers=v['sift_inliers'],orb_inliers=v['orb_inliers'],
                         fused_candidates=v['n_good_matches'],fused_inliers=v['n_inliers'],fused_inlier_ratio=v['inlier_ratio'],duplicates_removed=v['duplicates_removed'],shared_pairs=v['shared_pairs'],runtime_s=v['runtime_s']))
        if i%10==0 or i==len(val): print(f'{i}/{len(val)} images',flush=True)
    def write(name, data):
        with (out/name).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(data)
    write('predictions.csv',rows)
    rescued=[r for r in rows if r['true_label']==1 and r['simple_or']==0 and r['match_fusion']==1]
    lost=[r for r in rows if r['true_label']==1 and r['simple_or']==1 and r['match_fusion']==0]
    added_fp=[r for r in rows if r['true_label']==0 and r['simple_or']==0 and r['match_fusion']==1]
    removed_fp=[r for r in rows if r['true_label']==0 and r['simple_or']==1 and r['match_fusion']==0]
    for name,data in [('rescued_fn.csv',rescued),('new_fn.csv',lost),('new_fp.csv',added_fp),('removed_fp.csv',removed_fp)]: write(name,data)
    summary=dict(scope='validation' if a.limit is None else 'validation smoke only',n_images=len(rows),python=platform.python_version(),platform=platform.platform(),opencv=cv2.__version__,numpy=np.__version__,opencv_threads=cv2.getNumThreads(),rng_seed=42,config=dict(tolerance_px=3.0,min_inliers=8,min_ratio=.30,reproj_threshold_px=3.0),methods={k:metrics(rows,k,'runtime_s' if k=='match_fusion' else None) for k in ('sift','orb','simple_or','simple_and','match_fusion')},changes_vs_simple_or=dict(rescued_fn=len(rescued),new_fn=len(lost),new_fp=len(added_fp),removed_fp=len(removed_fp)))
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2)); print('Saved:',out)

if __name__=='__main__': main()
