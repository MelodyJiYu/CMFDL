"""Member B v2: ORB-first routing and cross-detector geometric support.
Run on validation only. Existing baseline.py and adaptive_fusion.py stay unchanged.
"""
import argparse
import csv
import itertools
import json
import platform
import time
from pathlib import Path
import cv2
import numpy as np
from baseline import detect_copy_move
from adaptive_fusion import extract_pairs, merge_pairs, verify_pairs, simple_fusion
from evaluate_match_fusion import metrics

SEED = 42


def baseline(image, method):
    cv2.setRNGSeed(SEED)
    return detect_copy_move(image, method=method)


def confidence(result):
    # Default ORB is 256-bit; this is a heuristic similarity, not a probability.
    n = result['n_inliers']
    r = result['inlier_ratio']
    matches = result['inlier_matches']
    m = float(np.clip(1 - np.mean([x.distance for x in matches])/256, 0, 1)) if matches else 0.0
    return float(.4*min(n/20, 1) + .4*r + .2*m), m


def fusion_evidence(sift, orb):
    pairs, sources = merge_pairs(extract_pairs(sift), extract_pairs(orb), 3.0)
    matrix, mask, oriented = verify_pairs(pairs, 3.0)
    n = int(mask.sum())
    ratio = n/len(pairs) if len(pairs) else 0.0
    supports = [s for s, keep in zip(sources, mask) if keep]
    return dict(fusion=int(matrix is not None and n >= 8 and ratio >= .30),
                fused_inliers=n, fused_ratio=ratio,
                sift_only_support=sum(s == {'sift'} for s in supports),
                orb_only_support=sum(s == {'orb'} for s in supports),
                shared_support=sum(s == {'sift','orb'} for s in supports))


def early(row, cfg):
    return bool(row['orb'] and cfg['early_threshold'] is not None and row['orb_score'] >= cfg['early_threshold'])


def fallback(row, cfg):
    base = bool(row['sift'] or row['orb'])
    if cfg['fallback'] == 'or':
        return int(base)
    # When neither individual method detects forgery, demand independent
    # spatial matches from both detectors, not just duplicated evidence.
    cross = (row['fusion'] and row['fused_ratio'] >= cfg['fusion_ratio'] and
             min(row['sift_only_support'],row['orb_only_support']) >= cfg['min_unique_support'])
    if base:
        return int(base if cfg['fallback'] == 'guarded_union' else row['fusion'])
    return int(cross)


def adaptive_fusion(image, config):
    start = time.perf_counter()
    orb = baseline(image,'orb')
    q,m = confidence(orb)
    row = dict(orb=int(orb['detected']), orb_score=q, orb_similarity=m)
    if early(row, config):
        return dict(detected=True, route='orb_early', sift_called=0,
                    orb_score=q, runtime_s=time.perf_counter()-start)
    sift = baseline(image,'sift')
    row['sift'] = int(sift['detected'])
    if config['fallback'] != 'or':
        row.update(fusion_evidence(sift,orb))
    return dict(detected=bool(fallback(row,config)), route='sift_fallback', sift_called=1,
                orb_score=q, runtime_s=time.perf_counter()-start)


def collect(image):
    o = baseline(image,'orb'); s = baseline(image,'sift')
    q,m = confidence(o)
    row = dict(orb=int(o['detected']),sift=int(s['detected']),orb_score=q,orb_similarity=m,
               orb_inliers=o['n_inliers'],orb_ratio=o['inlier_ratio'],
               simple_or=int(o['detected'] or s['detected']))
    row.update(fusion_evidence(s,o))
    return row


def candidates():
    for threshold in [None,.55,.70,.85]:
        yield dict(early_threshold=threshold, fallback='or', min_unique_support=0, fusion_ratio=.30)
        for rule,k,r in itertools.product(['guarded_union','guarded_fusion'],[1,2,3],[.30,.40]):
            yield dict(early_threshold=threshold, fallback=rule, min_unique_support=k, fusion_ratio=r)


def calibrate(rows):
    records=[]
    ref=metrics(rows,'sift')
    for cfg in candidates():
        trial=[dict(true_label=r['true_label'], prediction=1 if early(r,cfg) else fallback(r,cfg)) for r in rows]
        met=metrics(trial,'prediction')
        rate=sum(not early(r,cfg) for r in rows)/len(rows)
        records.append(dict(**cfg, **met, sift_invocation_rate=rate,
                            eligible=met['recall']>=ref['recall']))
    # Predeclared selection: keep at least SIFT recall, maximize F1, then
    # minimize SIFT invocation, then prefer higher precision. Stable order breaks ties.
    best=max((r for r in records if r['eligible']),key=lambda r:(r['f1'],-r['sift_invocation_rate'],r['precision']))
    cfg={k:best[k] for k in ('early_threshold','fallback','min_unique_support','fusion_ratio')}
    return cfg,records


def save_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--threads',type=int,default=10)
    p.add_argument('--limit',type=int,default=None,help='Smoke only: number per class')
    args=p.parse_args()
    if args.threads<1 or (args.limit is not None and args.limit<1): p.error('positive threads and limit required')
    root=Path(__file__).resolve().parent
    cv2.setNumThreads(args.threads)
    with (root/'results/micc_split.csv').open(encoding='utf-8-sig',newline='') as f: split=list(csv.DictReader(f))
    val=[r for r in split if r['split']=='validation']
    if len(val)!=157 or len({r['filename'] for r in val})!=157 or {r['group_id'] for r in val}&{r['group_id'] for r in split if r['split']=='test'}:
        raise RuntimeError('Validation size or group isolation error')
    if args.limit is not None:
        val=[r for r in val if r['true_label']=='0'][:args.limit]+[r for r in val if r['true_label']=='1'][:args.limit]
    out=root/'results'/('member2_adaptive_smoke' if args.limit is not None else 'member2_adaptive_validation')
    out.mkdir(parents=True,exist_ok=True)
    def read(r):
        img=cv2.imread(str(root/'data/MICC-F220'/r['filename']))
        if img is None: raise RuntimeError('Cannot read '+r['filename'])
        return img
    rows=[]
    for i,r in enumerate(val,1):
        rows.append(dict(filename=r['filename'],group_id=r['group_id'],true_label=int(r['true_label']),**collect(read(r))))
        if i%10==0 or i==len(val): print(f'Calibration: {i}/{len(val)}',flush=True)
    cfg,grid=calibrate(rows)
    save_csv(out/'calibration_evidence.csv',rows)
    save_csv(out/'parameter_search.csv',grid)
    print('Selected development config:',json.dumps(cfg),flush=True)
    # Independent algorithm executions in the same timing pass. Rotate method
    # order to reduce warm-cache/order effects. I/O and visualization excluded.
    names=['sift','orb','simple_or','match_fusion','adaptive']
    def run_method(img,name):
        if name in ('sift','orb'): return int(baseline(img,name)['detected']),None
        if name=='simple_or':
            o=baseline(img,'orb'); s=baseline(img,'sift'); return int(o['detected'] or s['detected']),None
        if name=='match_fusion': return int(simple_fusion(img)['detected']),None
        a=adaptive_fusion(img,cfg); return int(a['detected']),a
    warm=read(val[0])
    for name in names: run_method(warm,name)
    timed=[]
    for i,r in enumerate(val):
        img=read(r); row=dict(filename=r['filename'],group_id=r['group_id'],true_label=int(r['true_label']))
        shift=i%len(names)
        for name in names[shift:]+names[:shift]:
            start=time.perf_counter(); pred,detail=run_method(img,name); elapsed=time.perf_counter()-start
            row[name]=pred; row[name+'_seconds']=elapsed
            if detail: row.update(route=detail['route'],sift_called=detail['sift_called'],orb_score=detail['orb_score'])
        timed.append(row)
        if (i+1)%10==0 or i+1==len(val): print(f'Timing: {i+1}/{len(val)}',flush=True)
    save_csv(out/'predictions.csv',timed)
    predicted=[1 if early(r,cfg) else fallback(r,cfg) for r in rows]
    mismatch=sum(p!=r['adaptive'] for p,r in zip(predicted,timed))
    summary=dict(scope='validation smoke only' if args.limit is not None else 'validation development only',
                 n_images=len(val),python=platform.python_version(),platform=platform.platform(),opencv=cv2.__version__,numpy=np.__version__,
                 opencv_threads=cv2.getNumThreads(),rng_seed=SEED,selection_rule='Recall >= SIFT; max F1; min SIFT invocation; max precision',
                 selected_config=cfg,calibration_replay_mismatches=mismatch,
                 sift_invocations=sum(r['sift_called'] for r in timed),
                 sift_invocation_rate=sum(r['sift_called'] for r in timed)/len(timed),
                 methods={n:metrics(timed,n,n+'_seconds') for n in names})
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2)); print('Saved:',out)

if __name__=='__main__': main()
