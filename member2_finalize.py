"""Member B: frozen-policy ablation and held-out evaluation.
Usage: python member2_finalize.py --stage smoke|ablation|test --threads 10
No test images are read in smoke or ablation. No parameter search is performed.
"""
import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path
import cv2
import numpy as np
from adaptive_policy import adaptive_fusion, baseline, SEED
from adaptive_fusion import simple_fusion
from evaluate_match_fusion import metrics

ROOT = Path(__file__).resolve().parent
EXPECTED = dict(early_threshold=.55, fallback='guarded_fusion', min_unique_support=1, fusion_ratio=.40)
FILES = ['baseline.py','adaptive_fusion.py','adaptive_policy.py','evaluate_match_fusion.py',
         'member2_finalize.py','results/micc_split.csv']
DEV = ROOT/'results/member2_adaptive_validation'
ABL = ROOT/'results/member2_ablation_validation'
LOCK = ABL/'frozen_config.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest():
    return {name:digest(ROOT/name) for name in FILES}


def environment():
    return dict(python=platform.python_version(), platform=platform.platform(),
                opencv=cv2.__version__, numpy=np.__version__, opencv_threads=cv2.getNumThreads(), rng_seed=SEED)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2),encoding='utf-8')


def save_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)


def split_rows(scope, smoke=False):
    with (ROOT/'results/micc_split.csv').open(encoding='utf-8-sig',newline='') as f:
        allrows=list(csv.DictReader(f))
    val=[r for r in allrows if r['split']=='validation']; test=[r for r in allrows if r['split']=='test']
    if (len(allrows)!=220 or len(val)!=157 or len(test)!=63 or
        len({r['filename'] for r in allrows})!=220 or
        {r['group_id'] for r in val}&{r['group_id'] for r in test} or
        any(r['true_label'] not in ('0','1') for r in allrows)):
        raise RuntimeError('Original split integrity check failed')
    rows=val if scope=='validation' else test
    if smoke: rows=[r for r in rows if r['true_label']=='0'][:2]+[r for r in rows if r['true_label']=='1'][:2]
    return rows


def configs(cfg):
    return {'adaptive':dict(cfg),
            'no_early_exit':dict(cfg,early_threshold=None),
            'no_confidence_gate':dict(cfg,early_threshold=0.),
            'no_unique_support':dict(cfg,min_unique_support=0),
            'relaxed_fusion_ratio':dict(cfg,fusion_ratio=.30),
            'or_fallback':dict(cfg,fallback='or')}


def run_method(img,name,variants):
    if name in variants:
        a=adaptive_fusion(img,variants[name]); return int(a['detected']),int(a['sift_called'])
    if name in ('sift','orb'):
        return int(baseline(img,name)['detected']),int(name=='sift')
    if name=='simple_or':
        o=baseline(img,'orb'); s=baseline(img,'sift')
        return int(o['detected'] or s['detected']),1
    if name=='match_fusion': return int(simple_fusion(img)['detected']),1
    raise ValueError(name)


def evaluate(rows,names,variants):
    def image(r):
        img=cv2.imread(str(ROOT/'data/MICC-F220'/r['filename']))
        if img is None: raise RuntimeError('Cannot read '+r['filename'])
        return img
    warm=image(rows[0])
    for name in names: run_method(warm,name,variants)
    result=[]
    for i,r in enumerate(rows):
        img=image(r); row=dict(filename=r['filename'],group_id=r['group_id'],true_label=int(r['true_label']))
        shift=i%len(names)
        for name in names[shift:]+names[:shift]:
            start=time.perf_counter(); pred,called=run_method(img,name,variants); elapsed=time.perf_counter()-start
            row[name]=pred; row[name+'_seconds']=elapsed; row[name+'_sift_called']=called
        result.append(row)
        if (i+1)%10==0 or i+1==len(rows): print(f'{i+1}/{len(rows)} images',flush=True)
    summary={}
    for name in names:
        m=metrics(result,name,name+'_seconds'); m['sift_invocations']=sum(r[name+'_sift_called'] for r in result)
        m['sift_invocation_rate']=m['sift_invocations']/len(result)
        summary[name]=m
    return result,summary


def verify_dev(env):
    s=read_json(DEV/'summary.json')
    if s['scope']!='validation development only' or s['n_images']!=157 or s['calibration_replay_mismatches']!=0 or s['selected_config']!=EXPECTED:
        raise RuntimeError('Development summary does not match the approved configuration')
    for key in ('python','platform','opencv','numpy','opencv_threads','rng_seed'):
        if s[key]!=env[key]: raise RuntimeError('Development environment changed: '+key)
    return s


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['smoke','ablation','test'],required=True)
    p.add_argument('--threads',type=int,default=10)
    a=p.parse_args()
    if a.threads!=10: p.error('Use the frozen 10-thread protocol')
    cv2.setNumThreads(a.threads); env=environment(); hashes=manifest()
    cfg=dict(EXPECTED); stage=a.stage
    if stage=='test':
        lock=read_json(LOCK)
        if lock['config']!=EXPECTED or lock['environment']!=env or lock['sha256']!=hashes or lock['validation_replay_mismatches']!=0:
            raise RuntimeError('Frozen protocol or environment changed; do not evaluate test')
        if lock['validation_summary_sha256']!=digest(DEV/'summary.json') or lock['validation_predictions_sha256']!=digest(DEV/'predictions.csv'):
            raise RuntimeError('Original validation evidence changed')
        cfg=lock['config']
    elif stage=='ablation':
        verify_dev(env)
    variants=configs(cfg)
    if stage=='test':
        names=['sift','orb','simple_or','match_fusion','adaptive']; scope='test'; out=ROOT/'results/member2_frozen_test'
        if out.exists(): raise RuntimeError('Test output directory already exists. Preserve it; do not tune/re-run on test.')
    else:
        names=list(variants); scope='validation'; out=ABL if stage=='ablation' else ROOT/'results/member2_ablation_smoke'
        if stage=='ablation' and LOCK.exists(): raise RuntimeError('Ablation already frozen; preserve results.')
    rows=split_rows(scope,stage=='smoke')
    result,summary=evaluate(rows,names,variants)
    replay=None
    if stage=='ablation':
        with (DEV/'predictions.csv').open(encoding='utf-8-sig',newline='') as f: old=list(csv.DictReader(f))
        original={r['filename']:(int(r['true_label']),int(r['adaptive']),int(r['sift_called'])) for r in old}
        if len(old)!=157 or set(original)!={r['filename'] for r in result}: raise RuntimeError('Development prediction list mismatch')
        replay=sum(original[r['filename']]!=(r['true_label'],r['adaptive'],r['adaptive_sift_called']) for r in result)
    out.mkdir(parents=True,exist_ok=True)
    save_csv(out/'predictions.csv',result)
    save_csv(out/'metrics.csv',[dict(method=n,**m) for n,m in summary.items()])
    record=dict(scope=('validation smoke only' if stage=='smoke' else scope),n_images=len(rows),**env,
                frozen_candidate=cfg,variants={n:variants[n] for n in names if n in variants},
                validation_replay_mismatches=replay,methods=summary)
    write_json(out/'summary.json',record)
    if stage=='ablation' and replay==0:
        write_json(LOCK,dict(config=cfg,environment=env,sha256=hashes,validation_replay_mismatches=replay,
                            validation_summary_sha256=digest(DEV/'summary.json'),validation_predictions_sha256=digest(DEV/'predictions.csv')))
        print('Frozen:',LOCK)
    if stage=='test':
        write_json(out/'frozen_config.json',lock)
    print(json.dumps(record,indent=2)); print('Saved:',out)
    if stage=='ablation' and replay!=0: raise RuntimeError('Validation replay mismatch; parameters not frozen; do not test')

if __name__=='__main__': main()
