"""Paired validation-only stress test, independent of A/B timing batches."""
import json
import platform
import random
import time
from statistics import mean
import cv2
import numpy as np
from evaluation import DATA, RESULTS, OUT, FREEZE, METHODS, rows, save, scores, audit
from member2_finalize import run_method

SEED = 20261211
LEVELS = {"rotation":[0,15,30], "scale":[0.75,1.0,1.25], "jpeg":[95,75,50]}


def make_pair(base, factor, level):
    h,w = base.shape[:2]
    side = int(min(h,w)*0.26) | 1  # odd side gives integer-centered identity translation
    # Separate centers and bound the transformed patch inside the canvas.
    x,y = int(w*.27)-side//2, int(h*.35)-side//2
    dx,dy = int(w*.73), int(h*.65)
    cx,cy = x+(side-1)/2,y+(side-1)/2
    matrix=cv2.getRotationMatrix2D((cx,cy),level if factor=="rotation" else 0,
                                    level if factor=="scale" else 1)
    matrix[:,2]+=[dx-cx,dy-cy]
    # Warp the patch alone; replicate edge samples to avoid background bleed.
    local=matrix.copy()
    local[:,2]+=matrix[:,:2] @ np.array([x,y])
    patch=base[y:y+side,x:x+side]
    warped=cv2.warpAffine(patch,local,(w,h),borderMode=cv2.BORDER_REPLICATE)
    mask=cv2.warpAffine(np.full((side,side),255,np.uint8),local,(w,h),flags=cv2.INTER_NEAREST)
    forged=base.copy()
    forged[mask>0]=warped[mask>0]
    if not mask.any() or mask[y:y+side,x:x+side].any():
        raise ValueError("Invalid copy geometry")
    def encode(img):
        ok,buf=cv2.imencode(".jpg",img,[cv2.IMWRITE_JPEG_QUALITY,int(level)])
        if not ok: raise ValueError("JPEG encoding failed")
        return cv2.imdecode(buf,cv2.IMREAD_COLOR)
    pair=(base,forged) if factor!="jpeg" else (encode(base),encode(forged))
    return pair,dict(src_x=x,src_y=y,side=side,dst_cx=dx,dst_cy=dy)


def main():
    audit()
    rng=random.Random(SEED)
    sources=sorted((r for r in rows(RESULTS/"micc_split.csv")
                    if r["split"]=="validation" and r["true_label"]=="0"),key=lambda r:r["filename"])
    sources=rng.sample(sources,16)
    assert len({r["group_id"] for r in sources})==len(sources)
    variants={"adaptive":json.loads(FREEZE.read_text())["config"]}
    cv2.setNumThreads(4)
    warm=cv2.imread(str(DATA/sources[0]["filename"]))
    for method in METHODS: run_method(warm,method,variants)
    out=OUT/"stress"
    out.mkdir(parents=True,exist_ok=True)
    records=[]
    for i,src in enumerate(sources):
        base=cv2.imread(str(DATA/src["filename"]))
        for factor,levels in LEVELS.items():
            for level in levels:
                pair,geom=make_pair(base,factor,level)
                if i==0:
                    preview=out/"sample_inputs"
                    preview.mkdir(exist_ok=True)
                    for tag,im in zip(("control","forgery"),pair):
                        if not cv2.imwrite(str(preview/f"{factor}_{level}_{tag}.png"),im):
                            raise OSError("Could not save paired sample")
                for label,img in enumerate(pair):
                    row=dict(filename=src["filename"],group_id=src["group_id"],factor=factor,
                             level=level,true_label=label,**geom)
                    shift=len(records)%len(METHODS)
                    for name in METHODS[shift:]+METHODS[:shift]:
                        start=time.perf_counter()
                        p,calls=run_method(img,name,variants)
                        row[name+"_seconds"]=time.perf_counter()-start
                        row[name]=p
                        row[name+"_calls"]=calls
                    records.append(row)
        print(f"scene {i+1}/{len(sources)}",flush=True)
    save(out/"predictions.csv",records)
    summary=[]
    for factor,levels in LEVELS.items():
        for level in levels:
            batch=[r for r in records if r["factor"]==factor and r["level"]==level]
            positive=[r for r in batch if r["true_label"]]
            for method in METHODS:
                summary.append(dict(factor=factor,level=level,method=method,n=len(batch),
                    **scores(batch,method),mean_runtime_ms=1000*mean(r[method+"_seconds"] for r in batch),
                    calls_all=sum(r[method+"_calls"] for r in batch),
                    calls_forged=sum(r[method+"_calls"] for r in positive)))
    save(out/"metrics.csv",summary)
    (out/"protocol.json").write_text(json.dumps(dict(seed=SEED,validation_sources=sources,
        levels=LEVELS,config=variants["adaptive"],threads=cv2.getNumThreads(),platform=platform.platform(),
        opencv=cv2.__version__,numpy=np.__version__,python=platform.python_version(),
        timing="C only: warmed, independently executed methods in rotating order; one pass; excludes I/O and synthesis.",
        control="Same unmodified authentic control within each geometry condition. Both classes re-encoded for JPEG. Shared controls and identity conditions are repeated measures."),indent=2))
if __name__=="__main__":
    main()
