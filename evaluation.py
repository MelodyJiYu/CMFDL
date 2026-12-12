"""Member C: audit archived image-level predictions; never run or tune a detector."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = RESULTS / "evaluation"
DATA = ROOT / "data/MICC-F220"
METHODS = ["orb", "sift", "simple_or", "match_fusion", "adaptive"]
FREEZE = RESULTS / "member2_frozen_test/frozen_config.json"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def scores(data, pred):
    labels = [(int(r["true_label"]), int(r[pred])) for r in data]
    assert all(a in (0, 1) and b in (0, 1) for a, b in labels)
    tp, fp, fn, tn = [labels.count(pair) for pair in ((1,1),(0,1),(1,0),(0,0))]
    def ratio(a, b):
        return a/b if b else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, accuracy=(tp+tn)/len(data),
                precision=ratio(tp,tp+fp), recall=ratio(tp,tp+fn), f1=ratio(2*tp,2*tp+fp+fn))


def verify(summary, reference):
    for key, value in summary.items():
        if key in reference:
            assert math.isclose(value, float(reference[key]), abs_tol=1e-9), (key,value,reference[key])


def audit():
    split = rows(RESULTS/"micc_split.csv")
    labels = {r["filename"]:r for r in split}
    assert len(labels)==len(split)==220
    assert not ({r["group_id"] for r in split if r["split"]=="test"} &
                {r["group_id"] for r in split if r["split"]=="validation"})
    freeze = json.loads(FREEZE.read_text())
    hashes = dict(freeze["sha256"])
    for name in ["summary","predictions"]:
        ext = "json" if name=="summary" else "csv"
        hashes[f"results/member2_adaptive_validation/{name}.{ext}"]=freeze[f"validation_{name}_sha256"]
    for name, expected in hashes.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected, name

    a = rows(RESULTS/"micc_full_results.csv")
    output = []
    for ref in rows(RESULTS/"micc_split_summary.csv"):
        group, method = ref["split"],ref["method"]
        batch = [r for r in a if labels[r["filename"]]["split"]==group and r["method"]==method]
        assert len({r["filename"] for r in batch})==len(batch)==int(ref["samples"])
        assert all(labels[r["filename"]]["true_label"]==r["true_label"] for r in batch)
        m = scores(batch,"predicted_label")
        m["mean_runtime_s"] = mean(float(r["runtime_s"]) for r in batch)
        verify(m, {**{k.lower():v for k,v in ref.items()}, "mean_runtime_s":ref["AvgRuntime"]})
        output.append(dict(batch=group,method=method,n=len(batch),**m))
    save(OUT/"audit/windows_baselines.csv",output)
    fusion = rows(RESULTS/"micc_fusion_baselines.csv")
    assert len({r["filename"] for r in fusion})==len(fusion)==220
    a_lookup={(r["filename"],r["method"]):int(r["predicted_label"]) for r in a}
    for r in fusion:
        name=r["filename"]
        o,s=a_lookup[name,"orb"],a_lookup[name,"sift"]
        assert (int(r["orb"]),int(r["sift"]),int(r["or_prediction"]),int(r["and_prediction"]))==(o,s,o|s,o&s)
        assert labels[name]["split"]==r["split"] and labels[name]["true_label"]==r["true_label"]
    save(OUT/"audit/logical_fusion.csv",[
        dict(batch=group,method=m,**scores([r for r in fusion if r["split"]==group],m+"_prediction"))
        for group in ("validation","test") for m in ("or","and")])
    output = []
    for run in ("adaptive_validation","ablation_validation","frozen_test"):
        folder=RESULTS/f"member2_{run}"
        pred=rows(folder/"predictions.csv")
        group="test" if run=="frozen_test" else "validation"
        assert len({r["filename"] for r in pred})==len(pred)==(63 if group=="test" else 157)
        assert all(all(labels[r["filename"]][k]==r[k] for k in ("group_id","true_label"))
                   and labels[r["filename"]]["split"]==group for r in pred)
        if run=="adaptive_validation":
            refs=json.loads((folder/"summary.json").read_text())["methods"]
        else:
            refs={r["method"]:r for r in rows(folder/"metrics.csv")}
        for method,ref in refs.items():
            m=scores(pred,method)
            m["mean_runtime_s"]=mean(float(r[method+"_seconds"]) for r in pred)
            call_key=method+"_sift_called"
            if call_key in pred[0]:
                calls=sum(int(r[call_key]) for r in pred)
            elif method=="adaptive":
                calls=sum(int(r["sift_called"]) for r in pred)
            else:
                calls=len(pred)*int(method!="orb")
            m.update(sift_invocations=calls,sift_invocation_rate=calls/len(pred))
            verify(m,ref)
            output.append(dict(batch=run,method=method,n=len(pred),**m))
    save(OUT/"audit/same_device_metrics.csv",output)
    print("Verified A baselines, B validation/ablation/test, split membership and frozen hashes.")


if __name__=="__main__":
    audit()
