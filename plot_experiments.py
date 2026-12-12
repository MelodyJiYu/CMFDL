"""Create Member C's figures, case evidence and offline demonstration."""
import os
import tempfile
os.environ.setdefault("MPLCONFIGDIR",os.path.join(tempfile.gettempdir(),"cmfd-member3-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import cv2
from adaptive_policy import baseline, adaptive_fusion, fusion_evidence
from baseline import draw_result
from evaluation import DATA,OUT,RESULTS,METHODS,rows,save
from demo_detection import CONFIG,export_demo

LABELS=["ORB","SIFT","Simple OR","Fixed match fusion","Adaptive"]
COLORS=["#53697d","#a06330","#3480b3","#875da6","#00776c"]
FIG=OUT/"figures"


def finish(fig,name):
    fig.savefig(FIG/name,dpi=165,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def comparison():
    data=rows(OUT/"audit/same_device_metrics.csv")
    for batch,title in [("adaptive_validation","Validation · 157 images"),("frozen_test","Reserved test · 63 images")]:
        by={r["method"]:r for r in data if r["batch"]==batch}
        fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
        for ax,key,scale,caption in zip(axes,["f1","mean_runtime_s"],[100,1000],["Image-level F1 (%)","Mean runtime (ms/image)"]):
            vals=[float(by[m][key])*scale for m in METHODS]
            bars=ax.barh(LABELS,vals,color=COLORS,height=.6)
            ax.invert_yaxis()
            ax.bar_label(bars,fmt="%.2f",padding=4)
            ax.set_xlim(0,max(vals)*1.19)
            ax.set_xlabel(caption)
        axes[1].set_yticks([])
        fig.suptitle(f'{title}   |   SIFT calls: Simple OR {by["simple_or"]["sift_invocations"]}, adaptive {by["adaptive"]["sift_invocations"]}',fontsize=13)
        finish(fig,batch+".png")
    ab=[r for r in data if r["batch"]=="ablation_validation"]
    fig,axes=plt.subplots(1,3,figsize=(11,3.9),layout="constrained")
    labels=["Full adaptive","No early exit","No confidence gate","No unique support","Relaxed rescue ratio","OR fallback"]
    for ax,key,caption in zip(axes,["sift_invocations","fp","f1"],["SIFT calls (of 157)","False positives","F1 (%)"]):
        vals=[float(r[key])*(100 if key=="f1" else 1) for r in ab]
        bars=ax.barh(labels,vals,color=["#00776c"]+["#94a8b6"]*5)
        ax.bar_label(bars,fmt="%.2f" if key=="f1" else "%.0f",padding=3)
        ax.invert_yaxis()
        ax.set_xlim(0,max(vals)*1.3)
        ax.set_xlabel(caption)
        if ax!=axes[0]: ax.set_yticks([])
    fig.suptitle("Validation ablation · 157 images",fontsize=14)
    finish(fig,"ablation.png")


def stress_figures():
    data=rows(OUT/"stress/metrics.csv")
    for factor,xlabel in [("rotation","Patch rotation (degrees)"),("scale","Patch scale (×)"),("jpeg","Whole-image JPEG quality")]:
        fig,axes=plt.subplots(1,3,figsize=(11.5,4.4))
        fig.subplots_adjust(bottom=.29,top=.82,wspace=.38)
        for m,label,color,marker in zip(METHODS,LABELS,COLORS,["o","s","^","D","x"]):
            sub=[r for r in data if r["factor"]==factor and r["method"]==m]
            levels=[r["level"] for r in sub]
            for ax,key,mult in zip(axes[:2],["recall","fp"],[100,1]):
                ax.plot(levels,[float(r[key])*mult for r in sub],label=label,marker=marker,color=color,
                        linestyle="--" if m=="adaptive" else "-",alpha=.85)
        sub=[r for r in data if r["factor"]==factor and r["method"]=="adaptive"]
        axes[2].plot(levels,[int(r["calls_forged"])/16*100 for r in sub],marker="o",color=COLORS[-1])
        for ax,title in zip(axes,["Recall on forgeries (%)","False positives (of 16)","Adaptive SIFT calls on forgeries (%)"]):
            ax.set_title(title,fontsize=10)
            ax.set_xlabel(xlabel)
            ax.grid(axis="y",alpha=.18)
        axes[0].set_ylim(-3,103)
        axes[1].set_ylim(-.2,max(2,max(int(r["fp"]) for r in data)+.4))
        axes[1].yaxis.set_major_locator(MaxNLocator(integer=True))
        axes[2].set_ylim(-3,103)
        fig.suptitle("Controlled copy-move experiment · 16 paired scenes per level")
        fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=5,frameon=False)
        finish(fig,factor+".png")


def cases():
    cv2.setNumThreads(4)
    test=rows(RESULTS/"member2_frozen_test/predictions.csv")
    val=rows(RESULTS/"member2_adaptive_validation/predictions.csv")
    early=next(r for r in test if r["adaptive_sift_called"]=="0" and r["true_label"]=="1")
    fallback=next(r for r in test if r["orb"]=="0" and r["adaptive"]==r["true_label"]=="1")
    fp=next(r for r in val if r["adaptive"]=="1" and r["true_label"]=="0")
    selected=[("Early exit · TP","test",early),("SIFT fallback · TP","test",fallback),("False alarm · FP","validation",fp)]
    selected.extend(("Missed forgery · FN","test",r) for r in test if r["true_label"]=="1" and r["adaptive"]=="0")
    log=[]
    fig,axes=plt.subplots(len(selected),2,figsize=(10,3*len(selected)),layout="constrained")
    for (name,split,r),axs in zip(selected,axes):
        img=cv2.imread(str(DATA/r["filename"]))
        result=adaptive_fusion(img,CONFIG)
        orb=baseline(img,"orb")
        # Show the baseline diagnostic corresponding to the archived route.
        called=int(r.get("adaptive_sift_called",r.get("sift_called")))
        diagnostic=baseline(img,"sift") if called else orb
        record=dict(filename=r["filename"],category=name,split=split,truth=r["true_label"],
            archived_pred=r["adaptive"],archived_sift_called=called,local_pred=int(result["detected"]),
            local_route=result["route"],orb_score=result["orb_score"],diagnostic=diagnostic["method"],
            local_inliers=diagnostic["n_inliers"],local_ratio=diagnostic["inlier_ratio"])
        details=fusion_evidence(diagnostic,orb) if called else {}
        record.update(fused_inliers=details.get("fused_inliers",""),fused_ratio=details.get("fused_ratio",""),
                      orb_positive=int(orb["detected"]),sift_positive=int(diagnostic["detected"]) if called else "")
        log.append(record)
        axs[0].set_title(f'{name} | {split}\n{r["filename"]}',fontsize=10)
        axs[1].set_title(f'{diagnostic["method"].upper()} diagnostic | {diagnostic["n_inliers"]} inliers\nArchived: '+("SIFT called" if called else "ORB early exit"),fontsize=10)
        for ax,im in zip(axs,[img,draw_result(img,diagnostic)]):
            ax.imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
            ax.axis("off")
    fig.suptitle("Archived decisions and local baseline match diagnostics",fontsize=15)
    finish(fig,"cases.png")
    save(OUT/"cases/index.csv",log)
    export_demo([DATA/r["filename"] for _,_,r in selected],OUT/"demo/index.html")


if __name__=="__main__":
    FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False})
    comparison()
    stress_figures()
    cases()
