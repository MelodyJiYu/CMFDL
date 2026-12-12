"""Summarize the completed measurements without running detectors."""
from evaluation import OUT,RESULTS,METHODS,rows

def write_report():
    stress=rows(OUT/"stress/metrics.csv")
    predictions=rows(OUT/"stress/predictions.csv")
    test=rows(RESULTS/"member2_frozen_test/predictions.csv")
    cases=rows(OUT/"cases/index.csv")
    assert len(test)==63 and all(r["simple_or"]==r["adaptive"] for r in test)
    assert len(predictions)==288 and len(stress)==45
    lines=["# C 成员实验报告","",
        "## 1. 冻结结果复核","",
        "复算 A 的 SIFT 和 ORB 基线并核对逐图 OR/AND，再复算 B 的验证、消融与最终测试。归档代码、数据划分以及冻结时引用的验证结果哈希一致。五方法对比来自 B 的同轮 Mac 计时。","",
        "| 方法 | Accuracy | Precision | Recall | F1 | 毫秒/图 | SIFT 次数 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    names={"orb":"ORB","sift":"SIFT","simple_or":"Simple OR","match_fusion":"固定匹配级融合","adaptive":"自适应"}
    data=rows(OUT/"audit/same_device_metrics.csv")
    for r in data:
        if r["batch"]=="frozen_test":
            vals=[f'{float(r[k]):.2%}' for k in ("accuracy","precision","recall","f1")]
            lines.append("| "+" | ".join([names[r["method"]],*vals,f'{float(r["mean_runtime_s"])*1000:.2f}',r["sift_invocations"]])+" |")
    lines+=["","63 张保留测试图上的自适应与 Simple OR 逐图一致，均为 TP 28、FP 0、FN 2、TN 33。18 张篡改图在 ORB 分支提前检出；其余 45 张调用 SIFT，其中 10 张为 ORB 漏检而自适应检出的篡改图。自适应节省 18 次 SIFT 调用（28.57%），单图平均耗时减少 17.09%。两种单检测器分别更快。验证集上二者 F1 分别为 88.74% 和 88.00%。该数据集曾被探索，结果用于描述这次保留划分。","",
        "[测试集性能与耗时](figures/frozen_test.png) · [验证集对照](figures/adaptive_validation.png) · [消融图](figures/ablation.png)","",
        "消融中，关闭提前退出时，验证集 F1 仍为 88.74%，SIFT 调用从 105 次增至 157 次。放宽补救内点比例门槛时，误报由 4 增至 7，检出的篡改图仍为 67 张。单独移除置信度门槛或独有匹配支持条件，均未降低本轮验证 F1。","",
        "## 2. 旋转、缩放和 JPEG 压缩","",
        "每档使用相同的 16 个验证场景，各含 16 张复制图和 16 张真图。下表列出各方法找出的篡改图数，以及自适应在篡改图上的 SIFT 调用数。最后一列为自适应误报真图数。每列计数的分母均为 16。","",
        "| 条件 | ORB | SIFT | Simple OR | 固定融合 | 自适应 | 调用 SIFT | 误报 |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    labels={"rotation":"旋转","scale":"缩放","jpeg":"JPEG 质量"}
    for r in stress:
        if r["method"]!="adaptive": continue
        bucket={d["method"]:d for d in stress if (d["factor"],d["level"])==(r["factor"],r["level"])}
        vals=[bucket[m]["tp"] for m in METHODS]+[r["calls_forged"],r["fp"]]
        lines.append("| "+" | ".join([labels[r["factor"]]+" "+r["level"],*vals])+" |")
    lines+=["","同图配对分析（每项都针对同一批 16 张篡改图）：",""]
    for factor,first,last in [("rotation","0","30"),("scale","1.0","0.75"),("jpeg","95","50")]:
        def at(level):
            return {r["filename"]:r for r in predictions if r["factor"]==factor and r["level"]==level and r["true_label"]=="1"}
        a,b=at(first),at(last)
        assert len(a)==16 and a.keys()==b.keys()
        lost=sum(a[n]["adaptive"]=="1" and b[n]["adaptive"]=="0" for n in a)
        gained=sum(a[n]["adaptive"]=="0" and b[n]["adaptive"]=="1" for n in a)
        calls=[sum(int(r["adaptive_calls"]) for r in mapping.values()) for mapping in (a,b)]
        lines.append(f'- {labels[factor]}从 {first} 到 {last}，自适应有 {lost} 张由检出变为漏检，{gained} 张由漏检变为检出；SIFT 调用从 {calls[0]} 次变为 {calls[1]} 次。')
    lines+=["","[旋转趋势](figures/rotation.png) · [缩放趋势](figures/scale.png) · [JPEG 趋势](figures/jpeg.png) · [完整五方法指标](stress/metrics.csv)","",
        "图像级召回只衡量是否判定有篡改；图像中其他重复结构也可能贡献匹配。硬边复制、固定相对位置、较小的场景数与配对重复测量限制了外推。恒等旋转与恒等缩放使用相同输入，几何条件的真图也是共享对照。不能把 288 条条件记录当作独立图像估计总体性能。","",
        "## 3. 案例与演示","",
        "| 案例 | 划分 | 图像 | 归档预测 | 调用 SIFT | 本机诊断内点 |","|---|---|---|---:|---:|---|"]
    for r in cases:
        lines.append("| "+" | ".join([r["category"],r["split"],r["filename"],r["archived_pred"],r["archived_sift_called"],
           f'{r["diagnostic"].upper()} {r["local_inliers"]}（{float(r["local_ratio"]):.1%}）'])+" |")
    differences=sum(int(r["archived_pred"])!=int(r["local_pred"]) or
                    (r["local_route"]=="sift_fallback")!=bool(int(r["archived_sift_called"])) for r in cases)
    lines+=["",f"五例的本机决策或分支与归档不一致数为 {differences}。两张测试漏报来自同一文件名来源组，两者均已触发 SIFT。验证集误报单独标注；测试集 33 张真图中无误报。匹配图仅展示对应基线的诊断，不直接给出最终融合的定位或失误原因。","",
        "[并排查看五个案例](figures/cases.png) · [切换系统演示样例](demo/index.html) · [命令与数据字典](../../README_evaluation.md)"]
    details=[]
    for r in cases:
        if r["category"]=="False alarm · FP":
            details.append(f'- 验证集误报 {r["filename"]} 的 SIFT 单算法为阳性；融合后有 {r["fused_inliers"]} 个内点，占 {float(r["fused_ratio"]):.1%}，通过常规融合门槛（至少 8 个、比例至少 30%）。')
        if r["category"]=="Missed forgery · FN":
            details.append(f'- {r["filename"]} 的两个单算法都返回阴性；融合后有 {r["fused_inliers"]} 个内点，占 {float(r["fused_ratio"]):.1%}，低于补救分支所需的 40%。')
    lines[-1:-1]=["本机回放中的最终判定依据：","",*details,""]
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

if __name__=="__main__":
    write_report()
