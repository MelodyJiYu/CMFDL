"""Run the frozen detector on an image and export a self-contained HTML demo."""
import argparse
import base64
import html
import json
from pathlib import Path

import cv2
from adaptive_policy import adaptive_fusion, baseline
from baseline import draw_result
from evaluation import OUT, FREEZE

CONFIG=json.loads(FREEZE.read_text())["config"]


def image_uri(image):
    h,w=image.shape[:2]
    scale=min(1,900/max(w,h))
    display=cv2.resize(image,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    ok,data=cv2.imencode(".jpg",display,[cv2.IMWRITE_JPEG_QUALITY,86])
    if not ok: raise ValueError("Cannot encode preview")
    return "data:image/jpeg;base64,"+base64.b64encode(data).decode()


def export_demo(paths, destination):
    cards=[]
    for i,path in enumerate(paths):
        img=cv2.imread(str(path))
        if img is None: raise ValueError(f"Cannot decode {path}")
        r=adaptive_fusion(img,CONFIG)
        orb=baseline(img,"orb")
        stats=[("图像判定","疑似复制篡改" if r["detected"] else "未检出"),
               ("实际分支",r["route"]),("调用 SIFT","是" if r["sift_called"] else "否"),
               ("ORB 评分",f'{r["orb_score"]:.3f}'),("本次推理",f'{1000*r["runtime_s"]:.1f} ms')]
        cards.append(f'<section id="s{i}"><h2>{html.escape(path.name)}</h2><dl>'+
            ''.join(f'<div><dt>{k}</dt><dd>{v}</dd></div>' for k,v in stats)+'</dl><main>'+
            ''.join(f'<figure><img src="{image_uri(im)}"><figcaption>{caption}</figcaption></figure>'
                    for im,caption in [(img,"输入图像"),(draw_result(img,orb),"ORB 基线内点诊断图；连线仅表示空间对应。")])+
            '</main></section>')
    opts=''.join(f'<option value="s{i}">{html.escape(p.name)}</option>' for i,p in enumerate(paths))
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>复制篡改检测演示</title>
<style>*{box-sizing:border-box}body{max-width:1120px;margin:40px auto;padding:0 24px;font:16px system-ui;color:#17334a;background:#f8fafb}
h1{font-size:32px}section{border-top:2px solid #267882;margin-top:22px}dl,main{display:flex;gap:16px;flex-wrap:wrap}
dl div{flex:1;min-width:115px}dt,figcaption{color:#486575}dd{margin:5px 0;font-weight:600}
figure{margin:0;flex:1;min-width:240px}img{width:100%;height:auto}select{font:inherit;padding:7px}section[hidden]{display:none}</style>
<h1>图像内复制篡改检测</h1><label>查看样本 <select id="choice">'''+opts+'</select></label>'+''.join(cards)+'''
<p>冻结策略 · 图像级判定。页面保存生成时的推理结果。演示耗时单独计量。</p>
<script>function show(){document.querySelectorAll('section').forEach(s=>s.hidden=s.id!==choice.value)}choice.onchange=show;show()</script></html>'''
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(page,encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("images",nargs="*",type=Path)
    p.add_argument("--out",type=Path,default=OUT/"demo/my_demo.html")
    args=p.parse_args()
    if not args.images:
        from tkinter import Tk,filedialog
        window=Tk()
        window.withdraw()
        args.images=[Path(s) for s in filedialog.askopenfilenames(title="选择待检测图像")]
        window.destroy()
    if args.images:
        cv2.setNumThreads(4)
        export_demo(args.images,args.out)
        print(args.out.resolve())
