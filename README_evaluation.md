# C 成员交付 · 统一评价、受控实验与系统演示

生成报告和离线演示前，请按[项目首页](README.md)安装环境并准备 MICC-F220。

## 复查主结果

在项目根目录运行 `python3 evaluation.py`。这个入口只读取 A、B 的记录，用逐图真值、判定和耗时复算统计量，检查样本划分、归档指标以及冻结清单中的哈希。输出写入 `results/evaluation/audit/`。A 的 Windows 指标与 B 的 Mac 指标分别存表；五方法主对照使用 B 同轮记录。

## 复现 C 的专项测试

激活项目虚拟环境后，在仓库根目录运行：

```bash
python evaluate_robustness.py
python plot_experiments.py
python generate_report.py
```

第一条会重新生成 C 的专项测试输出，包括本轮耗时。第二条根据已有结果重绘图表，并运行五个案例的本机诊断。第三条从结果表与案例记录生成报告。A、B 的归档和冻结参数由这两个脚本只读访问。

专项测试从 MICC-F220 验证集真实图像中按固定种子抽取 16 个来源组。每个场景使用固定的源窗口与粘贴中心，以便在同一场景内比较条件。源窗口边长约为短边的 26%，旋转或缩放只作用于复制块，复制时使用硬边粘贴。JPEG 条件同时对真图和含复制块的图整图重编码。各条件保留 16 张真图与 16 张篡改图。汇总时按条件分别统计；相同场景、真图对照及恒等变换会重复出现。

- `stress/protocol.json` 记录来源、种子、参数、设备环境和计时方式。
- `stress/predictions.csv` 记录每个条件的图像来源、复制坐标、五种方法判定、耗时和 SIFT 调用标记。
- `stress/metrics.csv` 每行是一种方法在一个条件的表现。召回率分母为 16 张篡改图；趋势图中的自适应调用率也以这 16 张篡改图为分母。CSV 另列两类合计调用数。
- `stress/sample_inputs/` 保存第一个场景的各级实际输入。JPEG 样本在解码后以 PNG 保存，避免再次有损压缩。
- C 的计时固定 OpenCV 为 4 线程，先预热，轮换五种方法的执行次序，每种方法独立执行一次，排除图像读取、合成和绘图。B 的主表使用其归档的 10 线程同轮计时。

## 运行单图系统

运行绘图脚本后，打开 `results/evaluation/demo/index.html`，可切换五个已运行的案例。对自己的图像执行以下命令，然后打开打印出的 HTML 文件。

```bash
python demo_detection.py data/forged_real.png data/original_real.png
```

也可以省略图像参数，使用 Tk 文件选择器多选图片，或通过 `--out` 指定报告文件。默认输出为 `results/evaluation/demo/my_demo.html`。报告展示冻结策略的图像级判定、实际分支、ORB 评分、是否调用 SIFT 和本次检测耗时。旁边的匹配图单独运行 ORB 基线生成，其时间不计入检测耗时。诊断图的连线表示匹配点，不代表篡改像素边界或复制方向。
