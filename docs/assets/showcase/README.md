# 展示图来源

`comparison.png` / `comparison.svg` 由同目录 `render_comparison.py` 生成。它们显示一个原始合成 RGB 和两幅局部 YZ 投影，数据来自 11 月 10 日封存查看器 catalog，未调用模型、读取 GT、重评分或修改几何。

固定选择为 `plantstand01 / 504 / repeat 0 / fine (0.0025)`：common 对同批 base、native 对同批 RANSAC。中图展示共同输出填合局部断口；右图同时保留 native 分段而 RANSAC 连续的事实。图中圆点是保存段的端点，青色细线是候选；两种输出没有添加人为偏移。两张图裁剪范围完全相同，横纵轴等比例；省略 X 轴，仅作局部观察，不用于三维准确性判定。

照片 `plantstand01-view00.png` 是允许输入的原始 640×480 RGB，字节不变。照片不与曲线叠加，不暗示图像坐标和方法坐标直接对应。图内不展示真实目标端点；约 89 mm 端点误差等质量限制见[验收报告](../../G2-LIMITED-SYNTHETIC-ACCEPTANCE-2026-11-10.md)。

小型输入和每项 SHA 见[来源清单](../../evidence/showcase-source-manifest.json)。绘图只依赖项目内公开准备的摘要文件及 Matplotlib，可以在已配置的环境执行：

```powershell
. .\scripts\Enter-CreatorEnvironment.ps1
& .\backends\da3\.venv\Scripts\python.exe -B docs/assets/showcase/render_comparison.py
```

本轮为本地展示准备，尚未上传新页面或附件。
