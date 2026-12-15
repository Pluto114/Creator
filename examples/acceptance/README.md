# 冻结比较样例

本目录包含原样复制的 `catalog.json` 与 32 个 `.review.json`，合计 69,002 字节（不含本说明）。来源是 11 月 10 日 0.2.0 查看版；catalog SHA256：

```text
68f49aacfe63f1cd3d162a03bf4fd5980b17e1e8b4e6688ce6e7d6281fe58121
```

每个 review 的 SHA 记录在 catalog。复制时全部核对，没有改动封存文件、坐标或状态。它们可用于构建带冻结比较数据的插件，构建输出会使用当前插件源码版本，不应把新包冒称原始 0.2.0 包。

```powershell
. .\scripts\Enter-CreatorEnvironment.ps1
& .\backends\da3\.venv\Scripts\python.exe -B scripts/build_g3_photo_addon.py --examples examples/acceptance --output dist/creator_recon-0.3.0.zip
```

输出和相应 `.build.json` 必须使用新路径；已有发布包不会被覆盖。此命令只打包插件与比较 JSON，不下载模型、不提供完整计算环境。新包的验证情况由对应交付报告说明。

样例覆盖衣帽架 / 花架 × 504 / 756 × 两尺度 × 四种配对：common 对 base、common 对 parent、native 对 parent、native 对 RANSAC，统一采用 repeat 0。空 native 原样保留。默认 504 限定合成签结与 756 失败同时可见；没有将所有 32 个文件计为独立质量样本。

[安装与操作](../../docs/G3-ACCEPTANCE-VIEWER-2026-11-10.md) · [完整质量与限制](../../docs/G2-LIMITED-SYNTHETIC-ACCEPTANCE-2026-11-10.md) · [返回首页](../../README.md)
