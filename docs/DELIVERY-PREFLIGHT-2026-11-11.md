# 0.4.0 交付预检与本机迁移

复现附件提供已绑定的项目来源和小型输入，外部 Python、DA3 安装来源和模型权重仍需准备。新增 `scripts/check_g3_delivery.py` 可以只读检查两个 ZIP、清单、解压文件与指定 Python 的必要条件，逐项列出缺失或不匹配内容。它不解压、不安装、不联网，也不准备或执行照片任务。

## 如何预检

先将 `reproduction-inputs.zip` 解压到新的空项目目录，保留相对路径，勿覆盖工作区。以下命令从原项目根目录运行，`--project-root` 换成解压目录，`--python` 指向已安装的外部 Python。清单 SHA 来自本轮冻结交付，不能用未经核对的新清单自行替换。

```powershell
. .\scripts\Enter-CreatorEnvironment.ps1
$env:PYTHONHASHSEED = '0'
$creatorDelivery = '.runtime/deliveries/g3-workbench-20261111-001'
& .\backends\da3\.venv\Scripts\python.exe -B scripts/check_g3_delivery.py `
  --bundle "$creatorDelivery/reproduction-inputs.zip" `
  --manifest "$creatorDelivery/reproduction-inputs.manifest.json" `
  --addon "$creatorDelivery/creator_recon-0.4.0.zip" `
  --addon-receipt "$creatorDelivery/creator_recon-0.4.0.build.json" `
  --bundle-sha256 15c5aec3b3835cc5605d9440fb22007cc217fb498b724ba17d306bbe7ef5f0d6 `
  --manifest-sha256 a2c2f7db299b5f0cfff543381ea0ef043ada9d60c37d5f8341b96a0bcfc791f6 `
  --addon-sha256 8a2fdd7cd9773c171461c9b4bd4fa38a5d9a08fbcba2f513d73b4f2664682b0b `
  --addon-receipt-sha256 9b9b32b2efb240555c492fcbae4c90e8e2e9ecc61ccb3c43595a6aa115aa31c1 `
  --project-root 'D:/你的新解压项目目录' `
  --python 'D:/匹配的外部环境/Scripts/python.exe'
```

输出为 JSON，退出码 0 表示本预检通过，1 表示缺项或不匹配。可加 `--report <新的JSON路径>` 保存报告，已有文件会拒绝覆盖。该工具属于本轮新增交付辅助源码，不在此前已冻结的 0.4.0 复现 ZIP 内。

本版探针要求 Python 3.11、可发现的 Pillow 及匹配上游提交的 DA3 安装元数据，检查全部模型文件 SHA；它不加载 DA3/Torch，也不证明 GPU、所有依赖或未来实际加载的模块路径正确。通过预检后仍要单独做完整环境和计算验证。

## 本轮实际验证

在 `.runtime/verification/g3-delivery-20261111-001/workspace/relocated project/` 新目录（含空格）解压附件，保留初始报告 `01-pristine-preflight.json`，准确发现 94 个缺项：93 个锁定 DA3 源码/配置文件和一份权重。

本机仅复制这些明确依赖的真实文件，合计 1,644,733,075 字节，逐项核对来源及副本 SHA 后，`03-supplemented-preflight.json` 的 376 文件检查通过。复用原有 Python，在迁移目录通过解出的宿主和固定 launcher 准备一个新任务，耗时 7.130 秒；301 份源码快照和原输入绑定一致。没有运行模型、拟合、GT 或评分。

随后用解出的 0.4.0 源码与插件内样例重新构建 ZIP，69,060 字节，SHA 与原包逐字节一致。原附件、原源码和解出的历史文档没有改动。

这是**本机同 Python 的路径迁移、准备和源码构建验证**。复制 93 个文件不构成完整虚拟环境安装，不能计作另一台机器或干净环境的全链复现。检查器也不是完整 CI 源码树检查；发布范围另见[就绪审计](RELEASE-READINESS-2026-11-11.md)。

五键回执：`.runtime/work-logs/20261111-g3-delivery-portability-001.json`，SHA `2b3324027147194b6a0e38d9863d05274e4674c2a38cf0cca9ecdc6121a19b14`。七项缺失/篡改/路径与探针边界测试通过。

[本机试用](USER-TRIAL-0.4.0.md) · [完整操作说明](REPRODUCE.md)
