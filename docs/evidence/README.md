# 小型展示证据

这里存放可随源码审阅的小文件。它们是已冻结结果的摘录，不包含模型权重、完整点云、GT 或评分器输入。

- [来源清单](showcase-source-manifest.json)：源 run、catalog / normal / decision / evaluation 身份及每个摘录文件 SHA。
- [花架 common 对 base](plantstand01-504-rep00-fine-common-vs-base.review.json)：保留完整相应段列表。
- [花架 native 对 RANSAC](plantstand01-504-rep00-fine-native-vs-ransac.review.json)：保留候选分段与更强对照。
- [全部 32 份查看器样例](../../examples/acceptance/README.md)：两个对象、两分辨率、两尺度与四种配对，包含空 native 和 756 失败状态。
- [0.3.0 完整照片任务验证摘要](g3-photo-verification-20261111.json)：1 项既有合成输入的全新完整计算、24 行零执行错误、显式导入与保存重开恢复，以及独立真实取消；记录本机宿主、外层耗时、ZIP 与回执 SHA，去除机器绝对路径。live 仍为 `UNASSESSED`，不是新质量验收。

摘录逐字节复制自原 catalog 成员，已核对原 SHA。原输入图同样逐字节复制。没有增加几何、选择最佳重复、重跑推理或重评分；绘图显示的是指定局部裁剪，完整片段数据在 JSON 中。

评价 SHA 用于标识既有批次；这些 JSON 不包含独立质量保证。只有默认 504 在已签限定合成范围内，`PASSED_FIXED_BATCH` 也不等于每个样例完整恢复。质量解释以[完整报告](../G2-LIMITED-SYNTHETIC-ACCEPTANCE-2026-11-10.md)为准。

源路径使用仓库相对路径，`.runtime/` 所指大文件仍是本地证据，不因出现在清单中就成为线上可下载附件。
