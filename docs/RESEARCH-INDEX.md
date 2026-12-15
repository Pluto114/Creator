# 研究与工程证据索引

从问题和结论进入记录；每篇历史报告保留写作时的状态与失败。当前范围以[11 月 10 日限定合成 G2 签结](G2-LIMITED-SYNTHETIC-ACCEPTANCE-2026-11-10.md)和[11 月 11 日最新交接](HANDOFF-2026-11-11-04.md)为准。

## 先读这四项

| 阅读目的 | 入口 |
| --- | --- |
| 快速理解方法和术语 | [项目概览](PROJECT-OVERVIEW.md) |
| 知道验收通过什么、失败什么 | [限定合成 G2](G2-LIMITED-SYNTHETIC-ACCEPTANCE-2026-11-10.md) |
| 查看可安装样例和已完成宿主验证 | [G3 查看器](G3-ACCEPTANCE-VIEWER-2026-11-10.md) |
| 接续工程收尾 | [最新交接](HANDOFF-2026-11-11-04.md)、[试用与复现](REPRODUCE.md) |

## 方法为什么走到现在

| 问题 | 关键记录 | 阅读提示 |
| --- | --- | --- |
| 基础模型为何漏掉细结构 | [首轮基线](experiments/2026-09-14-native-baseline.md)、[裁剪 / oracle / 直线对照](experiments/2026-09-14-crop-oracle-line-controls.md) | 区分基础模型、更多信息和特权相机的作用 |
| 多视图一致是否等于目标身份 | [候选关联](experiments/2026-09-19-multiview-candidate-association.md)、[ADR 0006](decisions/0006-multiview-consistency-is-not-identity.md) | 一致背景和高光仍可误认 |
| RGB 支持改善后为什么读取仍失败 | [9 月 30 日报告](experiments/2026-09-30-rgb-support-and-mixed-readout.md) | 保留歧义丢票与共同读取偏轴失败 |
| 稀疏点和混合表示如何处理 | [10 月 4 日 ridge sampling](experiments/2026-10-04-ridge-sampling.md) | 局部恢复伴随反例退化，不是当前默认方法的验收 |
| 何时完成开发可行性 | [G1 签结](G1-ACCEPTANCE-2026-10-17.md) | 已见开发对象、局部范围，不能当成盲测 |
| 如何组织研究验收 | [G2 定义](G2-2026-10-18.md)、[新对象预声明协议](experiments/2026-11-10-g2-limited-synthetic-acceptance-protocol.md) | 方法、输入、门限先冻结，保留失败 |
| 强配置是否消除方法收益 | [504 全批](G2-ACCEPTANCE-2026-11-09.md)、[756 全批](G2-ACCEPTANCE-756-2026-11-09.md) | 简单强控制、负结果与成本同时报告 |
| 新对象结果如何解释 | [限定合成最终报告](G2-LIMITED-SYNTHETIC-ACCEPTANCE-2026-11-10.md) | 收益小、端点残差、native 未决和 756 失败同样是结论 |

## 工程交付与复现层次

| 层次 | 入口 | 边界 |
| --- | --- | --- |
| 环境与结构 | [环境](environment.md)、[系统设计](architecture/01-system-design.md)、[任务与 Blender](architecture/04-runtime-and-blender.md) | 历史架构中的拟建项不自动视为实现 |
| 任务进程与宿主 | [离线 worker](G3-OFFLINE-WORKER-2026-11-05.md)、[宿主任务](G3-HOST-TASKS-2026-11-05.md) | 固定入口、归属、取消和显式导入 |
| unified 轴精修 | [任务接线](G3-UNIFIED-AXIS-2026-11-05.md) | 保存输入尾段，不是照片全链 |
| 32 个冻结比较 | [查看器报告](G3-ACCEPTANCE-VIEWER-2026-11-10.md)、[小型样例](../examples/acceptance/README.md) | 本机后台验证，不是人工体验或另一台机器验收 |
| 最新保存输入重算 | [source-aware 任务](G3-SOURCE-AWARE-TASKS-2026-11-10.md) | 两项 exact 和一项取消；live 仍未评价 |
| 完整照片任务 · 0.3.0 | [本轮任务报告](G3-PHOTO-TASKS-2026-11-11.md) | 一项既有 RGB 的全新完整计算、导入与历史恢复；独立实际取消，不是新质量验收 |
| 工作台 · 0.4.0 | [工作台报告](G3-WORKBENCH-2026-11-11.md)、[进度基准](PROGRESS-2026-11-11-03.md) | manifest 准备与接受独立副本；真实验收和剩余事项单列 |
| 本地试用与迁移 | [隔离试用](USER-TRIAL-0.4.0.md)、[交付预检](DELIVERY-PREFLIGHT-2026-11-11.md)、[发布审计](RELEASE-READINESS-2026-11-11.md) | 本机后台保存重开、同环境新目录准备；人工体验/第二设备/发布仍未完成 |
| 来源与展示 | [小型证据](evidence/README.md)、[绘图来源](assets/showcase/README.md) | 数据与几何未修改，不把局部图当全场景质量 |

完整照片任务、历史恢复及新交付版本的证据已追加到本轮报告；既有合成输入的工程回放不改写历史质量验证。

## 历史查阅与结论纪律

[实验报告目录](experiments/) · [开发日志目录](journal/) · [架构目录](architecture/) · [决策目录](decisions/) · [原文档总索引](README.md)

首页原先堆叠的 9 月开发进度已由本索引承接；对应报告和日志继续保留。G0 / G1 / G2 / G3 是工作阶段，工作量百分比不是精度。已读或已评分对象以后属于回归材料；旧失败不因后续阶段通过而改写。`.runtime/` 链接只定位本机证据，公开附件另行准备。

[返回首页](../README.md)
