# G2 统一计算入口复现 · 2026-11-05

**96/96 条完整图和原生轨道与冻结参考精确一致，0 执行错误。** 新 run `g2-live-seed-axis-dev-20261105-002` 完成一次正常计算及事后比较。[固定协议](2026-11-05-g2-live-seed-axis-protocol.md) · [完整结果](results/2026-11-05-g2-live-seed-axis.json) · [比较回执](../../.runtime/experiments/g2-live-seed-axis-dev-20261105-002/comparison.json)

此前三段结果需依次读取已保存候选，本轮新增单入口 `live_seed_axis.refine_graph`，将种子拟合/RGB 裁剪/准入、短孔恢复、候选排序在同一次调用中执行。排序、门限与几何规则不变。输入为已绑定的原量化父图、原始种子、实际点、局部相机和 RGB 分组。完整上下文摘要连同输入绑定一起核验；摘要是数据一致性依据，不是签名或不可信文件沙箱。

实际 profiler 记录 96 次统一调用、29 次 TLS 拟合、29 次裁剪、29 次准入、29 次短孔处理、96 次选择。恢复 3 个基底/上下文，局部恢复 14 次、缓存 15 次。选择状态 {"original_passthrough": 67, "original_selected": 23, "seed_selected": 6}。0 新模型、0 新评分；分数只在完整输出精确相同后复用，不能称本轮新测准确率。

原固定开发批结论保持：Aframe756 粗尺度 R=72.672310%、P=100%、误长=0，细尺度 R=58.645707%；truss504 细/粗尺度 R=93.090909%/96.121212%。这些数值来自已绑定的 11 月 4 日缓存评价，未新增收益。更早强基线仍有 12 条差距，boundary 相对 base 的独有贡献、完整同版本管线和独立固定测试仍未闭合。

freeze/normal/compare 外层实际耗时 8.895/526.349/10.214 秒。正常内计时 521.925 秒，包含原上下文恢复、输入摘要及 Python profiler；这是带验证的后处理复现成本，不是照片冷启动、模型推理或无插桩的产品延时。

8 核心合同通过。首轮夹具漏 row_members 导致 3 错误，补齐夹具后通过，核心未改。首次冻结计算旧评分文件摘要时被正常隔离钩子阻止；失败 run001 保留，run002 改为预登记已有参考摘要并在事后比较时核验，隔离规则不放宽。[真实五项日志](../../.runtime/work-logs/20261105-g2-main-001.md)

本机 DeepSeek 在独立工作区完成一次源码接口评审，通信/允许文件/输入完整性通过，实际未执行测试。主代理核验并纠正其“refit_abstained 不可达”的判断：准入拒绝会清空输出，正常经过 restore 的空输出分支，再保留原图。不得据此添加吞异常回退。[核验意见](../../.runtime/work-logs/20261105-deepseek-codex-review.json)

两份新 run 的 [粗尺度样例](../../.runtime/deliveries/g3-live-seed-review-20261105-001/aframe756-coarse-live.review.json) / [细尺度样例](../../.runtime/deliveries/g3-live-seed-review-20261105-001/aframe756-fine-live.review.json) 可供既有 G3 插件导入。导出格式校验通过，本轮未重新执行 Blender 生命周期测试。仍未提供照片输入、实时增强、任务取消或新机器复现。

本轮核心 SHA256 `cb0101e7c27788b1903016a1fb3af2c75cbffda88fa1eb496c269933bf654668`；正常记录 `a3f5b129687a2dbbeff4b48b7e3b959aaae64ab0164df5b7c61519a8d17d3999`；评价 `1f053c78ff01dc6808495af7c45a8c7d323a4bd0b4a4c413c306b66976b2fdf9`。源码快照和完整来源见 run 内 plan.json。G2 约 70%、G3 约 10%、总约 60%，正式阶段未签结。
