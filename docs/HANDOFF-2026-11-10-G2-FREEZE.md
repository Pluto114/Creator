# 今日G2限定合成验收：方法先冻结

用户已确认独立实拍仍未准备，先完成限定合成验收。遵原架构05第11节，主线转入实验冻结，停止继续扩张今日未过开发门的joint_*研究候选。

已在新资产生成前封存方法：`.runtime/experiments/g2-limited-synthetic-method-20261110-001/method-freeze.json`，SHA `56ba529335428533862cb674e35fa73d43c410f86f54582bd9c19b0c18a5bdc8`。复用11/09同版本504重复/756强对照的source-aware pipeline，294份历史源核对一致。默认504，756强对照；两预定新资产coatstand01/plantstand01，各5输入视图，504两次fresh、756一次fresh，共6worker/144行。

另一协作代理按固定新拓扑独立生成输入和GT，沿用renderer和公开尺寸参考，非真实采集。目标端点/真实相机/生成器只在生成或评价域。方法提示由助手仅看RGB标注，两视图各3点，禁止GT投影或根据推理结果改点。新测试在方法冻结后开始，全部结果保留，不替换难例。

原质量门、25mm容差、2mm采样、gap25mm、epsilon=1e-12不变。输出重复性与strict追踪差异分开；旧trace未通过不追认。强配置、native对简单拟合、boundary独有贡献、端点/段数和成本均保留负结果。新数据若不支持固定收益则不能签GO，今天日期不代替证据。真实采集泛化及G3另计。

只补新增输入/批次绑定必要检查，不重新跑旧fallback全集或新增庞大审计。验收协议见 `docs/experiments/2026-11-10-g2-limited-synthetic-acceptance-protocol.md`。本页是生成前冻结说明，不是最终通过报告。
