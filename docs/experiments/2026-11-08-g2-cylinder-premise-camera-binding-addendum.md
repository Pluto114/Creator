# 前提审计的双相机绑定补充合同

本文件补充 `2026-11-08-g2-cylinder-premise-protocol.md` 的相机绑定部分，替代其中“原RGB标定K/E必须与native views精确相等，否则报错”的初稿要求。其余原协议保持不变。原协议已被独立合成反例冻结，保留原文件及散列；本补充与最终模块/tests/runner一并进入新normal的冻结依赖。

第一次全库存preflight失败，未调用前提审核或几何算法、未创建新normal。两case共10条相机记录中，rgb.json顶层cameras与calibration.cameras完整相同，但标定矩阵与半径算法所用native views矩阵均不完全相同。两套K都是3×3、E都是3×4，是真实存储数值差异，不是齐次行形式不同。原记录、首次失败日志及修订前模块/tests/runner/协议快照均保留。

最大K元素差约3.15821e-5，E差约2.32778e-7以内；这些是两个点估计的差值，不是误差硬界，也不证明物理等价或正确性。不能设浮点容差把它们视为同一相机，也不能改原矩阵使检查通过。native数据所称export/lifted来源仅作为原记录，本轮不据此推断或验证导出转换。

最终API和runner对每个view分别保存：

- 原RGB calibration camera的K/E、整体SHA和矩阵SHA；其原state、training/validation分数和solver RMS只属于这套标定点估计。
- 上轮radius receipt所绑定native view camera的K/E及矩阵SHA；继续使用上轮原值，只作为条件几何的固定点估计。
- exact equality布尔、不同矩阵元素的索引和双方原值；转换关系标为not_verified，不把差值当作不确定集合或置信界。

相同view/frame/calibration ID和原顺序、RGB及半径receipt绑定必须严格验证。顶层cameras与calibration.cameras仍须精确相同。结构损坏、错ID/顺序、上轮radius输入散列脱绑继续报错；本次已观测的数值相机不同改为显式记录两个证据适用范围，不能把标定分数或validated标签转移给native相机。

测试必须覆盖两相机相同和不同、差异元数据完整保留、分数作用域不混用、输入不被修改及错ID/旧radius绑定的拒绝。normal继续只执行一次，全部445/474/424库存、46次前提审核及35,389原pair/70,778edge引用不变。所有资格与来源权限仍false；本修订发生在新正常审计之前，不根据审核结果改变门限。
