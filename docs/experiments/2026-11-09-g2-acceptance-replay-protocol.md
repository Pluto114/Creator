# G2 验收冲刺：当前版本完整五案与重复性

用户要求G2加快进入验收。按architecture/05 §8–11收敛到固定协议、合理强基线、单因素对照、独立测试范围和失败/读取敏感性/成本。近期圆柱物理排除的额外前提不作为整个G2无限前置条件；本轮不使用该排除主张，不改变旧未决来源。

## 候选、库存与冻结

候选固定为 `rod_source_aware_pipeline: fresh-source-aware-native-pipeline-1` 与 `g2_source_aware_rgb_gap_pipeline: source-aware-rgb-gap-pipeline-1`。复用旧算法源码，不改阈值、支持域或来源资格；五案正常输入由 `g2_dual_family_plan.prepare_inputs` 验证。该通用pipeline虽文件名含gap，实际无case名特判。

固定r01/r02/r03/chair01/aframe01，25张原RGB、30个既有助手内部标记。两次新执行，每次五个独立worker、相同LARGE504/seed0，单GPU顺序；每案父方法与策略共享本次新标定/新DA3/新点云。每轨五案×6臂×2尺度=60行，两轨120行/次，共240行。原50配置与额外10 boundary配置在每轨每次完整出现，不以case、状态、评分择优删行。

臂为base、baseline、cylinder_support、depth_tls_single_span、depth_ransac_single_span、baseline_boundary；尺度为相机跨度比例0.0025、0.005。父/策略是同输入固定点父方法与source-aware整案路由对照；整案升级依赖baseline和cylinder两臂资格，不能称cylinder-free。boundary对baseline另列独有收益。

在真实运行前冻结新config、本协议、runner、重复性比较器、评价器及加载的旧算法源/测试；冻结输入、模型锁/权重/上游版本、环境信息和种子。PYTHONHASHSEED=0；记录而不静默更改TF32、确定性算法和线程设置。每case预算1800s，无自动重试；旧文件/失败不可覆盖。进程超时仅结束本作业及其后代。保留所有计划槽、worker退出、超时、错误及局部产物。

normal阶段禁止GT/evaluation/generator目标数据读入，只允许已有prepared收据声明GT路径/SHA，不能打开其内容。两次完整normal和来源核验完成、240槽无执行错误后，独立evaluate过程才可读取预声明GT。若正常失败，完整保存失败库存并阻断评分，不能将错误替为空预测。

## 重复性与成本

同机重复性与重建质量分别报告。比较两次全部case/轨/臂/尺度，精确绑定相机、观测、候选pool、预测数组dtype/shape/payload、points/IDs、context、route和完整graph/native语义。不使用allclose或事后容差。只有明确schema位置的执行时间/进程/本次产物路径可预先规范化；未知字段保留，不能广泛删除path/hash字段。原产物文件散列独立保留并验证，路径相关散列不伪称原文件逐字节相同。

重复性分两层：`output_repeatability_pass`要求完整库存、无执行错误、相同输入/模型/环境，以及全部native状态/段、完整graph/pre-graph、路由和unified输入绑定相同；`repeatability_pass`另要求完整追踪语义相同。integration和case-normal中仍含时间/路径派生的原SHA，严格追踪比较可能不通过；原散列继续用于每次产物绑定，不删除或伪造为相同。追踪not_verified不等于几何输出非确定；输出门通过也不能写成全部追踪一致。两层状态均报告，不在结果后放宽规则。

仅允许在原native-flow写盘前临时注册只读observer，对已存在JSON对象做增量语义散列；不改对象、原写盘或算法调用，finally恢复writer。不复制整个大对象、不重扫旧/新大native，原文件字节SHA与语义SHA分列；观察器计入本次实际时间。相等空输出或弃权属于可重复的空/拒绝结果，单列统计，不能宣称恢复或改善。比较器不授予quality/G2 GO。若不一致，保存差异并报告，不能按结果追加循环试跑或挑选最佳repeat。

逐worker记录外层进程到产物时间；标定、模型load/inference、完整integrate、内部native、controls、context/boundary和readout时间按实际可测字段列出。模型进程的CUDA peak与主机进程信息注明范围；未测项目为null+reason，不补0。10个新worker为进程冷启动，但不宣称OS磁盘缓存冷启动。端到端含进程启动，排除人工采集/首次安装下载；同次父策略共享及精确复用单列，不把旧缓存成本当新算例加速。

## 评价及已有阈值

复用冻结 `fixture_physical_metrics.POLICY` 与既有 `score_geometry`，不新造主指标阈值。全部240行共同/native槽均保留；base没有独立native中心线，正常行保留其complete/base/空段约定，评价另显式标applicable=false，不能评分成方法恢复失败或成功。固定对齐和GT范围沿原合成合同。评分仅可在所有正常结果与实际来源绑定通过之后进行，GT在独立评价进程使用，不反馈到本轮方法。

逐repeat沿11-06完整五案development gate：策略共同输出相对同批base/TLS/RANSAC，clean正例召回无下降、所有控制误长/守护缺口无增加；baseline或boundary相对base至少一项恢复增益。另沿11-07同输入保护：策略相对同臂父方法，共同及适用native轨均无clean召回损失、误长或gap增量。数值差判定仍用既有1e-12（指标差审计epsilon，非几何精度放宽）。两repeat分别报告，不能平均掩盖任一次退化。

native简单拟合强对照、boundary独有收益、两尺度敏感性、逐case失败/弃权/误长/端点/段数全部列出；不使用P/R替代有限结构检查。完整G2主张不由本development gate单独授权。两次完整运行只证明这组已见输入和当前机器；不是独立实拍、跨机器或未见固定测试。

## 阶段决定

本轮进入验收候选冻结与实测阶段。预定交付：240槽正常库存、精确重复性报告、同批强对照/父策略消融、成本和失败表、独立审查、五项证据状态及下一批独立输入合同。用户表示独立输入尚未准备，明确记为待补。既有gap02 native空、boundary历史独有收益0等负结果仍保留；本轮未执行的条件不作新通过声明。

可完成本批验收演练，不等同完整G2 GO、稳定版本推广或G3签署。若收益不稳，按权威Gate口径保留失败、收窄贡献主张；不得因用户催进度而改质量门或把同机复现充作独立验证。
