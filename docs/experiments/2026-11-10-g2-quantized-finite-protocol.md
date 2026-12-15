# 2026-11-10 三态量化有限段裁剪：冻结方案

目标为修复“缺少支持即裁剪”的错误推论。输入是固定原504/756 repeat0正常输出与保存RGB/相机/链关联，240槽位（两轨、五案例、六arms、两尺度、两分辨率）。新run `g2-quantized-finite-dev-20261110-001`，新源quantized_finite_support；旧run和旧评分门不动。

每个原父段依原投影membership事件切分参数cell，使用原y±0.5量化row规则和原水平1px padding。每个saved assignment/view的状态：存在该链的观察band且投影落至少一个band内为支持；存在该链band但投影落全部band外为矛盾；缺行、unknown/absent、缺本链band、非正深度或视野外均未知。NaN不是负证据。

某assignment的矛盾视图数若大于视图总数减原minimum_views，表示即使所有未知都变支持也无法达原支持门。仅当所有saved assignments都满足该条件才删除cell。该反证针对固定已观察band模型，不证明物理断口或目标身份。每个原父段单独处理，绝不跨父段填gap，不从旧bridged_length汇总授予新桥接；父段内部未知保留既有几何。保留的原0/1端点复制原坐标，避免重算漂移；数值边界不明确应明确失败，不变为空成功。

正常阶段不得读GT/evaluation/生成目标，不新增RGB、DA3、reader、关联搜索、拟合或native调用。不读巨大native-flow JSON/gzip。完整源SHA/上下文完整内容指纹/原始row与native绑定，错误缓存但不隐藏，240槽全保留，任何未完成/失败阻止评价。prepare冻结源/必要测试/本协议；后续禁止修改或覆盖run。

只做六项必要新机制合同，不重复运行旧通用测试套件、不再另建几万项独立审计。正常240全封存后一次评价：旧sampled政策和epsilon=1e-12保持；完整对照original240和历史finite_only240，360个同批控制，保留全部端点、分段数、不可比和native结果。连续计量作为独立诊断，不替换旧保留门。历史评分只引用并核原normal/row/GT声明/政策SHA，不重算历史。新sampled与continuous各440个适用common/native槽位，使用相同几何精确缓存；base-native N/A不能算成功。

固定判定：对原始无受保护召回损失、无false/gap增长且有声明收益并native全同，才可声明开发保留门通过。与旧finite比较仅用于量化已知回归修复，不代替对原始保护。形式G2/独立验收仍未签署，独立实拍数据尚无路径。本轮不按评分调阈值、不按case回退、不追加无关测试；如失败保留，下一方法新源新run。

分工：DeepSeek承担四份源的字段/策略重复映射和最多六类必要边界用例整理，禁止GT/评分、真实数据和命令执行；Codex实现核心算法并执行一次必要测试、完整推理/评价。交付核验只保留必要文件SHA/范围/真实结果，不将模型建议作测试证据。
