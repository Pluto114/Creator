# G2 共同轴候选分层残差试验 · 2026-11-09

本轮是已见开发数据的单因素算法试验。新run `g2-balanced-seed-axis-dev-20261109-001`，旧代码、输入与结果不修改。基准HEAD为`ad511dcaf0b9dcc6c4038ce534c11deb19c6650d`。

## 预声明变更

仅改变已接纳的original/seed二候选选择。保留原标记带接纳、raw maximum band excess、excess RMS的前两级排序。第三项改为两个候选在完全相同支持点上计算的分层平衡Huber残差；之后才比较负prebridge长度及坐标，完全同分保留original。

令S为精确去重的原seed，E为精确去重actual排除S。分别沿原voxel_size和origin计算体素均值代表，同一S/E代表、权重和尺度用于两个候选。每层计算到候选无限轴的垂距r，u=r/v，h(u)=u²/2（u≤1），否则u−1/2。总分为非空层mean(h)的等权均值；E空时只用S，不补零。保存两层点/代表数量、SHA、每候选各层及总分。

50/50分层和δ=v是预声明启发式，不是物理真值或无偏估计。禁止按case、臂、分辨率或评分更换权重/尺度；不使用各候选不同训练集上的RMSE直接竞争。原seed拟合、RGB clip、bracket、admission不变；rejected_seed和passthrough保持旧机制。早期reader候选池、原生有限端点、occupancy半径及RGB桥接策略不变，本轮不能宣称解决所有端点侵入。

## 数据与执行边界

预选旧504 run `g2-acceptance-replay-dev-20261109-002`的repeat 0与756 run `g2-acceptance-756-dev-20261109-001`的repeat 0。两分辨率×r01/r02/r03/chair01/aframe01×parent/strategy×base/baseline/cylinder_support/depth_tls_single_span/depth_ransac_single_span/baseline_boundary×0.0025/0.005，共240行，不能因失败或无改善删行。

重用已封存pre_admission/pre_unified图、原seed/actual数组、原RGB观测/校准与association。恢复local_context并要求原输入内容SHA完全相等。新refiner重新构建候选；本轮相同输入精确复用须记录，不能当作新拟合。无新RGB、DA3、base、native、共同reader分组或关联搜索。不得读取大native-flow JSON/gzip。正常阶段禁止GT、evaluation及生成目标数据；源快照、完整输入绑定和240行normal封存通过后才能评分。

保留每个失败、异常、调用计数、墙钟时间；不覆盖失败、不自动重试。无有效输入不得改成空的成功结果。预算及原校准/身份检查不放宽。无安装、提交或推送。

## 验证和判定

先验证短而笔直偏轴seed、少量远端点、空扩展层、精确重复/顺序变化、完全同分、非法绑定、正常/拒绝/passthrough路径。测试只说明这些输入契约，不代表物理准确性。不同坐标密度变化不承诺不变。

评分沿用原25mm曲线容差、2mm采样、25mm gap endpoint guard及1e-12比较epsilon，不对齐预测。对全部240行比较新common与原同槽common，native必须逐值保持；报告召回、误长、gap、段数、端点、空结果和成本。相对同分辨率、同track的base/TLS/RANSAC比较另列，不合并parent/strategy掩盖退化。旧评分仅作为明确预选引用，正常输出完整校验之前不得读取。

本候选通过开发保留门须：全库存执行/评分成功，所有同槽common比较无clean recall损失、误长/gap增长，至少一项恢复收益或误长/gap下降。强控制与有限端点/段数结果独立展示；保留门不等于独立验收、默认升级或正式G2签结。若有退化则保留负结果，不能调整该run规则挽救。单次保存输入回放不证明新RGB端到端重复性。五案不是五个独立对象，r01/r02/r03同族。

## 协作

Codex负责协议、完整执行、集成与最终判定；并行代理分别负责算法、回放及质量核验。DeepSeek仅审查批准的旧源码快照，无真实数据、GT、命令执行权，回复须由Codex核验。
