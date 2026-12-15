# 条件圆柱证书的前提证据审计 · 2026-11-08 第五轮

本轮把上轮半径区间结果与原观测、相机和来源合同逐项绑定，检查它支持什么结论。新增 `rod_cylinder_premises.py` 和全库存runner，不重算半径、不重新拟合或匹配、不改变原来源、possible和两臂资格。旧冻结源、协议、输入和结果保持不变；不读取GT/评分或重新扫描旧1.544GB native JSON/gzip。

## 逻辑范围

上轮空交集否定的是：给定有限轴、数值相机、像素框以及“全部选边是同一无限圆柱前向切线”这组条件。由此排除某来源，需要另证该来源的所有允许解释都满足必要模型，并覆盖所有允许的对应、轴、相机和测量误差。单个点估计、一个选边解释的冲突不满足这个全称要求。

原detector输出的对比度、方向、邻行连续性、valid/ambiguous状态和量化半宽，是可核验的光度/采样记录；它们不认证物理侧轮廓、目标归属、恒定圆截面或总定位误差。标定validated状态、训练/留出RMS或p95/maximum残差不是对未知真相机或所有目标像素的确定误差上界。已有source-aware合同不强制圆柱，也不承诺全部未来归一化解释。

本轮不创建这些缺失证明的认证器，不把自由填写的certified=true、certificate或uncertainty元数据当可信证据。检查器没有自动升级入口；其产物是可追溯的前提缺项收据，不能接到旧来源剔除路径。

## API与绑定

`audit_cylinder_premises(proposal, views, frames, calibration, radius_audit)`。原accepted只读上轮完整radius审核结果，验证版本/政策、proposal摘要、views、按原政策投影的frame字段和axis来源散列。原hypothesis提供support/candidate/row/pair库存，逐pair检查两侧旧edge的全部索引、顺序和计数，并核对存储交集一致性；不调用任何几何审核函数。

逐pair保留完整selected_pair、除candidates外的原row元数据、全row语义SHA、pair SHA、原候选数、y、status/reason、polarity、width、左右x，以及原量化/physical_width_resolved/candidate_kind字段的presence/value。缺失、null、false和true分开；缺失不能补true，ambiguous不能变为来源拒绝。两条edge索引及旧radius收据绑定足以定位已有外区间，不重复复制整个逐边几何树。

相机记录取各case已绑定小rgb.json的calibration，runner核top cameras与calibration.cameras、并逐view核其K/E与传入views一致。保留原validated状态、solver RMS、训练/留出分数、convergence_certificate及可用声明范围。有限轴记录原finite.line点估计和原上游/finite轴差异；不存在相机/轴不确定集合验证器时，不声称这些集合已覆盖真实参数。未经验证的新声明保留其位置/值或原对象散列，但不改变结论。

输出包括observed_evidence、assumption_only、missing_verified_evidence、incompatible_scope、unverified_declarations、完整pair_evidence与计数。原accepted状态为missing_verified_premises；非accepted为unknown_original_finite_not_accepted（runner保留原399项，不调用该项前提API）。结构损坏、绑定不符或遗漏原边显式报错，不伪装为“无证据”。

必须列出的缺项：侧轮廓及同一目标归属、总边定位误差界、相机参数/射线包络、轴参数包络、来源所有允许解释都必须满足该圆柱模型的合同及覆盖证据。该清单针对已检查的legacy producer语义与输入范围，不声称搜索了所有外部证据。对有新增证书声明但没有验证器的情况使用not_verified，不把它写成不存在。

无论旧radius结果为空、非空或unknown，publication_allowed、source_exclusion_allowed、identity_decision_allowed均false。非空不证明可行，缺失前提不证明来源错误。旧identity/source终态原样引用，本轮的missing_verified_premises不覆盖旧终态。

## 全库存与验证

run `g2-cylinder-premise-inventory-dev-20261108-001`。冻结最终协议/模块/tests/runner及传递依赖，绑定旧radius plan/normal/两case产物和上轮已验小输入。445原baseline输出、474原来源、424回退映射全部保留；46原accepted覆盖201次支持视图、35,389次pair使用、70,778条edge引用。原399 rejected保留unknown，未进行新的几何调用；这不是认证通过率统计。

测试覆盖缺失/false/null的区分、伪认证声明不能升级、空与非空权限、原绑定/相机/边索引乱序或遗漏的拒绝、原unknown和rejected语义。另用明确构造的平面纹理合成反例验证：原detector可以给出有效双边光度记录，因此这些字段本身不能认证实体轮廓。合成反例是逻辑机制检查，不是实际192的物理解释，也不是新的研究正例或质量回归。

另以纯Fraction解析反例核对圆截面假设的必要性：沿z轴的直棱柱截面[-1,1]×[-2,2]，两相机位于(5,0,0)、(0,5,0)正视轴，其真正剪影射线给出不同等效圆半径平方5和5/2。焦距30px、各边±0.5px时，第一视图必要下界21025/4561>4，第二视图必要上界11025/3961<3仍不相交。即便已知是真剪影，非圆实体也可能产生正确的圆柱条件矛盾；此检查不调用生产半径算法，不声称复原任何现有候选。

最终normal只执行一次，失败另留新版本，不覆盖。非作者独立从原row/pair、相机和旧radius收据复核完整库存与状态，禁止调用生产前提审核函数替代独立验算。DeepSeek单次审查量词/反例逻辑，只提供两份旧源码，不看新实现/实际库存；其回复由root独立核验，不代替本地测试与非作者审计。

如审计确认现有证据不能认证关键前提，交接必须明确转向获取轮廓与误差证据的具体输入合同，停止在同一批数据上用额外距离诊断充当来源排除进展。本轮不提升G2正式验收、不修改进度口径或发布资格。
