# G2 共同轴分层残差试验 · 2026-11-09

**本候选不保留为升级方案。** 完成两分辨率、五个已见案例的240条保存输入回放，0执行错误、0评分错误；召回、误长、受保护gap没有新增收益，12条端点最大误差略增。保持原504研究候选，正式G2仍未签结。

## 方法与范围

新run `g2-balanced-seed-axis-dev-20261109-001`，基准HEAD `ad511dcaf0b9dcc6c4038ce534c11deb19c6650d`。只改变 admitted_seed 路线的original/seed二候选选择：保持原图像带超出量前两级排序，在长度之前插入同一支持集上的分层平衡Huber残差。原seed与actual排除seed各自去重、按原体素生成代表；非空层等权，尺度δ等于原voxel_size。不同训练集的RMSE不再直接竞争。这是预声明启发式，不是物理误差证书。

原reader候选池、seed拟合、实际点投影占用区间、RGB裁剪/桥接、接纳和两条委托路线不变。完整复用旧504/756的repeat 0、5案、6臂、2尺度与parent/strategy输入；没有新RGB、DA3、base、native、reader分组或关联搜索。r01/r02/r03仍属同一对象族，不能称独立盲测。

[冻结协议](experiments/2026-11-09-g2-balanced-seed-axis-protocol.md) · [配置](../configs/g2_balanced_seed_axis_v1.json) · [新模块](../experiments/src/creator_eval/balanced_seed_axis.py)

## 实测结果

| 比较 | 数量 | 召回损失/误长增长/gap增长 | 收益 |
|---|---:|---|---|
| 新common vs原同槽common | 240 | 三项均0；包含非clean在内的召回下降也是0 | 召回、误长减少、gap减少均0 |
| 新strategy common vs同分辨率base/TLS/RANSAC | 180 | 三项均0 | 78召回收益；18误长减少，与原方法的收益口径区分 |
| 新parent common vs同分辨率base/TLS/RANSAC | 180 | 8 clean召回损失、4误长增长、0 gap增长 | 58召回收益、10误长减少 |

各项是比较计数且可重叠，不是独立样本。控制比较中的收益不能归因于本轮新排序，因为同槽原方法的三项主要指标没有变化。native状态、来源、几何及评分240条全部精确不变。common空0；适用native空48，另40个base-native为不适用，不能算恢复成功。

22条common几何改变，均从旧seed改选original：504 r01细尺度6条，504 r02粗尺度10条，756 r03细尺度6条。段数变化0；可配对的端点最大误差12条增加、4条减少，76条无法作端点一一配对比较。增加最大约0.4405mm（r01方法臂从6.5325mm到6.9729mm）；r03方法臂增加约0.1155mm。不能把“主要指标持平”写成“几何完全相同”或“所有诊断零退化”。

756 r01三方法臂的细/粗common仍为R约97.3%/69.1%、P约97.6%/69.4%；r02粗尺度各臂约1.987mm受保护gap误长仍在。此前的756退化没有被本方案修复。候选保留门要求完整执行、原同槽保护且至少一项召回/误长/gap改善；本轮因无改善而失败，不调整门限挽救。

## 执行、核验与成本

prepare首次成功，310源、231直接输入，wall8.0354秒。正常回放首次完成，wall616.3164秒（10.27分钟）；80次独立refiner调用、160次本轮精确输入复用。实际进入31次TLS、62次admission、31次RGB裁剪、31次桥接、25次新选择器与49次原选择器；其中独立路线25 admitted、6 rejected、49 passthrough。原库存路线为86/24/130。拟合等计数由精确代码对象的函数进入事件记录，含失败路径；复用行不重复累计旧耗时。

refiner调用及调用后输入校验合计427.5511秒，是总wall的嵌套部分；504/756 A-frame各用355.8963/145.3186秒。不能从两次耗时差推断分辨率加速或算法复杂度下降。此保存输入回放与新RGB端到端运行工作量不同，不报告端到端提速倍数。无新GPU模型；未测主机峰值、功耗、利用率或纯算法/序列化分离成本。

统一评分wall23.4903秒，105次新几何score+335次本次精确几何评分复用，共440适用common/native评分；明确引用240条预选旧评分，40个base-native不适用。正常输出、完整库存和来源绑定通过后才打开旧评分及GT。

28项最终唯一测试（算法11、回放8、评价9）通过，Ruff通过。算法和评价测试首次通过；回放测试先6项、计数补强后6项、最终8项均通过。前置输入库存脚本首次因import路径缺失失败，修复新helper后240条绑定全部通过（94.0962秒）；首次runner Ruff失败后修正新源并通过，原日志均保留，不能写“整个研发过程零失败”。无真实正常运行或评分重试。

非算法作者静态审查12项与9个源/协议绑定通过；非评价作者独立从physical字段复算7092项检查，完整240同槽、360控制、240 native、240有限结构记录及summary匹配。该复算者是算法作者，角色已明示，不冒充算法独立评审。DeepSeek只读三个旧源快照；采纳其“训练支持不同不能直接比RMSE”的提醒，未采纳具体替换方案，并纠正same band身份不等于same excess、最少体素数、raw点与体素代表最优性等误读。无安装、提交、推送，也未重开大native文件。

## 后验候选定位与下一步

另完成完整候选库存再评分的后验诊断：240槽中86对已存original/seed，共172候选；130 passthrough、24 rejected_seed明确排除，未伪造不存在的第二候选。42次新几何评分+130次该诊断精确复用，0评分错误、0选中指标绑定不一致；诊断评价wall8.6005秒。这些是额外诊断评分，不能混入主run的105+335计数。

22对未选候选在原主要指标口径有保护收益，全部来自r01（504两条、756二十条）。特别是756策略baseline/cylinder_support/baseline_boundary的两尺度，未选seed均为R/P100%、误长/gap0；其端点最大误差约23.61/22.11mm，仍明显大于同槽native约6.22mm。**r01的当前池中已有较好召回候选，长度优先与本轮平衡Huber均未选中；不能再笼统归因为候选不存在。** 这是已见GT上的后验定位，不是已实现的提升，不能按这些分数替换输出或把seed无条件设为优先。

r02的756粗尺度baseline/cylinder两候选均R/P100%、2段，gap误长同为1.986755mm。seed虽把最大端点误差从约18.08/17.71mm降低到11.65/11.28mm，但没有消除gap侵入；**仅二轴排序不足以修复该有限占用区间问题。** 两个问题须分开推进：r01需要与拟合支持偏置区分开的候选核验依据和反例；r02需要显式保留有限段/占用区间及端点来源，不能只调排序或放宽容差。

[候选库存](../.runtime/diagnostics/g2-balanced-seed-axis-alternatives-20261109-001/candidate-inventory.json) · [全部后验候选评分](../.runtime/diagnostics/g2-balanced-seed-axis-alternatives-20261109-001/evaluation.json)。原生有限几何若作为新候选，仍须验证空native、截短、越界及带缺口反例，不能无条件优先native。

独立未见对象/实拍包仍未提供。五案504/756强对照与504重复性已完成，不再列为待补；单次本回放不新增端到端重复性证据。G2工作量估计维持75%（70–80%），总体约65%（63–70%）；这不是验收通过率。

[正常输出](../.runtime/experiments/g2-balanced-seed-axis-dev-20261109-001/normal.json) · [评分](../.runtime/experiments/g2-balanced-seed-axis-dev-20261109-001/evaluation.json) · [非评价作者复算](../.runtime/experiments/g2-balanced-seed-axis-dev-20261109-001/independent-review.json) · [质量摘要](../.runtime/diagnostics/g2-balanced-seed-axis-root-20261109-001/quality-summary.json)
