# G2 固定轴actual点球支持：真实反例协议

日期：2026-11-01，第三轮。run `g2-actual-ball-support-counterexamples-20261101-003`；入口`scripts/run_g2_actual_ball_support.py`，配置`configs/g2_actual_ball_support_counterexamples_v1.json`。核心`experiments/src/creator_eval/actual_ball_support_clip.py`，VERSION `actual-ball-support-1`，API `clip_graph(graph, points)`。本协议在正式反例结果前固定，不预写通过。

## 1. 一个问题与单一改动

既有occupied-axis有限支持将所有actual点投到轴上生成区间，没有按点到最终selected TLS轴的垂距区分支持。本轮只检验：把原1voxel轴向区间数值改为actual点周围1voxel欧氏球与固定轴的解析交集，再限制在原观测extent及每个父segment内，是否能保留正确恢复并去掉错误输出。

这是**新的支持政策**，不是恢复某个已验证物理半径或置信区间。对点的轴向坐标t和垂距d，只有d≤r时形成`t ± sqrt(r²-d²)`支持区间；使用原1voxel数值r，不扫半径。合并真实重叠球区间后与原segments相交，不作跨空区间包络、桥接、轴重拟合、候选重选或q修改，输出只能为原段子域。

前置正常诊断已经发现Aframe两个外段的13/17个actual点都在1voxel内，故“远轴点只凭轴向投影”并非已证实的完整根因；靠近轴的actual点也不等于真实目标成员。协议不因该观察换样例、调r或预判失败。

## 2. 两条固定真实反例与输入身份

先做以下两条此前已选择的实际缓存条件；不先跑96或50配置。

| 固定条件 | 用途 |
|---|---|
| legacy/chair01/756/base/0.005 | 保留上一轮quantized正确恢复，原R/P100/100 |
| legacy/aframe01/756/base/0.005 | 检验含224.335986mm误长的原3段输出，原R53.688029% |

父图固定为第一轮`g2-quantized-band-admission-dev-20261101-001`正常graph，**不串联第二轮失败的marked finite clip**。固定最终selected actual轴与原segments，并绑定原selected actual_points的count和SHA。两个points `.npy`复用本轮前置诊断恢复产物，正式freeze核验其与父selected point身份一致；不能用相近点集或新重选候选替代。

正式库存2新＋2缓存quantized＋2缓存strict，共6条。这是已见真实管线缓存反例，不是新独立对象、实拍、完整方法回归或未见确认。

## 3. 执行、实际成本与停止

先8项核心合同，再freeze→normal→evaluate各一次；两个新正常结果或明确失败全部形成后才评价。GT与旧分数不进入球支持判断，只在评价门中使用。未变共同/native与历史对照评分复用；变化的共同几何才新评分。

正式阶段只有2次clip，0点集恢复、拟合、reader、搜索、模型、标定、标注。**前置诊断并非0拟合：恢复Aframe历史fixed_seed_expansion点集实际重放1次seed TLS**，它不改变正式固定selected轴但必须独立计成本；其余恢复和核验调用以诊断收据为准。unit、诊断、正式批次耗时分列，不把正式0fit扩大为整轮0fit。

固定通过门：chair R/P100/100保留；Aframe容差外误长归零且R不低于父quantized的53.688029%；无执行/评分错误，相对strict无新增误长、guarded-gap或clean召回下降。原25mm曲线容差、2mm采样、25mm gap guard及世界米制坐标保持，无对齐；数值舍入按冻结runner处理，不新增物理容差。

任一失败立即停止本路线，本轮不执行后续96/50配置，不改r、q、points或候选挽救。完整两行结果、空输出/null/碎裂和错误均保留；误长下降不能抵消召回损失，实际点在球内不能被写成目标身份已证明。

## 4. 记录与进度

保存源码/配置/输入身份及五项日志：改了什么、实际跑了什么、对照来源、关键正负结果、下一步。历史成功/失败不覆盖，物理DeepSeek本轮0调用；新RGB/GPU测试不预记执行。

G2约70%、总约55%，未验收；工作包75/75/75/50/75与证据0/5完成保持。是否进入下一路线由真实两反例结果决定，不凭合同或文档数推进验收。
