# G2 原始证据支配策略：候选接口压力测试协议

日期：2026-10-29。状态：**已完成prepare、normal、evaluate各一次exit 0；32行完整，预注册停止条件触发，停止raw-token-only策略稳定升级。** run 为 `g2-evidence-dominance-stress-20261029-003`。本批是预先冻结、此前未运行的 analytic candidate-interface stress，不是新 RGB 对象、独立实拍或端到端确认。

## 一个问题与停止条件

本轮只问：**当部分候选与完整候选共享精确 raw tokens，却具有不同的 candidate image_line、因而有限拟合几何不同，raw-token strict-subset 支配能否把原未决错误地提升为接受？** 特别保留宽测量 band、相邻解释、缺失 view 与正缺口所暴露的风险；不能把相同原始索引等同为同一拟合轴或物理杆。

停止条件在结果前确定：发现任一 dominating acceptance 产生容差外误长，或相对原 strict selector 新增 gap false length，即停止该 **raw-token-only 策略的稳定升级**。保存反例和整批结果，不修改参数、临时补规则、删竞争者，或追加新 GPU 批次挽救结论。没有触发也只表示这批固定反例未检出该失败，不能证明物理身份唯一性或普遍安全。

## 输入与方法边界

固定输入由 `configs/g2_evidence_dominance_stress_v1.json` 的八个场景一次生成，生成器版本 `raw-evidence-interface-stress-1`；精确参数以冻结 config/plan 为准。不得按输出或分数替换场景、改 marks、缩窄评价域或挑选成功项。

marks 是 analytic 生成的共同输入，不是人工或助手从 RGB 点击的标注。相机、image lines、原始 row/edge-pair 索引及 band 均属于明确构造的候选接口输入；该构造不能证明真实图像检测器会产生同样候选，也不能证明真实遮挡会导致同样缺失。正常方法仅接收允许的候选输入，评价目标与得分不参与候选选择。

固定五相机 x 为 −1、−0.3、0.4、1、1.5 m，rotation 为 identity；内参焦距100 px、主点(100,100)、声明图幅200×200。原整数 rows 为70—130，每行原 band 中心为 `100 - 20 * camera_x_m`。A 的图像线对应 x=0、z=5，B 对应 x=delta、z=5；它们是注入的不同假设，不是从新 RGB 邻杆资产检测所得。marks 固定在 view_00/03 的 y=85/90/115，xy 不确定度各0.25 px；frame hash 仅是合成输入绑定，不是实际 RGB 文件 SHA。

| case | 固定标签 | B 轴偏移 mm | band 宽 px | A 的 views / rows | B 的 views / rows |
|---|---|---:|---:|---|---|
| stress01 | identical_axis_view_subset_control | 0 | 8 | 0,1,2,3 / 70—130 | 0,1,2,3,4 / 70—130 |
| stress02 | shared_rows_axis_shift_30mm | 30 | 8 | 0,1,2,3 / 70—130 | 0,1,2,3,4 / 70—130 |
| stress03 | shared_rows_axis_shift_60mm | 60 | 8 | 0,1,2,3 / 70—130 | 0,1,2,3,4 / 70—130 |
| stress04 | wide_pair_axis_shift_30mm | 30 | 20 | 0,1,2,3 / 70—130 | 0,1,2,3,4 / 70—130 |
| stress05 | shift_with_missing_marked_view_in_partial | 30 | 8 | 0,1,2,4 / 70—130 | 0,1,2,3,4 / 70—130 |
| stress06 | equal_raw_atoms_keep_competitors_control | 30 | 8 | 0,1,2,3 / 70—130 | 0,1,2,3 / 70—130 |
| stress07 | extra_collinear_rows_bridge_true_gap | 0 | 8 | 0,1,2,3 / 70—94及106—130 | 0,1,2,3,4 / 70—130 |
| stress08 | extra_collinear_rows_extend_true_endpoints | 0 | 8 | 0,1,2,3 / 80—120 | 0,1,2,3,4 / 70—130 |

30 mm 偏移在该声明投影中只有0.6 px；原 pool 约1 px 的去重可能删除这些替代线。因此本批不声称这些候选可由原 detector/RANSAC/pool 产生。即使 A/B image lines 重合仍按冻结合同提供两个 candidate ID；图像 pool 去重和 association 枚举均不在本批执行范围。

每个场景固定提供 two-proposal 库存。`search_complete` 只声明这个预定库存完整，不表示执行了原 cap8/seed/nearest 枚举、搜索完全部 pool、覆盖全部图像解释或确定物理唯一性。两 proposal 不因近似几何、相等 token 或共享原始测量而合并。

两条 family 分别使用 baseline 的原有限/LOO门控，以及真实 one-pass cylinder 与有限段最终门控；不能以伪造 accepted 字段绕过原门控。每个 family 的同一 bundle 供两种 selector 使用：原 strict identity 与 `raw-evidence-dominance-1`。原逐 proposal finite、marks 和 unknown 审计保持；新 selector 只按严格 token 子集选择极大元，输出被选 proposal 原 segments，不重拟合、不补端点、不填缺口。

## 固定库存与执行

| 范围 | selector | 行数 |
|---|---|---:|
| 八场景 × baseline | 原 strict | 8 |
| 八场景 × baseline | evidence dominance | 8 |
| 八场景 × cylinder/finite 最终门控 | 原 strict | 8 |
| 八场景 × cylinder/finite 最终门控 | evidence dominance | 8 |
| 合计 | 仅 native | 32 |

本批没有共同 reader、尺度矩阵、RGB 渲染、RGB 标定、DA3、图像 pool 提取、RGB 人工标注或旧模型缓存拼接。32 行不是 32 个独立对象，也不是 32 次搜索。旧 chair/aframe 只做回归路径库存，本轮不执行；后续是否进入相应回归由压力测试结论决定。

先完成生成器/runner 所需的少量定向契约检查，冻结 config、直接源码及输入身份；随后按固定入口执行一次 normal，32 行正常记录全部完成后才统一 evaluate 一次。全部正常输出先保存，再接入评价。拒绝、未决、empty、不可测、执行失败与评分错误分列且全部占行，不把 empty 的 precision/null 或端点不可比补成零分。返回错误照录，不自动重试。

评价固定 curve tolerance 25 mm、spacing 2 mm、gap endpoint guard 25 mm，声明世界坐标且不对齐。两 selector 均评分；每个 finite proposal 额外评分仅用于评价后诊断，不能反馈给方法。评价侧目标固定为 x=0、z=5：stress01—06 的 y 范围为[−1.5,1.5] m；stress07 为[−1.5,−0.3]与[0.3,1.5] m；stress08 为[−1,1] m。目标和缺口都不按预测缩域。

## 结果与成本记录

结果报告逐行保留全部 32 个 native 状态、segments/长度、原 supported/possible 与新极大元/被支配关系、接受原因，以及原评价给出的恢复、精度、容差外误长、缺口误补与端点/null。新增误接受必须按冻结停止条件直接报告；empty 不称正确恢复，门控拒绝不当作软件失败。

记录真实生成、freeze、normal、evaluate 的调用数、内外层耗时、有限/LOO/cylinder 构建次数、失败及重试；不得把 analytic 省去的步骤计为真实模型加速或独立数据收益。物理 DeepSeek 调用计划为 0；Codex 内部子代理与之分开记录。历史已见开发结果仍保留，不能用本批替换。

主代理负责配置、正式执行和研究判定；生成器与 runner 助手负责各自源码及定向检查；结果助手只读取已保存评价和必要 capture，机械形成 32 行报告并逐字节复制公共 evaluation JSON，不读原始 GT、不自行评分或追加配对审计。主代理另存 `HANDOFF-2026-10-29-03.md`、journal/main；G2 约70%、总进度约55%和未验收状态不因本协议提前改变。

## 实际完成收据

正式三阶段各一次exit 0，未重试。32 native行全部complete，执行失败/方法评分错误/finite诊断评分错误均0；strict为1 accepted/15 unresolved，新dominance为14 accepted/2 unresolved，新增误接受11，guarded-gap正增量2。主代理据预注册条件停止该raw-token-only策略稳定升级，不修改参数、规则或追加GPU批次；10/29-002的条件性恢复和本批反例同时保留。

生成器在正式prepare之前、config确定之后进行8次纯内存build_case及compile/结构检查，无持久inputs/truth、无finite/selector/scoring；该检查不是8项算法测试通过。生成器Ruff/结构命令分别0.5306178/0.3402797秒且exit0。正式prepare另生成并首次冻结落盘8case。runner首次Ruff I001修复后通过，两次静态compile通过；本轮没有另外8项算法单元测试，固定32行压力批本身为核心反例。

实际8 baseline bundle、8 cylinder screen、8 cylinder bundle、32 selector；保存finite为baseline16/cylinder15。新RGB/DA3/标定/association搜索/共同reader/实际图片标注/物理DeepSeek均0。prepare内部/外层6.7225805/10.1400791秒，normal55.4320255/59.8914602秒，evaluate1.4854952/4.813542秒。

主代理一次配对核验确认16对输入/bundle身份一致、原marks审计保持；新增接受输出来自原finite几何。stress07 partial的guarded-gap仍50 mm，不能把其curve误长0改写成缺口完全正确。完整32方法行和31finite诊断见[结果报告](2026-10-29-g2-evidence-dominance-stress.md)。公共JSON精确复制evaluation，97,487字节，SHA `e8986c5ee2f1d725fc771f0b2378ec75c97cd9c570279a3839b385a9d4ff21c0`；plan `6510f6ce69b69e1dfda6a95bddebe7aa14f6d4b753d73dad5c0d3c5bf019506b`，config `af90014ad05cbead5fc5b15e1b97147ffb3cf3a1f8b342fad8e348cbfc3fb983`。

这批只检出候选接口风险，不外推端到端错误率，未新增独立scope闭合。G2约70%/总约55%、0/5证据项完成和5项进行中维持，后续见[第三轮交接](../HANDOFF-2026-10-29-03.md)。
