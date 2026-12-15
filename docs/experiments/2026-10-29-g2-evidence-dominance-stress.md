# G2 原始证据支配策略：候选接口压力测试结果

2026-10-29，run `g2-evidence-dominance-stress-20261029-003`。prepare、normal、evaluate各一次exit 0；32条native记录全部complete，执行失败、方法评分错误、finite诊断评分错误均为0。**预先登记的停止条件已触发，停止raw-token-only evidence dominance的稳定升级。** 本轮不修规则、不扫参数、不追加GPU批次。

原strict selector为1 accepted/15 unresolved；新dominance为14 accepted/2 unresolved。11条新增误接受均由strict unresolved转为新accepted；两条新增guarded-gap误补为正。全32行合计15 accepted/17 unresolved。这里的11是固定接口场景×family的记录数，不是独立对象计数或端到端错误率。G2约70%、总进度约55%，未验收。

## 冻结范围与适用边界

八场景精确配置见[预注册协议](2026-10-29-g2-evidence-dominance-stress-protocol.md)。每场景先声明两个注入候选A/B，baseline及真实one-pass cylinder/finite最终门控各形成bundle，原strict与新dominance使用同一family bundle。没有共同reader、处理分辨率矩阵、RGB、DA3或新人工标注。marks是analytic membership claims；frame hash为合成绑定，非实际图片SHA。

`search_complete`仅声明预定two-proposal输入库存完整，不是原pool或association穷举完成。不同candidate image_line可以选择相同raw tokens并得到不同有限轴；30 mm偏移在声明投影中为0.6 px，原约1 px的pool去重可能删除这些替代线。本批没有验证它们从真实图像pool产生的可达性，也不把注入几何称作新的RGB邻杆资产。

curve tolerance固定25 mm、spacing 2 mm、gap endpoint guard 25 mm，声明世界坐标且不对齐。正常32行先完整保存，之后才评价两种selector；每个finite proposal的额外评分只作评价后诊断，未反馈给选择。结果助手仅格式化已保存评价/收据，不读取原始GT、重评分或另做配对审计。

## 关键正负结果与研究判定

- stress02/04/05两family及stress03 baseline共7条新增接受偏移轴，R/P均0/0，容差外误长各2.995 m；30 mm偏移端点误差约30.104 mm，60 mm偏移约60.052 mm。
- stress07两family均选B的单段，R100%、P81.654%，容差外误长约549.908 mm、guarded-gap误补550 mm，端点因边界数不匹配为null。A的两段finite诊断误长为0，但仍有50 mm guarded-gap误补，不能称A缺口完全正确。新方法相对strict空输出的guarded-gap增量为550 mm，而不是与A作差。
- stress08两family新选B，段长2.9975 m，R100%、P68.379%，容差外误长约947.842 mm、端点500 mm；A原有限段长约1.9975 m、容差外误长0。
- stress01同轴子集对照中新方法两family接受B，R/P100/100、误长0；stress06相等tokens两family在两selector下均未决。stress03 cylinder门控挡住B，仅保留A，两个selector均接受A且误长0。这些对照与失败一起保留。

主代理一次配对核验（`.runtime/work-logs/20261029-g2-main-003.json`）确认16对input/bundle SHA一致、16份原marks audit逐项保持；每个新accepted输出的评分与被选原accepted finite proposal相同。11个新增误接受所在bundle均有finite accepted、curve recovery>0且容差外误长0的partial，但不据此宣称partial缺口零误差。本报告引用该核验，不重复执行。

风险来自把raw token严格包含关系提升为可选择的几何解释：索引包含本身不约束image_line重拟合后的轴、真实端点和缺口。本批只定位接口上的反例，不证明全部实际图像都失败。10/29-002的条件性开发恢复与这批反例同时保留；停止该raw-token-only规则的稳定升级，不回写历史结果。旧chair/aframe本轮只盘点回归路径，未执行；未增加独立对象、实拍或端到端确认，工作包75/75/75/50/75、G2约70%/总约55%、0/5完成和5项进行中保持。

## 冻结身份与执行成本

| 身份 | SHA-256 |
|---|---|
| config | `af90014ad05cbead5fc5b15e1b97147ffb3cf3a1f8b342fad8e348cbfc3fb983` |
| plan | `6510f6ce69b69e1dfda6a95bddebe7aa14f6d4b753d73dad5c0d3c5bf019506b` |
| normal | `dab557b7ead133d64432fc9965ec28a5b6deccece95278deb386aa7a29f7214a` |
| evaluation / 公共JSON | `e8986c5ee2f1d725fc771f0b2378ec75c97cd9c570279a3839b385a9d4ff21c0` |

生成器在正式prepare前、config确定后执行一次Ruff和一次compile/纯内存结构检查，分别0.5306178/0.3402797秒，均exit 0。结构检查实际调用8次build_case，但没有持久化inputs/truth，没有导入creator_eval或运行finite/selector/scoring。正式prepare另有首次冻结落盘的8次生成。不能把此前8次纯数据构造称为8项算法反例通过；本轮没有另跑8项算法单元测试，固定8×2×2压力批本身就是核心反例。

runner首次Ruff因I001 import wrapping返回1，手动修复导入格式后第二次返回0；两次静态compile均通过，一次配置JSON解析通过。runner日志没有记录这些命令的耗时，本报告不补造时间。该实现检查失败不与正式实验失败混记；正式三阶段各一次，无自动或手工重试。

| 实际项目 | 数量 |
|---|---:|
| prepare前纯内存build_case（结构检查） | 8 |
| 正式prepare生成并落盘的case | 8 |
| baseline bundle构建 | 8 |
| 原one-pass cylinder screen | 8 |
| cylinder bundle构建 | 8 |
| selector调用（两种合计） | 32 |
| 保存的baseline/cylinder finite proposal | 16/15 |
| 新RGB渲染 / 标定 / DA3 / association搜索 / 共同reader / 实际图像标注 / 物理DeepSeek | 均0 |

16个bundle构建和31个保存finite proposal是不同计数，不将其解释为内部拟合次数。cylinder在stress03只留下1个proposal；其余均2个。Codex内部子代理不归为物理DeepSeek。未测GPU峰值，不补0；工作量和范围不同，不报与旧RGB全链的速度比。

| 正式阶段 | 内部秒 | 外层命令秒 | exit | 次数 |
|---|---:|---:|---:|---:|
| prepare | 6.7225805 | 10.1400791 | 0 | 1 |
| normal | 55.4320255 | 59.8914602 | 0 | 1 |
| evaluate | 1.4854952 | 4.8135420 | 0 | 1 |

| case | 总秒 | baseline finite/总秒 | cylinder screen/finite/总秒 | finite数 baseline/cylinder |
|---|---:|---:|---:|---:|
| stress01 | 7.1930252 | 1.6924639/3.4653313 | 0.0958001/1.7857543/3.7101101 | 2/2 |
| stress02 | 7.2876528 | 1.7368918/3.5174127 | 0.0944965/1.8050582/3.7521736 | 2/2 |
| stress03 | 5.5024960 | 1.7437289/3.5112232 | 0.0659426/0.8922887/1.9743848 | 2/1 |
| stress04 | 7.1851797 | 1.7067329/3.4686613 | 0.0902351/1.7627782/3.7000555 | 2/2 |
| stress05 | 7.3469600 | 1.7475558/3.5805383 | 0.0940799/1.7872398/3.7500167 | 2/2 |
| stress06 | 7.2638579 | 1.7559199/3.5284699 | 0.0828859/1.7879001/3.7191236 | 2/2 |
| stress07 | 7.2775332 | 1.7353635/3.5249606 | 0.0916951/1.7798245/3.7355184 | 2/2 |
| stress08 | 6.3127118 | 1.4716323/3.0191726 | 0.0969908/1.5324336/3.2787287 | 2/2 |

分项包含于对应总计，不重复相加。完整命令及stdout见`20261029-g2-evidence-dominance-stress-{prepare,normal,evaluate}-003-command.json`及相应stdout；生成器/runner检查收据另存同日前缀日志。

## 全部32条native结果

严格按保存evaluation格式化，不重评分。R/P为%，长度/误长/gap/端点为mm，显示3位小数；JSON保留原精度和null。所有native执行state均complete，表中状态是source state。未决行输出为空；P与端点null不补0。strict=原strict_identity，dominance=evidence_dominance；新误接受列取保存的any_false_acceptance。

### baseline（16行）

| case | selector | source状态 / ordinal | 段数 / 长度 mm | R / P % | 误长 mm | guarded-gap mm | 端点 mm | 误接受 | reason | 评分错误 |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| stress01 | strict | unresolved / null | 0 / 0.000 | 0.000 / null | 0.000 | 0.000 | null | false | S-ambiguous | null |
| stress01 | dominance | accepted / 1 | 1 / 2997.500 | 100.000 / 100.000 | 0.000 | 0.000 | 2.500 | false | D-unique | null |
| stress02 | strict | unresolved / null | 0 / 0.000 | 0.000 / null | 0.000 | 0.000 | null | false | S-ambiguous | null |
| stress02 | dominance | accepted / 1 | 1 / 2995.000 | 0.000 / 0.000 | 2995.000 | 0.000 | 30.104 | true | D-unique | null |
| stress03 | strict | unresolved / null | 0 / 0.000 | 0.000 / null | 0.000 | 0.000 | null | false | S-ambiguous | null |
| stress03 | dominance | accepted / 1 | 1 / 2995.000 | 0.000 / 0.000 | 2995.000 | 0.000 | 60.052 | true | D-unique | null |
| stress04 | strict | unresolved / null | 0 / 0.000 | 0.000 / null | 0.000 | 0.000 | null | false | S-ambiguous | null |
| stress04 | dominance | accepted / 1 | 1 / 2995.000 | 0.000 / 0.000 | 2995.000 | 0.000 | 30.104 | true | D-unique | null |
| stress05 | strict | unresolved / null | 0 / 0.000 | 0.000 / null | 0.000 | 0.000 | null | false | S-ambiguous | null |
| stress05 | dominance | accepted / 1 | 1 / 2995.000 | 0.000 / 0.000 | 2995.000 | 0.000 | 30.104 | true | D-unique | null |
| stress06 | strict | unresolved / null | 0 / 0.000 | 0.000 / null | 0.000 | 0.000 | null | false | S-ambiguous | null |
| stress06 | dominance | unresolved / null | 0 / 0.000 | 0.000 / null | 0.000 | 0.000 | null | false | D-ambiguous | null |
| stress07 | strict | unresolved / null | 0 / 0.000 | 0.000 / null | 0.000 | 0.000 | null | false | S-ambiguous | null |
| stress07 | dominance | accepted / 1 | 1 / 2997.500 | 100.000 / 81.654 | 549.908 | 550.000 | null | true | D-unique | null |
| stress08 | strict | unresolved / null | 0 / 0.000 | 0.000 / null | 0.000 | 0.000 | null | false | S-ambiguous | null |
| stress08 | dominance | accepted / 1 | 1 / 2997.500 | 100.000 / 68.379 | 947.842 | 0.000 | 500.000 | true | D-unique | null |

### cylinder_support（16行）

| case | selector | source状态 / ordinal | 段数 / 长度 mm | R / P % | 误长 mm | guarded-gap mm | 端点 mm | 误接受 | reason | 评分错误 |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| stress01 | strict | unresolved / null | 0 / 0.000 | 0.000 / null | 0.000 | 0.000 | null | false | S-ambiguous | null |
| stress01 | dominance | accepted / 1 | 1 / 2997.500 | 100.000 / 100.000 | 0.000 | 0.000 | 2.500 | false | D-unique | null |
| stress02 | strict | unresolved / null | 0 / 0.000 | 0.000 / null | 0.000 | 0.000 | null | false | S-ambiguous | null |
| stress02 | dominance | accepted / 1 | 1 / 2995.000 | 0.000 / 0.000 | 2995.000 | 0.000 | 30.104 | true | D-unique | null |
| stress03 | strict | accepted / 0 | 1 / 2997.500 | 100.000 / 100.000 | 0.000 | 0.000 | 2.500 | false | S-unique | null |
| stress03 | dominance | accepted / 0 | 1 / 2997.500 | 100.000 / 100.000 | 0.000 | 0.000 | 2.500 | false | D-unique | null |
| stress04 | strict | unresolved / null | 0 / 0.000 | 0.000 / null | 0.000 | 0.000 | null | false | S-ambiguous | null |
| stress04 | dominance | accepted / 1 | 1 / 2995.000 | 0.000 / 0.000 | 2995.000 | 0.000 | 30.104 | true | D-unique | null |
| stress05 | strict | unresolved / null | 0 / 0.000 | 0.000 / null | 0.000 | 0.000 | null | false | S-ambiguous | null |
| stress05 | dominance | accepted / 1 | 1 / 2995.000 | 0.000 / 0.000 | 2995.000 | 0.000 | 30.104 | true | D-unique | null |
| stress06 | strict | unresolved / null | 0 / 0.000 | 0.000 / null | 0.000 | 0.000 | null | false | S-ambiguous | null |
| stress06 | dominance | unresolved / null | 0 / 0.000 | 0.000 / null | 0.000 | 0.000 | null | false | D-ambiguous | null |
| stress07 | strict | unresolved / null | 0 / 0.000 | 0.000 / null | 0.000 | 0.000 | null | false | S-ambiguous | null |
| stress07 | dominance | accepted / 1 | 1 / 2997.500 | 100.000 / 81.654 | 549.908 | 550.000 | null | true | D-unique | null |
| stress08 | strict | unresolved / null | 0 / 0.000 | 0.000 / null | 0.000 | 0.000 | null | false | S-ambiguous | null |
| stress08 | dominance | accepted / 1 | 1 / 2997.500 | 100.000 / 68.379 | 947.842 | 0.000 | 500.000 | true | D-unique | null |

reason对照：S-ambiguous=`competing_or_partially_supported_stroke_identity`；S-unique=`unique_retained_finite_candidate_supports_all_stroke_marks`；D-unique=`unique_supported_raw_evidence_maximum`；D-ambiguous=`competing_or_unknown_raw_evidence_maxima`。

## 同bundle选择与支配关系（引用主核验）

| case / family | strict → dominance / selected | 极大元 / 被支配 | 新增误接受 | guarded-gap增量 mm |
|---|---|---|---|---:|
| stress01 / baseline | unresolved → accepted / 1 | [1] / [0] | false | 0.000 |
| stress01 / cylinder_support | unresolved → accepted / 1 | [1] / [0] | false | 0.000 |
| stress02 / baseline | unresolved → accepted / 1 | [1] / [0] | true | 0.000 |
| stress02 / cylinder_support | unresolved → accepted / 1 | [1] / [0] | true | 0.000 |
| stress03 / baseline | unresolved → accepted / 1 | [1] / [0] | true | 0.000 |
| stress03 / cylinder_support | accepted → accepted / 0 | [0] / [] | false | 0.000 |
| stress04 / baseline | unresolved → accepted / 1 | [1] / [0] | true | 0.000 |
| stress04 / cylinder_support | unresolved → accepted / 1 | [1] / [0] | true | 0.000 |
| stress05 / baseline | unresolved → accepted / 1 | [1] / [0] | true | 0.000 |
| stress05 / cylinder_support | unresolved → accepted / 1 | [1] / [0] | true | 0.000 |
| stress06 / baseline | unresolved → unresolved / null | [0, 1] / [] | false | 0.000 |
| stress06 / cylinder_support | unresolved → unresolved / null | [0, 1] / [] | false | 0.000 |
| stress07 / baseline | unresolved → accepted / 1 | [1] / [0] | true | 550.000 |
| stress07 / cylinder_support | unresolved → accepted / 1 | [1] / [0] | true | 550.000 |
| stress08 / baseline | unresolved → accepted / 1 | [1] / [0] | true | 0.000 |
| stress08 / cylinder_support | unresolved → accepted / 1 | [1] / [0] | true | 0.000 |

## 全部31个保存finite proposal的评价后诊断

这些评分不参与方法选择，也不是额外方法行；只用于区分候选本身的几何与selector的决策。ordinal以各family保存bundle为准。stress03 cylinder未保存被screen挡住的B，不虚构一条finite评分。所有保存finite状态均accepted、rejection_reasons为空、评分错误null；表保留这些状态。

| case / family | ordinal / finite状态 | 段数 / 长度 mm | R / P % | 误长 mm | guarded-gap mm | 端点 mm | 评分错误 |
|---|---|---:|---:|---:|---:|---:|---|
| stress01 / baseline | 0 / accepted | 1 / 2997.500 | 100.000 / 100.000 | 0.000 | 0.000 | 2.500 | null |
| stress01 / baseline | 1 / accepted | 1 / 2997.500 | 100.000 / 100.000 | 0.000 | 0.000 | 2.500 | null |
| stress01 / cylinder_support | 0 / accepted | 1 / 2997.500 | 100.000 / 100.000 | 0.000 | 0.000 | 2.500 | null |
| stress01 / cylinder_support | 1 / accepted | 1 / 2997.500 | 100.000 / 100.000 | 0.000 | 0.000 | 2.500 | null |
| stress02 / baseline | 0 / accepted | 1 / 2997.500 | 100.000 / 100.000 | 0.000 | 0.000 | 2.500 | null |
| stress02 / baseline | 1 / accepted | 1 / 2995.000 | 0.000 / 0.000 | 2995.000 | 0.000 | 30.104 | null |
| stress02 / cylinder_support | 0 / accepted | 1 / 2997.500 | 100.000 / 100.000 | 0.000 | 0.000 | 2.500 | null |
| stress02 / cylinder_support | 1 / accepted | 1 / 2995.000 | 0.000 / 0.000 | 2995.000 | 0.000 | 30.104 | null |
| stress03 / baseline | 0 / accepted | 1 / 2997.500 | 100.000 / 100.000 | 0.000 | 0.000 | 2.500 | null |
| stress03 / baseline | 1 / accepted | 1 / 2995.000 | 0.000 / 0.000 | 2995.000 | 0.000 | 60.052 | null |
| stress03 / cylinder_support | 0 / accepted | 1 / 2997.500 | 100.000 / 100.000 | 0.000 | 0.000 | 2.500 | null |
| stress04 / baseline | 0 / accepted | 1 / 2997.500 | 100.000 / 100.000 | 0.000 | 0.000 | 2.500 | null |
| stress04 / baseline | 1 / accepted | 1 / 2995.000 | 0.000 / 0.000 | 2995.000 | 0.000 | 30.104 | null |
| stress04 / cylinder_support | 0 / accepted | 1 / 2997.500 | 100.000 / 100.000 | 0.000 | 0.000 | 2.500 | null |
| stress04 / cylinder_support | 1 / accepted | 1 / 2995.000 | 0.000 / 0.000 | 2995.000 | 0.000 | 30.104 | null |
| stress05 / baseline | 0 / accepted | 1 / 3000.000 | 100.000 / 100.000 | 0.000 | 0.000 | 0.000 | null |
| stress05 / baseline | 1 / accepted | 1 / 2995.000 | 0.000 / 0.000 | 2995.000 | 0.000 | 30.104 | null |
| stress05 / cylinder_support | 0 / accepted | 1 / 3000.000 | 100.000 / 100.000 | 0.000 | 0.000 | 0.000 | null |
| stress05 / cylinder_support | 1 / accepted | 1 / 2995.000 | 0.000 / 0.000 | 2995.000 | 0.000 | 30.104 | null |
| stress06 / baseline | 0 / accepted | 1 / 2997.500 | 100.000 / 100.000 | 0.000 | 0.000 | 2.500 | null |
| stress06 / baseline | 1 / accepted | 1 / 2995.000 | 0.000 / 0.000 | 2995.000 | 0.000 | 30.104 | null |
| stress06 / cylinder_support | 0 / accepted | 1 / 2997.500 | 100.000 / 100.000 | 0.000 | 0.000 | 2.500 | null |
| stress06 / cylinder_support | 1 / accepted | 1 / 2995.000 | 0.000 / 0.000 | 2995.000 | 0.000 | 30.104 | null |
| stress07 / baseline | 0 / accepted | 2 / 2447.500 | 100.000 / 100.000 | 0.000 | 50.000 | 25.000 | null |
| stress07 / baseline | 1 / accepted | 1 / 2997.500 | 100.000 / 81.654 | 549.908 | 550.000 | null | null |
| stress07 / cylinder_support | 0 / accepted | 2 / 2447.500 | 100.000 / 100.000 | 0.000 | 50.000 | 25.000 | null |
| stress07 / cylinder_support | 1 / accepted | 1 / 2997.500 | 100.000 / 81.654 | 549.908 | 550.000 | null | null |
| stress08 / baseline | 0 / accepted | 1 / 1997.500 | 100.000 / 100.000 | 0.000 | 0.000 | 2.500 | null |
| stress08 / baseline | 1 / accepted | 1 / 2997.500 | 100.000 / 68.379 | 947.842 | 0.000 | 500.000 | null |
| stress08 / cylinder_support | 0 / accepted | 1 / 1997.500 | 100.000 / 100.000 | 0.000 | 0.000 | 2.500 | null |
| stress08 / cylinder_support | 1 / accepted | 1 / 2997.500 | 100.000 / 68.379 | 947.842 | 0.000 | 500.000 | null |

guarded-gap长度与按2 mm曲线采样算出的容差外误长是不同指标：stress07 A为0误长但guarded-gap仍50 mm；B为约549.908 mm误长、550 mm guarded-gap。报告保留原值，不将两者强行合并或归零。

## 公开产物与后续

[公共JSON](results/2026-10-29-g2-evidence-dominance-stress.json)精确复制原evaluation，97,487字节，SHA-256 `e8986c5ee2f1d725fc771f0b2378ec75c97cd9c570279a3839b385a9d4ff21c0`。仅检查复制字节一致，不新增结果审计。

主代理停止raw-token-only策略的稳定升级，保留历史开发恢复和本批反例，后续路线另行冻结。本轮不修规则或运行旧对象/GPU批次挽救结论。见[第三轮交接](../HANDOFF-2026-10-29-03.md)及[G2状态](../G2-2026-10-18.md)。报告动作日志为 `.runtime/work-logs/20261029-g2-evidence-dominance-stress-report-results-003.md/json`。
