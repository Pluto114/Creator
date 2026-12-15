# G2 原始测量证据支配身份策略：第二轮开发结果

2026-10-29，run `g2-evidence-dominance-identity-dev-20261029-002`。freeze、normal、evaluate 各一次 exit 0；完整96行，两轨各48 complete、0 failed、0 scoring errors。G2约70%、总进度约55%，未验收。

本轮只更改身份决策，按新证据支配策略接受唯一、原 marks 完全支持的测量极大元。basket 的 cylinder 四行恢复；baseline 原始边界对冲突仍未决，boundary 无新增收益，truss 未改善。接受不等于证明物理同杆或真实唯一性。

## 范围、来源与固定条件

见[协议](2026-10-29-g2-evidence-dominance-identity-protocol.md)。父 run `g2-all-assignment-identity-dev-20261029-001` 的 all_assignment_identity 完整48行为 cached_parent，新 evidence_dominance_identity 完整48行；两对象 basket01/truss01、504/756、两尺度、六臂不变。对象均已见，756仍是原640×480 RGB的处理设置，未形成新独立确认。

`raw-evidence-dominance-1` 仅在原 supported/unresolved 候选中按精确 `(view,row,raw_pair)` 严格子集建立支配关系，保留每个原 finite/marks 审计。equal tokens、无冲突部分重叠及同 row 冲突均不合并；unknown 极大元仍阻塞，unknown 子集保持原未知标签。唯一极大元须原本 supported，且搜索 complete，才精确复制其原 segments。没有新拟合、边界合并、端点扩展或缺口填充。

读取父8包186个已完成有限proposal；原finite/LOO/cylinder及cap8/seed/nearest-match范围固定。新选择后仍用原boundary、匹配base/context、共同reader与measured-band admission。只有native变化才重读共同graph。view1候选1/2原始200行中127行有不同边界对；view1没有marks，不能移用view00/03的同y标记。该诊断仅说明测量冲突/子集关系，不证明物理身份。

## 检查与冻结身份

核心8测试只执行一次并通过：内部1.448秒、shell 2.7843627秒。首次Ruff因新test的I001 import-block格式返回1（0.3389508秒）；仅对测试import执行一次Ruff --fix，返回0（0.3115955秒），未改测试语义、未重跑测试。该失败及修复成本保留在 `20261029-g2-evidence-dominance-checks-002.*`。runner定向检查与正式命令收据另存，不运行旧套件。

| 身份 | SHA-256 |
|---|---|
| protocol/config | `d23fe476ea736c636da2dc9985a756da73f8adc07b79f06316d62efbefc94193` |
| plan | `794ab0106da9f9a141091647f9eaaa4773275632193fe26e001cc8e896ea60a7` |
| normal | `b8bea330b11c969d99ba79b4002f0b3fe60b210524b88366baaba87f2d541630` |
| evaluation / 公共JSON | `fac4a8b7f85749f35fd441714887acf675f165c168c5bbcceeab5b687fdd45c7` |

正常完整库存先落盘，随后由主代理评价。结果助手仅格式化已生成evaluation并复制字节，没有读取原始GT、调用评分或追加配对几何审计。

## 身份结果与原审计保留

| 快照 / 臂 | 原supported/possible | 原状态计数 supported/contradicted/unresolved/geometric_rejection | 极大元 | 被支配ordinal | 新state / selected |
|---|---:|---|---|---|---|
| basket01-504/baseline | 3/4 | 3/7/1/23 | [0,2] | [26,33] | unresolved / null |
| basket01-504/cylinder_support | 3/4 | 3/2/1/0 | [0] | [2,4,5] | accepted / 0 |
| basket01-756/baseline | 3/4 | 3/7/1/23 | [0,2] | [26,33] | unresolved / null |
| basket01-756/cylinder_support | 3/4 | 3/2/1/0 | [0] | [2,4,5] | accepted / 0 |
| truss01-504/baseline | 0/0 | 0/3/0/50 | [] | [] | rejected / null |
| truss01-504/cylinder_support | 0/0 | 0/0/0/0 | [] | [] | rejected / null |
| truss01-756/baseline | 0/0 | 0/3/0/50 | [] | [] | rejected / null |
| truss01-756/cylinder_support | 0/0 | 0/0/0/0 | [] | [] | rejected / null |

basket baseline保留极大元[0,2]，26/33为严格子集；0与2在未标记view1有真实row/pair冲突，仍unresolved。cylinder的极大元为[0]，2/4/5为严格子集，按新策略接受原0。其被支配unknown仍保留view03三marks的no_selected_measured_row审计，没有被改成supported。truss没有possible极大元，两臂仍rejected。

## 结果与研究判定

basket cylinder的2分辨率×2尺度共4行共同/native R99.8571429%、P100%、容差外误长0；原生段长1.353386739m，相对评价中1.4m长度仍短46.6133mm，端点约27.8285mm。共同504 coarse端点约27.9094mm，其他三行为27.8285mm。R/P是在25mm曲线容差、2mm采样下的条件性成绩，不等于100%恢复或端点精确。

basket baseline/boundary仍空，R0/Pnull；boundary来源是baseline，因此未获得cylinder的策略收益。其余控制失败和空值在96行表中保留。truss共同输出保持父结果，native baseline/cylinder/boundary仍拒绝；不能把共同reader结果记成新native恢复。

主代理配对核验（`20261029-g2-main-002.json`）确认：仅basket cylinder4行共同/native改变；其余44个完整graph与父精确相同，truss24行共同/native保持；8组proposal_audit与父逐项相等，原supported/possible计数不变。本报告引用该核验，没有重复执行。

主代理保留evidence dominance为研究候选，未升级稳定方法。它显式更改了身份决策策略；部分恢复不消除baseline的原始测量冲突，不证明子集拟合物理等价，也未带来boundary收益、truss改善或独立确认。G2约70%/总约55%、0/5证据项完成和5项进行中保持。

## 实际成本与失败

| 项目 | 实际数量 |
|---|---:|
| context恢复 | 4 |
| 缓存bundle | 8 |
| 缓存finite proposal | 186 |
| 新identity调用 | 8 |
| boundary | 4 |
| 完整reader | 4 |
| 新admission调用 | 4 |
| 新轨graph缓存 | 44 |
| 新association | 0 |
| 新cylinder selection | 0 |
| 新bundle/finite构建 | 0 |
| 新DA3 / RGB标定 / 图像pool提取 / context搜索 / depth控制重拟合 / marks修改 / 物理DeepSeek | 均0 |

新轨保存状态为10 abstained、28 admitted、10 parent_empty，含缓存graph状态；这不是48次新准入。实际4次reader与4次admission均在basket cylinder。186是缓存finite库存，不是新增构建或内部拟合次数。全部执行/评分失败为0；正常完成后的拒绝、未决、空不算目标恢复。

| 阶段 | 内部总秒 | 内部分项秒 | 命令外层秒 | exit |
|---|---:|---|---:|---:|
| freeze | 18.5720923 | 未分项 | 21.3681040 | 0 |
| normal | 55.0399107 | execution 52.2839203 | 58.5724492 | 0 |
| evaluate | 2.0022541 | scoring 1.1213155 | 5.4428640 | 0 |

| 快照 | 总秒 | 恢复秒 | baseline/cylinder缓存加载秒 | baseline/cylinder identity秒 | boundary秒 | reader初始化秒 | 新reader/admission秒 | cache bundle/finite/graph |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| basket01-504 | 15.1914184 | 6.1044404 | 0.2966081/0.0460938 | 1.2942966/0.3821281 | 0.0055009 | 6.4610570 | 0.4704837/0.0071983 | 2/40/10 |
| basket01-756 | 24.0296210 | 6.0825585 | 0.3182700/0.0448631 | 1.2604425/0.3855659 | 0.0069987 | 15.1796646 | 0.6292804/0.0061106 | 2/40/10 |
| truss01-504 | 6.3608488 | 3.8879392 | 0.3916090/0.0156914 | 1.6899354/0.0154826 | 0.0061414 | null | 0.0000000/0.0000000 | 2/53/12 |
| truss01-756 | 6.4260996 | 3.8723160 | 0.3881406/0.0283032 | 1.8575811/0.0152217 | 0.0056353 | null | 0.0000000/0.0000000 | 2/53/12 |

分项包含于对应快照/阶段总计，不重复求和；reader初始化未发生显示null。父001的4搜索/4cylinder筛选/186finite及更早模型、标注成本仍归历史来源，不作为本轮新增或填为历史零成本。没有新增GPU峰值测量，不补0；工作量不同，不计算整体速度比。正式三阶段各一次，未重跑模型或旧完整批次。

## 全部96行

直接格式化evaluation中96条记录；fine/coarse=0.0025/0.005，R/P为%，误长/端点为mm，显示3位小数，公共JSON保留原精度和null。共同complete/0表示完成但为空；native N/A保持null。端点边界数不匹配保持null。未做新评分。

### basket01 / 504 / cached_parent（12行）

| 臂 | 尺度 | 准入 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误长/端点 mm | 原生段数/状态/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | abstained | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/not_applicable/base |
| base | coarse | abstained | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/not_applicable/base |
| baseline | fine | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/unresolved |
| baseline | coarse | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/unresolved |
| cylinder | fine | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/unresolved |
| cylinder | coarse | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/unresolved |
| TLS | fine | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1501.150/678.882 | 1/complete/accepted_change |
| TLS | coarse | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1501.150/678.882 | 1/complete/accepted_change |
| RANSAC | fine | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 709.320/784.046 | 1/complete/accepted_change |
| RANSAC | coarse | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 709.320/784.046 | 1/complete/accepted_change |
| boundary | fine | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| boundary | coarse | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |

### basket01 / 504 / evidence_dominance_identity（12行）

| 臂 | 尺度 | 准入 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误长/端点 mm | 原生段数/状态/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | abstained | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/not_applicable/base |
| base | coarse | abstained | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/not_applicable/base |
| baseline | fine | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/unresolved |
| baseline | coarse | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/unresolved |
| cylinder | fine | admitted | complete/1 | 99.857/100.000 | 0.000/27.829 | 99.857/100.000 | 0.000/27.829 | 1/complete/accepted |
| cylinder | coarse | admitted | complete/1 | 99.857/100.000 | 0.000/27.909 | 99.857/100.000 | 0.000/27.829 | 1/complete/accepted |
| TLS | fine | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1501.150/678.882 | 1/complete/accepted_change |
| TLS | coarse | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1501.150/678.882 | 1/complete/accepted_change |
| RANSAC | fine | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 709.320/784.046 | 1/complete/accepted_change |
| RANSAC | coarse | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 709.320/784.046 | 1/complete/accepted_change |
| boundary | fine | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| boundary | coarse | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |

### basket01 / 756 / cached_parent（12行）

| 臂 | 尺度 | 准入 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误长/端点 mm | 原生段数/状态/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/not_applicable/base |
| base | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/not_applicable/base |
| baseline | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/unresolved |
| baseline | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/unresolved |
| cylinder | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/unresolved |
| cylinder | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/unresolved |
| TLS | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1508.924/683.990 | 1/complete/accepted_change |
| TLS | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1508.924/683.990 | 1/complete/accepted_change |
| RANSAC | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1374.735/1304.886 | 1/complete/accepted_change |
| RANSAC | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1374.735/1304.886 | 1/complete/accepted_change |
| boundary | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| boundary | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |

### basket01 / 756 / evidence_dominance_identity（12行）

| 臂 | 尺度 | 准入 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误长/端点 mm | 原生段数/状态/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/not_applicable/base |
| base | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/not_applicable/base |
| baseline | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/unresolved |
| baseline | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/unresolved |
| cylinder | fine | admitted | complete/1 | 99.857/100.000 | 0.000/27.829 | 99.857/100.000 | 0.000/27.829 | 1/complete/accepted |
| cylinder | coarse | admitted | complete/1 | 99.857/100.000 | 0.000/27.829 | 99.857/100.000 | 0.000/27.829 | 1/complete/accepted |
| TLS | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1508.924/683.990 | 1/complete/accepted_change |
| TLS | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1508.924/683.990 | 1/complete/accepted_change |
| RANSAC | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1374.735/1304.886 | 1/complete/accepted_change |
| RANSAC | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1374.735/1304.886 | 1/complete/accepted_change |
| boundary | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| boundary | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |

### truss01 / 504 / cached_parent（12行）

| 臂 | 尺度 | 准入 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误长/端点 mm | 原生段数/状态/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | admitted | complete/12 | 93.091/100.000 | 0.000/null | null/null | null/null | 0/not_applicable/base |
| base | coarse | admitted | complete/6 | 96.121/100.000 | 0.000/null | null/null | null/null | 0/not_applicable/base |
| baseline | fine | admitted | complete/12 | 93.091/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| baseline | coarse | admitted | complete/6 | 96.121/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| cylinder | fine | admitted | complete/12 | 93.091/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| cylinder | coarse | admitted | complete/6 | 96.121/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| TLS | fine | admitted | complete/12 | 93.091/100.000 | 0.000/null | 0.000/0.000 | 1634.204/288.901 | 1/complete/accepted_change |
| TLS | coarse | admitted | complete/6 | 96.121/100.000 | 0.000/null | 0.000/0.000 | 1634.204/288.901 | 1/complete/accepted_change |
| RANSAC | fine | admitted | complete/12 | 93.091/100.000 | 0.000/null | 1.939/2.184 | 804.529/1318.142 | 1/complete/accepted_change |
| RANSAC | coarse | admitted | complete/6 | 96.121/100.000 | 0.000/null | 1.939/2.184 | 804.529/1318.142 | 1/complete/accepted_change |
| boundary | fine | admitted | complete/12 | 93.091/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| boundary | coarse | admitted | complete/6 | 96.121/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |

### truss01 / 504 / evidence_dominance_identity（12行）

| 臂 | 尺度 | 准入 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误长/端点 mm | 原生段数/状态/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | admitted | complete/12 | 93.091/100.000 | 0.000/null | null/null | null/null | 0/not_applicable/base |
| base | coarse | admitted | complete/6 | 96.121/100.000 | 0.000/null | null/null | null/null | 0/not_applicable/base |
| baseline | fine | admitted | complete/12 | 93.091/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| baseline | coarse | admitted | complete/6 | 96.121/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| cylinder | fine | admitted | complete/12 | 93.091/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| cylinder | coarse | admitted | complete/6 | 96.121/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| TLS | fine | admitted | complete/12 | 93.091/100.000 | 0.000/null | 0.000/0.000 | 1634.204/288.901 | 1/complete/accepted_change |
| TLS | coarse | admitted | complete/6 | 96.121/100.000 | 0.000/null | 0.000/0.000 | 1634.204/288.901 | 1/complete/accepted_change |
| RANSAC | fine | admitted | complete/12 | 93.091/100.000 | 0.000/null | 1.939/2.184 | 804.529/1318.142 | 1/complete/accepted_change |
| RANSAC | coarse | admitted | complete/6 | 96.121/100.000 | 0.000/null | 1.939/2.184 | 804.529/1318.142 | 1/complete/accepted_change |
| boundary | fine | admitted | complete/12 | 93.091/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| boundary | coarse | admitted | complete/6 | 96.121/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |

### truss01 / 756 / cached_parent（12行）

| 臂 | 尺度 | 准入 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误长/端点 mm | 原生段数/状态/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | admitted | complete/2 | 100.000/100.000 | 0.000/null | null/null | null/null | 0/not_applicable/base |
| base | coarse | admitted | complete/1 | 100.000/100.000 | 0.000/14.958 | null/null | null/null | 0/not_applicable/base |
| baseline | fine | admitted | complete/2 | 100.000/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| baseline | coarse | admitted | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/null | 0.000/null | 0/complete/rejected |
| cylinder | fine | admitted | complete/2 | 100.000/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| cylinder | coarse | admitted | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/null | 0.000/null | 0/complete/rejected |
| TLS | fine | admitted | complete/2 | 100.000/100.000 | 0.000/null | 0.000/0.000 | 1632.303/256.000 | 1/complete/accepted_change |
| TLS | coarse | admitted | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/0.000 | 1632.303/256.000 | 1/complete/accepted_change |
| RANSAC | fine | admitted | complete/2 | 100.000/100.000 | 0.000/null | 100.000/100.000 | 0.000/19.885 | 1/complete/accepted_change |
| RANSAC | coarse | admitted | complete/1 | 100.000/100.000 | 0.000/14.920 | 100.000/100.000 | 0.000/19.885 | 1/complete/accepted_change |
| boundary | fine | admitted | complete/2 | 100.000/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| boundary | coarse | admitted | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/null | 0.000/null | 0/complete/rejected |

### truss01 / 756 / evidence_dominance_identity（12行）

| 臂 | 尺度 | 准入 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误长/端点 mm | 原生段数/状态/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | admitted | complete/2 | 100.000/100.000 | 0.000/null | null/null | null/null | 0/not_applicable/base |
| base | coarse | admitted | complete/1 | 100.000/100.000 | 0.000/14.958 | null/null | null/null | 0/not_applicable/base |
| baseline | fine | admitted | complete/2 | 100.000/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| baseline | coarse | admitted | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/null | 0.000/null | 0/complete/rejected |
| cylinder | fine | admitted | complete/2 | 100.000/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| cylinder | coarse | admitted | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/null | 0.000/null | 0/complete/rejected |
| TLS | fine | admitted | complete/2 | 100.000/100.000 | 0.000/null | 0.000/0.000 | 1632.303/256.000 | 1/complete/accepted_change |
| TLS | coarse | admitted | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/0.000 | 1632.303/256.000 | 1/complete/accepted_change |
| RANSAC | fine | admitted | complete/2 | 100.000/100.000 | 0.000/null | 100.000/100.000 | 0.000/19.885 | 1/complete/accepted_change |
| RANSAC | coarse | admitted | complete/1 | 100.000/100.000 | 0.000/14.920 | 100.000/100.000 | 0.000/19.885 | 1/complete/accepted_change |
| boundary | fine | admitted | complete/2 | 100.000/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| boundary | coarse | admitted | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/null | 0.000/null | 0/complete/rejected |

## 公开产物与后续

[公共JSON](results/2026-10-29-g2-evidence-dominance-identity.json)是evaluation的精确字节副本，4,758,415字节，SHA-256 `fac4a8b7f85749f35fd441714887acf675f165c168c5bbcceeab5b687fdd45c7`。只验证复制字节相同，不追加结果配对审计。

主代理已另存[第二轮交接](../HANDOFF-2026-10-29-02.md)及main/journal；阶段记录见[G2](../G2-2026-10-18.md)。结果助手日志为 `.runtime/work-logs/20261029-g2-evidence-dominance-report-results-002.md/json`。下一轮预先冻结未见受控条件，检验证据支配在邻杆、宽边界对和缺失视图下的误接受，并补所需旧对象回归；不在已见对象继续扫阈值，不将此次策略接受解释为真实物理唯一性。
