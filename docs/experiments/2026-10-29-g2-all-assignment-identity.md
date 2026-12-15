# G2：完整保留已生成assignment的身份关联开发结果（2026-10-29）

状态：8核心反例一次通过，相关Ruff及runner JSON检查通过；freeze/normal/evaluate各一次exit0。完整96行，cached_parent与all_assignment_identity两轨各48complete/0failed/0评分错误。run `g2-all-assignment-identity-dev-20261029-001`。G2约70%、总进度约55%，未验收。

## 固定范围与对照

见[协议](2026-10-29-g2-all-assignment-identity-protocol.md)。`all-retained-pool-assignments-1`沿用原cap8、3view seed/nearest-match及搜索预算，取消几何距离去重和相对support竞争者过滤，仅按支持view/candidate index精确assignment去重。baseline使用全部保留assignment，cylinder仍经原`select_supported_cylinders`筛选；所有候选先过原finite/LOO/cylinder门控，再执行10/28身份选择与10/27共同轴准入。阈值、marks和所有下游规则不变。

范围是原截断pool与原seed/nearest-match搜索实际生成的assignment，不是full图像pool、全部可能投影解释或新独立数据。对象basket01/truss01已见，756是640×480输入的处理上采样。原selector的旧scope字符串由本轮显式candidate source说明限定，不能据旧标签误读扩大后的候选域。

父来源固定10/28正常`native_stroke_identity`全部48行，新轨48行；按预先指定轨道取整轨，不按状态选取或从旧评价复制评分。未改base/TLS/RANSAC缓存，三受影响臂native变化时才重做共同reader及原准入。10/22/10/24历史24失败继续保留，不重复拼入本轮96行。

## 核心反例与冻结身份

`20261029-g2-all-assignment-checks-001.json`记录8反例一次通过，内部2.728秒、shell6.4825787秒；测试及新关联module Ruff一次通过、shell1.2825041秒。runner Ruff/JSON通过，收据`20261029-g2-all-assignment-runner-001.json`未单列时长。真实0.4px近邻反例中，旧几何去重后finite identity accepted，新保留两个可支持有限候选后unresolved且不输出；另覆盖不同support集合、精确去重、原生成/尝试预算及原集合包含性。反例不是正式对象恢复成绩。

| 身份 | SHA-256 |
|---|---|
| protocol/config | `94fbd40ae7e8890375c3c6f381d98ea793991be3c9f8f309806fc5f03fcb3c9e` |
| plan | `3045d469e9756b41d3ee382e74a6e8cf96c21f67876749e31f720aee92e3d82f` |
| cached-normal | `78422288001ea3b028124845e9773a41fdc5c1d1d6723df0d55d005b4408a7f6` |
| normal | `d2dfc891ea4f3bc41b5850d5fe8db6e2e120259415cd38f17c71e21e8b2fcad6` |

冻结直接依赖及源码，未递归审计祖先；正常阶段gt_read=false，完整normal形成后才评价。命令及内外计时来源为run的`freeze-timing.json`、`normal.json`、`evaluation.json`及`.runtime/work-logs/20261029-g2-all-assignment-identity-{freeze,normal,evaluate}-001-command.json`。

## 实际候选覆盖及身份结果

所有四快照均attempted/total=5120/5120、search_complete=true；原生成数/尝试数保持。GT前包含性收据显示baseline与cylinder原stored assignment均包含在各自新集合中，missing均0。这里比较支持view/candidate index身份，不宣称seed模型字节相同或所有几何解释已穷尽。

| 快照 | generated | exact assignment/重复 | 原→新baseline | 原→新cylinder | finite总数 | missing baseline/cylinder |
|---|---:|---:|---:|---:|---:|---:|
| basket01-504 | 142 | 34/108 | 5→34 | 2→6 | 40 | 0/0 |
| basket01-756 | 142 | 34/108 | 5→34 | 2→6 | 40 | 0/0 |
| truss01-504 | 152 | 53/99 | 1→53 | 0→0 | 53 | 0/0 |
| truss01-756 | 152 | 53/99 | 1→53 | 0→0 | 53 | 0/0 |

| 快照/臂 | finite数 | supported/contradicted/unresolved/几何拒绝 | supported/possible | selected ordinal | identity |
|---|---:|---:|---:|---|---|
| basket01-504/baseline | 34 | 3/7/1/23 | 3/4 | null | unresolved |
| basket01-504/cylinder_support | 6 | 3/2/1/0 | 3/4 | null | unresolved |
| basket01-756/baseline | 34 | 3/7/1/23 | 3/4 | null | unresolved |
| basket01-756/cylinder_support | 6 | 3/2/1/0 | 3/4 | null | unresolved |
| truss01-504/baseline | 53 | 0/3/0/50 | 0/0 | null | rejected |
| truss01-504/cylinder_support | 0 | 0/0/0/0 | 0/0 | null | rejected |
| truss01-756/baseline | 53 | 0/3/0/50 | 0/0 | null | rejected |
| truss01-756/cylinder_support | 0 | 0/0/0/0 | 0/0 | null | rejected |

basket每res baseline由5扩为34，cylinder由2扩为6；两臂均3个supported加1个unresolved，possible=4，依原唯一性规则保持unresolved，不选择赢家。truss每res baseline53个中50个几何拒绝、3个contradicted，cylinder筛选后0个，两臂均rejected。完整有限门控/候选ordinal及原/新key在每快照的association、proposal、identity和capture收据内保存；本报告不追加重新拟合或差异审计。

## 配对结果及研究判定

basket两分辨率、两尺度的baseline/cylinder/boundary共12条共同及native从父1段恢复退回空：R由99.8571429%降为0，P由100%变null；误长均0，端点由父约27.8285mm（共同504coarse27.9094mm）变null。P=null是无输出，不能称完美精度或成功恢复。原父恢复段长度1.353386739m、相对1.4m短46.6133mm仍是父条件性结果，不抹去也不外推。

basket未改base/TLS/RANSAC共同仍空；原TLS/RANSAC native负结果在完整表保留。truss24条共同graph缓存保持，baseline/cylinder/boundary native仍拒绝；504细/粗共同R约93.091/96.121%、P100%，756共同R/P100/100但fine多段端点null等限制继续保留。native RANSAC756与504差异、TLS失败均照录。

主代理判定：保留全assignment为候选覆盖诊断和后续研发候选，本轮没有形成可推广的恢复。10/28成功仅在较小保存集合内成立，暂停其稳定升级；不能删除新增竞争者挽救旧分数，不能放松唯一性/有限几何/留一门槛。新增覆盖负结果尚未闭合阶段与独立范围，G2约70%/总约55%、未验收维持，工作包仍75/75/75/50/75。

正常产物的只读诊断进一步区分了两类竞争：baseline ordinal2切换view1候选，相对同臂ordinal0最大端点差约5.664mm；其余新增possible为支持view子集，差约0.037–0.425mm。unknown缺view3的selected measured row，三个marks虽满足有限y区间覆盖仍为`no_selected_measured_row`。这些均是候选间差异，不是GT误差；原始edge-row集合尚未比较，不能凭几何接近认定物理同杆或删掉竞争者。详见[诊断日志](../../.runtime/work-logs/20261029-g2-ambiguity-diagnostic-001.md)及[最新交接](../HANDOFF-2026-10-29.md)。主代理保存的配对核验确认12行共同几何变化、36个graph精确复用、truss24行共同/native保持；没有重新评分。

## 实际调用、成本与失败

| 项目 | 实际数量 |
|---|---:|
| native association | 4 |
| cylinder selection | 4 |
| context恢复 | 4 |
| bundle构建 | 8 |
| 有限proposal | 186 |
| identity | 8 |
| boundary | 4 |
| 完整共同reader | 12 |
| axis admission | 12 |
| 新轨graph缓存 | 36 |
| 新DA3/标定/图像pool提取/context搜索/depth控制重拟合/marks修订/物理DeepSeek | 均0 |

186是已处理有限proposal数，不是所有内部线性求解或LOO拟合次数。新轨12abstained/12parent_empty/24admitted为graph保存状态（含缓存），不等于48次新准入；实际12次新reader/准入均来自basket三臂变化。新轨36个graph缓存，含truss全部24条。正常错误/行失败/评分错误均0，native unresolved/rejected属于完成后的空输出，不能算目标恢复。

| 阶段 | 内部总秒 | 内部操作分项秒 | 命令外层秒 | exit |
|---|---:|---|---:|---:|
| freeze | 11.3886736 | 未分项 | 23.1348683 | 0 |
| normal | 69.3487513 | execution 67.7948156 | 72.5215185 | 0 |
| evaluate | 1.0645966 | scoring 0.4127067 | 4.1961664 | 0 |

| 快照 | 总秒 | 恢复秒 | association秒 | cylinder筛选秒 | baseline/cylinder finite秒 | baseline/cylinder identity秒 | boundary秒 | reader初始化秒 | 新reader/准入秒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| basket01-504 | 18.2875885 | 3.1751789 | 4.6519048 | 0.5911068 | 3.6523706/0.7769793 | 0.0855955/0.0480082 | 0.0026076 | 4.8642462 | 0.3688068/0.0069881 |
| basket01-756 | 22.9081008 | 3.2505030 | 4.3758846 | 0.6169462 | 3.6076354/0.8392531 | 0.0802279/0.0462518 | 0.0022865 | 9.9544248 | 0.0843563/0.0012935 |
| truss01-504 | 13.3760368 | 1.9374003 | 4.2539607 | 0.8212277 | 6.1341222/0.0076152 | 0.0249855/0.0053786 | 0.0023732 | —（缓存） | 0.0000000/0.0000000 |
| truss01-756 | 13.0912313 | 1.8747778 | 4.2692933 | 0.5654471 | 6.2102777/0.0078461 | 0.0252090/0.0053091 | 0.0023176 | —（缓存） | 0.0000000/0.0000000 |

分项包含在快照/阶段总计中，不重复相加；reader/准入列只汇总既有行内记录的新增时间。四快照各1association/1cylinder/1恢复/2bundle/2identity/1boundary；basket各40finite/6reader/6admit/6cache，truss各53finite/0reader/0admit/12cache。没有新GPU峰值测量，缺失不补0。

父10/28内部normal54.1761673秒/16finite/12reader属于历史成本；10/22的4次DA3及既有标注成本继续归原来源。本轮新增association与更大有限候选库存是真实工作，不沿用10/28“association搜索0”，也不对不同工作量计算整体速度比。freeze、normal、evaluate各一次，历史失败未被覆盖。

## 全部96行

直接格式化本轮evaluation，不重新评分。fine/coarse=0.0025/0.005；R/P为%，误长与最大端点为mm，显示3位小数，公共JSON保留全部精度及null。共同complete/0是空；native段数/执行状态/来源三者分列含义保留，N/A不填0分。端点边界数不匹配保持null。cylinder/TLS/RANSAC/boundary分别为原长variant名缩写。

### basket01 / 504 / cached_parent（12行）

| 臂 | 尺度 | 准入状态 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/执行状态/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | abstained | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/not_applicable/N/A |
| base | coarse | abstained | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/not_applicable/N/A |
| baseline | fine | admitted | complete/1 | 99.857/100.000 | 0.000/27.829 | 99.857/100.000 | 0.000/27.829 | 1/complete/accepted |
| baseline | coarse | admitted | complete/1 | 99.857/100.000 | 0.000/27.909 | 99.857/100.000 | 0.000/27.829 | 1/complete/accepted |
| cylinder | fine | admitted | complete/1 | 99.857/100.000 | 0.000/27.829 | 99.857/100.000 | 0.000/27.829 | 1/complete/accepted |
| cylinder | coarse | admitted | complete/1 | 99.857/100.000 | 0.000/27.909 | 99.857/100.000 | 0.000/27.829 | 1/complete/accepted |
| TLS | fine | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1501.150/678.882 | 1/complete/accepted_change |
| TLS | coarse | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1501.150/678.882 | 1/complete/accepted_change |
| RANSAC | fine | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 709.320/784.046 | 1/complete/accepted_change |
| RANSAC | coarse | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 709.320/784.046 | 1/complete/accepted_change |
| boundary | fine | admitted | complete/1 | 99.857/100.000 | 0.000/27.829 | 99.857/100.000 | 0.000/27.829 | 1/complete/accepted |
| boundary | coarse | admitted | complete/1 | 99.857/100.000 | 0.000/27.909 | 99.857/100.000 | 0.000/27.829 | 1/complete/accepted |

### basket01 / 504 / all_assignment_identity（12行）

| 臂 | 尺度 | 准入状态 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/执行状态/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | abstained | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/not_applicable/N/A |
| base | coarse | abstained | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/not_applicable/N/A |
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

### basket01 / 756 / cached_parent（12行）

| 臂 | 尺度 | 准入状态 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/执行状态/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/not_applicable/N/A |
| base | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/not_applicable/N/A |
| baseline | fine | admitted | complete/1 | 99.857/100.000 | 0.000/27.829 | 99.857/100.000 | 0.000/27.829 | 1/complete/accepted |
| baseline | coarse | admitted | complete/1 | 99.857/100.000 | 0.000/27.829 | 99.857/100.000 | 0.000/27.829 | 1/complete/accepted |
| cylinder | fine | admitted | complete/1 | 99.857/100.000 | 0.000/27.829 | 99.857/100.000 | 0.000/27.829 | 1/complete/accepted |
| cylinder | coarse | admitted | complete/1 | 99.857/100.000 | 0.000/27.829 | 99.857/100.000 | 0.000/27.829 | 1/complete/accepted |
| TLS | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1508.924/683.990 | 1/complete/accepted_change |
| TLS | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1508.924/683.990 | 1/complete/accepted_change |
| RANSAC | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1374.735/1304.886 | 1/complete/accepted_change |
| RANSAC | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1374.735/1304.886 | 1/complete/accepted_change |
| boundary | fine | admitted | complete/1 | 99.857/100.000 | 0.000/27.829 | 99.857/100.000 | 0.000/27.829 | 1/complete/accepted |
| boundary | coarse | admitted | complete/1 | 99.857/100.000 | 0.000/27.829 | 99.857/100.000 | 0.000/27.829 | 1/complete/accepted |

### basket01 / 756 / all_assignment_identity（12行）

| 臂 | 尺度 | 准入状态 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/执行状态/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/not_applicable/N/A |
| base | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/not_applicable/N/A |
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

### truss01 / 504 / cached_parent（12行）

| 臂 | 尺度 | 准入状态 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/执行状态/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | admitted | complete/12 | 93.091/100.000 | 0.000/null | null/null | null/null | 0/not_applicable/N/A |
| base | coarse | admitted | complete/6 | 96.121/100.000 | 0.000/null | null/null | null/null | 0/not_applicable/N/A |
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

### truss01 / 504 / all_assignment_identity（12行）

| 臂 | 尺度 | 准入状态 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/执行状态/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | admitted | complete/12 | 93.091/100.000 | 0.000/null | null/null | null/null | 0/not_applicable/N/A |
| base | coarse | admitted | complete/6 | 96.121/100.000 | 0.000/null | null/null | null/null | 0/not_applicable/N/A |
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

| 臂 | 尺度 | 准入状态 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/执行状态/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | admitted | complete/2 | 100.000/100.000 | 0.000/null | null/null | null/null | 0/not_applicable/N/A |
| base | coarse | admitted | complete/1 | 100.000/100.000 | 0.000/14.958 | null/null | null/null | 0/not_applicable/N/A |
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

### truss01 / 756 / all_assignment_identity（12行）

| 臂 | 尺度 | 准入状态 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/执行状态/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | admitted | complete/2 | 100.000/100.000 | 0.000/null | null/null | null/null | 0/not_applicable/N/A |
| base | coarse | admitted | complete/1 | 100.000/100.000 | 0.000/14.958 | null/null | null/null | 0/not_applicable/N/A |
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

## 公开产物与复核来源

[公共JSON](results/2026-10-29-g2-all-assignment-identity.json)逐字节复制run的evaluation.json，4,932,059字节，SHA-256 `5a54af8e53f519a2ca91c6cd024474fbb12c2b9162bfd63d342ffee44eb9ffdf`。本助手未重新读取原始GT、评分、拟合、运行模型或追加配对比较。实际候选/成本直接来自capture和identity；主代理负责最终审计及研究判断。结果助手日志为`.runtime/work-logs/20261029-g2-all-assignment-identity-report-results-001.md/json`。
