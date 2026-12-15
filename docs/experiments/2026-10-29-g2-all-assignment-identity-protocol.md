# G2：完整保留已生成assignment的身份关联开发协议（2026-10-29）

状态：8项核心反例一次通过、相关Ruff及runner JSON通过；freeze/normal/evaluate各一次exit0，完整96行，两轨各48complete/0failed/0评分错误。run `g2-all-assignment-identity-dev-20261029-001`。G2约70%、总进度约55%，未验收，本轮不预支进度。

## 1. 核心问题与单因素

10/28的身份选择只覆盖原selected及support competitors保存集合。本轮检验：保留原native搜索产生的全部不同支持assignment，是否引入原先被几何距离去重或相对support筛选丢弃的身份竞争者，以及原恢复能否在这个扩大范围内保持。候选扩展本身不保证恢复、唯一性或更好结果。

新增`creator_eval.rod_all_assignment_association.associate_all_assignments`，版本`all-retained-pool-assignments-1`。单因素为候选保留策略：取消几何距离去重及relative-support competitor过滤，只按排序后的`(supporting_view_index, candidate_index)`元组精确去重；同assignment采用原support数量优先、残差次序稳定排序中的第一个代表。

原每view cap8、3view seed枚举、最近候选匹配、支持门槛、拟合次数/生成hypothesis预算保持不变。当前五view原设定对应5120个三view组合，实际attempted/total与search_complete以收据为准。保留全部“原截断pool、原seed及nearest-match过程实际生成”的不同assignment，不代表full原图像pool、所有可能assignment或所有投影解释，也不等于所有几何直线的完备搜索。两对象仍为已见受控合成开发对象，非新独立数据或盲测。

参考[10/28交接](../HANDOFF-2026-10-28.md)、[10/28协议](2026-10-28-g2-native-stroke-identity-protocol.md)与[快速研发节奏](../DEVELOPMENT-FAST-PATH.md)。本轮固定96行；历史fastpath的50配置不机械替代已声明库存。

## 2. 输入与固定下游

正常路径仅使用已保存原RGB候选/观测、RGB标定导出相机、原marks、原rods、匹配base及保存context/graph。每个对象/分辨率快照重新执行native association；不重新提取图像pool、不重跑DA3/标定、不改变marks。正常方法不读取真实生成几何、真实相机、旧或新评价分数，不用GT筛候选或调整阈值。

baseline使用全部新保留assignment；cylinder把同一完整association交给原`select_supported_cylinders`，沿用原one-pass drop、轮廓筛选与门槛。cylinder筛选后的候选域可能与baseline不同，不能写成两臂都无条件覆盖全部assignment。保留原cylinder筛选本身的覆盖限制；本轮不改该筛选规则。

全部baseline/cylinder候选先通过原`build_anchor_proposals`有限段、留一重投影及cylinder最终门控，再咨询原marks；不先用marks挑少量候选以省略其他有限几何检验。有限几何失败保留geometric_rejection，不被marks救回。随后沿用`retained-native-stroke-identity-1`：至少2个marked view、每view至少2个不同y，所有原marks支持且仅一个possible候选时accepted；unresolved竞争者阻塞，多supported不强选，搜索不完整不能认证唯一。

native `_anchor_support`仍检查有限段投影y覆盖与固定selected measured row band包含mark不确定区间，不是actual axis逐mark精确x认证；marks不是三维对应点，不用于拟合、移动端点、延长或填缺口。原selector POLICY保留其最初stored-proposal scope字符串，runner/config另以`candidate_source_scope`、`proposal_scope`及`identity_policy_scope_note`明确本轮扩大来源；结果以本轮明确来源解释，不把旧标签误读为仍只处理原保存集合。

native boundary、匹配base、原reader及10/27无限selected actual轴准入均固定。只有新native segments与parent严格不同时，才重算受影响完整共同reader及准入；相同native在相同base/context/policy下复用父graph。axis准入每band仅原64eps数值容差，不增加像素容差；它不证明有限段覆盖全部mark行或目标身份。native与共同两轨同时报告。

## 3. 来源、保留性与完整库存

直接parent为`.runtime/experiments/g2-native-stroke-identity-dev-20261028-001/normal.json`完整`native_stroke_identity`48行，parent normal SHA `cf3636bb934a96d88df883c3a4e08d3e943e3bb58f1a2f227a85f6fa008a3a28`；parent plan SHA `e3db34fb35bc70c9e15e876892ee5253c11014f42520614367b3d1cff69c55d8`。按预先指定轨道取整轨，不从evaluation复制分数，不按结果状态筛行。10/22及10/24的历史24失败仍在原run保存，不拼入本轮96行。

GT前、有限候选构建前，要求原stored baseline及cylinder selected+alternatives各自assignment key集合分别为新baseline及新cylinder集合的子集，保存原/新精确key列表、哈希、缺失数及判断。比较的是支持view与候选index组成的assignment身份，不是seed模型逐字节相同，也不预先保证最终几何或身份结果相同。子集不成立、预算不完整及其他错误按真实状态记录，不能删除竞争者后称完成。

| 库存 | 定义 | 计划行数 |
|---|---|---:|
| cached_parent | 10/28 native_stroke_identity整轨 | 48 |
| 新轨未改臂 | base/TLS/RANSAC，2对象×2res×2scale | 24 |
| 新轨受影响臂 | baseline/cylinder/boundary，2对象×2res×2scale | 24 |
| 总计 | cached_parent + all_assignment_identity | 96 |

对象basket01/truss01，处理分辨率504/756，尺度0.0025/0.005；六臂base、baseline、cylinder_support、depth_tls_single_span、depth_ransac_single_span、baseline_boundary。RGB仍640×480，756为处理上采样。完整库存不等于所有行成功；空、native拒绝/未决、执行失败、评分失败分别保存。

## 4. 验证与正式执行顺序

先完成本轮5–10项核心反例与相关静态检查，再冻结直接输入/config/source身份，执行单次完整normal，全部正常行/失败落盘后统一evaluate。反例重点为不同assignment不被几何距离或相对support删除、相同assignment精确去重、支持view身份差异保留、原seed/nearest-match/预算与不完整状态、扩大集合中unknown/多supported阻塞以及原有限门控不被绕过。实际列表和结果据测试助手收据补充，不把建议写成已通过。

正常阶段先保存新association、cylinder结果、原候选包含性、全部有限proposal/identity与capture，再形成完整96行；不读取GT后回选旧范围或扫描阈值。评价继续原25mm曲线容差、2mm采样、声明世界坐标无对齐及原端点/null规则。empty的P=null；端点边界数不匹配保留null；新base的native N/A不得填0。

不重跑旧完整批次，不做递归祖先哈希、全仓库回归或默认第二次全量运行。历史输入/源码/评分保持原样。实验运行、最终研究判定由主代理负责。

## 5. 成本与结果记录

计划新增4次context恢复、4次native association、4次cylinder selection、8次bundle构建、8次identity和4次boundary；有限proposal数量以新集合实际大小为准。最多24次新完整reader/准入，实际由native是否改变决定；其余graph缓存。新DA3/标定/图像pool提取/context搜索/TLS-RANSAC重拟合/marks修改计划均0，需以实际收据确认。重新native association属于新增搜索成本，不能沿用10/28“association搜索0”。

| 必存内容 | 口径 |
|---|---|
| 搜索库存 | attempted/total、generated hypotheses、distinct assignments、exact duplicates、search_complete及失败原因 |
| 父集合保留 | baseline/cylinder原新assignment key集合、缺失数、包含性与发生阶段；GT读取状态 |
| 有限/身份库存 | 每family proposal总数、geometric_rejection/supported/contradicted/unresolved、possible、selected ordinal、拒绝原因 |
| 工作次数 | association/cylinder selection/恢复/bundle/有限proposal/identity/boundary/reader/准入/缓存实际数量；有限proposal数不是全部内部线性求解数 |
| 时间 | freeze/normal/evaluate内部与外层；快照恢复/搜索/cylinder筛选/有限处理/identity/boundary/reader与准入分项；父子时长不重复求和 |
| 资源/失败 | 新DA3及GPU峰值是否测量、真实重试/超时/错误；缺失写未记录，历史成本按来源归属 |
| 评价 | 全96行共同/native R/P、误长、端点、段数和状态；包含全部负结果、空与null |

无同等工作量对照时不计算整体速度比；缓存的模型和标注历史成本不补为0。结果完成后逐字节复制evaluation为公共JSON，不重新评分。

## 6. 分工与阶段状态

主代理负责核心关联与正式运行/研究判定，runner与测试助手负责薄入口和核心反例，本助手负责协议、[报告](2026-10-29-g2-all-assignment-identity.md)、公共JSON及结果后的G2页。journal/HANDOFF由主代理维护。物理DeepSeek0，Codex内部助手另计。

当前G2约70%、总进度约55%，工作包75/75/75/50/75；0/5证据项完成、5项进行中，未验收。工作进度不等于成功率、Gate通过或时间保证。待真实结果与主代理判断后更新，不因候选数、测试数或文档数自动上涨。

## 7. 实际验证、冻结与完成收据

`.runtime/work-logs/20261029-g2-all-assignment-checks-001.json`记录8核心反例仅一次、exit0，内部2.728秒、shell6.4825787秒；测试与新module Ruff一次exit0、1.2825041秒。真实0.4px近邻反例由旧去重后的accepted变为保留两个可支持有限候选后的unresolved空输出；另覆盖不同support集合、精确去重、原seed生成/attempt预算及原集合subset。runner Ruff一次及配置JSON解析通过，见`20261029-g2-all-assignment-runner-001.json`。未执行旧整批或全仓库回归。

冻结plan SHA `3045d469e9756b41d3ee382e74a6e8cf96c21f67876749e31f720aee92e3d82f`，protocol/config SHA `94fbd40ae7e8890375c3c6f381d98ea793991be3c9f8f309806fc5f03fcb3c9e`，cached-normal SHA `78422288001ea3b028124845e9773a41fdc5c1d1d6723df0d55d005b4408a7f6`。freeze内部11.3886736秒、外层23.1348683秒；normal内部69.3487513秒（execution67.7948156）、外层72.5215185秒；evaluate内部1.0645966秒（scoring0.4127067）、外层4.1961664秒。三个阶段各一次exit0，命令收据为`20261029-g2-all-assignment-identity-{freeze,normal,evaluate}-001-command.json`。

四快照均5120/5120枚举且search_complete，GT前baseline及cylinder原assignment包含性均成立、missing0。basket各生成142、精确保留34、cylinder幸存6，共40finite；truss各生成152、精确保留53、cylinder0，共53finite。全部finite在咨询marks前处理。basket两臂均supported3/possible4、unresolved回空；truss两臂仍rejected。这个结果不改变冻结协议，也不用于回缩候选或调阈值。

实际4association/4cylinder selection/4context恢复/8bundle/186finite/8identity/4boundary/12reader/12admit、36graph缓存，新增DA3/标定/图像pool提取/context搜索/depth控制重拟合/marks修改/物理DeepSeek均0。两轨各48complete、失败及评分错误0；空/未决不是恢复。

主代理保留全assignment作为覆盖诊断及后续研发候选；10/28的basket恢复只在小保存集合内成立，暂停其稳定升级。本轮未形成可推广恢复，不删除竞争者挽救旧分数。完整96行、成本与原生/共同结果见[结果报告](2026-10-29-g2-all-assignment-identity.md)，公共评价SHA `5a54af8e53f519a2ca91c6cd024474fbb12c2b9162bfd63d342ffee44eb9ffdf`。G2约70%/总约55%、未验收维持。
