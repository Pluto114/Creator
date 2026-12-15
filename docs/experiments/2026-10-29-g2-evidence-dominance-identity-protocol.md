# G2 原始测量证据支配身份策略：第二轮开发协议

日期：2026-10-29。状态：**已按本协议完成：8项核心测试一次通过，首次Ruff I001修复留痕；freeze、normal、evaluate各一次exit 0。** run 为 `g2-evidence-dominance-identity-dev-20261029-002`，96行两轨各48complete、0failed、0评分错误。这是已见合成开发对象上的新决策策略，G2 尚未验收。以下原规则和计划保持，实际收据另附于末尾。

## 核心问题与规则

父批次保留原搜索全部不同 assignment 后，basket 两臂均出现 supported=3、possible=4，原身份规则返回 unresolved。正常原始测量诊断进一步区分了两类关系：部分候选的 `(view,row,raw_pair)` 测量集合是 ordinal 0 的严格子集；baseline 0/2 却在未标记的 `view_01` 上有 **127 个同 row 的边界对冲突**。view_00/03 的同数值 y marks 不能转移到 view_01。见正常输入诊断 `.runtime/work-logs/20261029-g2-raw-assignment-diagnostic-002.md/json`；该诊断不作物理同杆判断。

本轮只更改身份决策层，新增 `creator_eval.rod_evidence_dominance_identity.select_stroke_identity`，版本 `raw-evidence-dominance-1`：

1. 先调用原 stroke identity，完整保留每个 proposal 的 finite/LOO/cylinder 拒绝及原全部 marks 的 supported/contradicted/unresolved 审计。只有原 supported 或 unresolved 的 possible 候选进入本轮集合比较。
2. 每个 token 是绑定当前原始观测的精确 `(view_index, raw_row_index, raw_edge_pair_index)`。仅当 A 的全部 token 严格包含于 B，才将 A 标为被 B 支配的部分证据。未知候选的原 mark 状态仍保持未知。
3. possible 候选中**只有一个极大元，且该极大元按原 marks 规则为 supported**，同时搜索 complete，才按新证据支配策略接受它已有的有限几何。多个极大元、unknown 极大元或搜索不完整均不能接受。没有 possible 则拒绝。
4. 相等 token 集合仍各自保留；非子集的无冲突部分重叠、相同行不同 pair、近似或相等几何均不能合并。不做兼容关系的连通分组，不把 unknown 审计改写为 supported。

这是**证据集合上的决策策略**，不是物理同杆等价、真实物理唯一性或全部图像解释完备性证明。若接受，报告用语为“按新证据支配策略接受”，不能写“消除了真实物理歧义”。输出精确复制被选 proposal 的原 segments，不合并部分几何、不重拟合、不补端点或填缺口。

## 输入、缓存与固定下游

直接父 run 是 `g2-all-assignment-identity-dev-20261029-001` 的完整 `all_assignment_identity` 48 行，整轨作为 cached_parent。输入绑定原 RGB/观测、cap8 pool、RGB 标定相机、原 marks、匹配 base/context，及父批次 **8 包、186 个完整有限 proposal**。所有原几何失败、矛盾与 unknown 均保留；不按分数或结果状态选择缓存。

原有限段、LOO、cylinder one-pass/drop 与最终门控已在父批次形成，这轮只读取冻结缓存，不重复执行。原 candidate 来源仍受 cap8、3-view seed、nearest matching、最小 support 与原预算限制；新策略不扩大该搜索域。baseline 与 cylinder 的候选集合仍分别处理，不混绑两臂或不同快照。

原 `_anchor_support` 继续检查有限段投影 y 覆盖与选中测量 band 对 mark 不确定区间的包含；不声称 actual axis 在每个 mark 的精确投影 x 认证。原 boundary、共同 reader、10/27 measured-band admission 及其数值容差保持。只有 native segments 相对父缓存改变时，才执行受影响完整 reader 与 admission；同快照/context/policy 且 native 数组完全相同则缓存父 graph。

正常路径不读取 GT、生成目标几何、真实相机或评价分数；全部正常库存和失败先保存，再由主代理统一评价。原输入、source_snapshot、正常结果与失败记录不覆盖。

## 冻结库存与执行

| 轨道 | 固定范围 | 行数 |
|---|---|---:|
| cached_parent | 父 all_assignment_identity 完整轨 | 48 |
| evidence_dominance_identity | basket01/truss01 × 504/756 × 两尺度 × 六臂 | 48 |
| 总计 | 两轨成对完整库存 | 96 |

尺度为 0.0025、0.005；六臂为 base、baseline、cylinder_support、depth_tls_single_span、depth_ransac_single_span、baseline_boundary。仍是原 640×480 RGB，504/756 是处理设置。空输出、native 不可用/拒绝/未决、执行失败及评分错误分别记录；行数不等于独立对象数或成功数。

先完成少量核心反例和相关静态检查，再冻结协议/config、直接输入及源码身份，执行一次 normal，随后一次 evaluate。反例必须覆盖严格子集、unknown 子集审计保留、unknown 极大元阻塞、相等 token 不合并、部分重叠/同 row 冲突不合并、完整搜索条件与原几何不变。实际测试和运行结果以后按真实收据补充。

评价沿用父批次的 25 mm 曲线容差、2 mm 采样、声明世界坐标无对齐及原端点/null 规则；empty 的 precision 为 null，边界数不匹配的端点评价保留 null，native N/A 不补 0。结果助手只读取已完成评价并机械格式化，公共 JSON 逐字节复制原 evaluation，不自行评分。

## 计划成本与报告要求

计划读取 8 个缓存 bundle、186 个有限 proposal，新增 8 次 family identity、4 次 boundary、4 次 context 恢复；必要完整 reader/admission 各最多 24 次，其余 graph 复用。实际数量以 capture 为准。缓存 186 不算新增 finite 构建，也不是本轮内部拟合次数。

新增 association、cylinder selection、bundle/finite 构建、DA3、RGB 标定、图像 pool 提取、context 搜索、depth 控制重拟合、标注修改均计划为 0。所有历史模型、标注、搜索及有限拟合成本仍按父来源归属，不重记为新增，也不填成历史零成本。物理 DeepSeek 计划 0；Codex 内部子代理另记。

正式结果须保留全部 96 行共同/native 指标及状态、原 identity 审计、新支配关系、极大元/被支配 ordinal、接受/拒绝原因、实际缓存/调用数、freeze/normal/evaluate 内外层时间、真实失败/重试。无 GPU 峰值测量就标未测量，无等工作量比较不报整体速度比。不要为结果改善追加阈值搜索、旧整批重跑或全仓库回归。

主代理负责核心、正式运行和研究判定；本助手独占本协议、结果报告、公共 JSON 与完成后的 G2 页，主代理另存当天第二份 HANDOFF/journal/main。当前 G2 约70%、总进度约55%，0/5 证据项完成、5 项进行中；本协议不预支成功或进度。

## 实际完成收据

核心8测试仅一次，内部1.448秒、shell2.7843627秒，全部通过。首次Ruff返回1，原因是新测试import块的I001格式问题（0.3389508秒）；只修复该import，修复命令返回0（0.3115955秒），没有语义改动或测试重跑。失败与修复记录保存在 `20261029-g2-evidence-dominance-checks-002.*`。

冻结plan SHA为 `794ab0106da9f9a141091647f9eaaa4773275632193fe26e001cc8e896ea60a7`，protocol/config SHA为 `d23fe476ea736c636da2dc9985a756da73f8adc07b79f06316d62efbefc94193`。freeze内部/外层18.5720923/21.368104秒；normal内部/外层55.0399107/58.5724492秒（execution52.2839203）；evaluate内部/外层2.0022541/5.442864秒（scoring1.1213155）。三个正式阶段各一次exit0。

实际4context恢复、8缓存bundle/186缓存finite、8identity、4boundary、4完整reader、4admission、44缓存graph；新association/cylinder/finite构建及模型调用等计划为0的项目均为0。新轨10abstained/28admitted/10parent_empty为含缓存的保存状态，不是48次新准入。两轨各48complete、0failed、0评分错误。

basket baseline极大元[0,2]、被支配[26,33]，仍unresolved；cylinder极大元[0]、被支配[2,4,5]，按新策略接受原0。truss极大元为空，两臂rejected。主代理核验确认8组原proposal_audit完全保留，只有basket cylinder4行共同/native改变，其余44完整graph等于父缓存；本助手只引用该核验。cylinder四行R99.8571429%/P100%、误长0，端点及短段残差仍保留。原baseline测量冲突、boundary无收益和truss失败未解决。

主代理将本规则保留为研究候选，不升级稳定方法，不作物理唯一性证明或独立确认。完整96行和真实成本见[结果报告](2026-10-29-g2-evidence-dominance-identity.md)；[公共JSON](results/2026-10-29-g2-evidence-dominance-identity.json)精确复制evaluation，4,758,415字节，SHA `fac4a8b7f85749f35fd441714887acf675f165c168c5bbcceeab5b687fdd45c7`。G2约70%/总约55%，未验收维持。

下一轮由主代理预先冻结未见受控条件，检查邻杆、宽边界对、缺失视图中的策略误接受，并补所需旧对象回归；不在已见对象继续扫阈值。详见[第二轮交接](../HANDOFF-2026-10-29-02.md)。
