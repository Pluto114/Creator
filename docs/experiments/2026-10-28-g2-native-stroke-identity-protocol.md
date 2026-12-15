# G2：原标记约束native身份关联开发协议（2026-10-28）

状态：8项核心反例一次通过，相关Ruff及runner配置JSON检查通过；freeze/normal/evaluate各一次、均exit0，完整96行两轨各48complete/0failed、评分错误0。run `g2-native-stroke-identity-dev-20261028-001`。G2约70%、总进度约55%，未验收；本轮不预支进度。

## 1. 核心问题与范围

本轮只检验已有原marks能否消解已保存native候选之间的身份歧义，同时保持原有限段、多视图、留一重投影和cylinder最终门控。10/27已确认basket存在多个native解释，原native API未接anchors；共同输出准入只能拒绝误段，尚未恢复目标。该已见失败是开发动机，不用GT选候选、改marks或放宽阈值。

新增入口`creator_eval.rod_stroke_identity.select_stroke_identity`，版本`retained-native-stroke-identity-1`。两臂候选域分别固定：baseline用原selected+alternatives（basket5、truss1）；cylinder用原`methods[cylinder_support].proposal`中经原one-pass drop/轮廓筛选后的proposal（basket2、truss0），不重新挑winner。不是全部43条unique native线，不是完整图像pool，更不是10/24 safe-pruned全pair空间。唯一性结论只对这个明确保存的候选集合成立，不能扩大为全局唯一目标。marks不能找回更早cap8、投影去重、support竞争者筛选或cylinder轮廓筛选已经丢弃的候选。

basket01/truss01均为已见受控合成开发对象。本轮不生成新数据、不重跑DA3/标定、不回跑旧完整批次，不计为新的独立验证。参考[10/27交接](../HANDOFF-2026-10-27.md)与[快速研发节奏](../DEVELOPMENT-FAST-PATH.md)：先5–10个相关核心反例，再冻结新方法单次完整对照；fastpath中的历史50配置规模不机械替代本轮预先定义的96行。

## 2. 正常输入、候选与决策

允许输入为原RGB身份/尺寸、RGB参考标记导出的相机与观测、原marks、原rods中按上述两臂分别固定的proposal集合、匹配base快照及保存共同context/graph。所有行使用原case/view/RGB哈希绑定；marks是稀疏前景成员声明，既不是3D对应点，也不用于拟合、移动候选或延长有限段。GT/生成目标与真实相机/旧评分不得进入选择函数或正常参数。

正常路径：对保存候选通过`build_anchor_proposals`逐一执行原有限段/留一重投影/cylinder最终门控，再将结果交给`select_stroke_identity`。原几何门控拒绝不被marks覆盖；selector只从已有合法有限几何中选择，保持其原坐标、端点和缺口。

selector契约如下：

- 至少2个标注view、每个view至少2个不同标记行；原已有2view×3marks可直接使用，不新增或修订标记。重复坐标不作为独立证据；沿用既有RGB/边界/相机有效性校验。
- 对通过原有限几何门控的每个候选，逐一继承`_anchor_support`检查全部原marks：有限段投影的y区间覆盖mark的y不确定区间，以及固定selected measured row band包含mark的x不确定区间；沿用既有边界数值处理。任一contradicted则该候选contradicted；全部supported才为supported；其余为unresolved。
- possible包含supported及unresolved候选。只有保存候选搜索明确complete、恰好1个supported且possible也恰好1个，才accepted。unknown竞争者阻塞接受，多于1个supported仍阻塞；不以残差排序强选赢家。
- 原几何门控不通过的候选记录geometric_rejection及原原因；无possible则rejected，搜索不完整或仍有竞争则unresolved。原候选ordinal保持唯一、非负和可追踪；非法结构/数据按实际失败保存，不能改成空成功。

上述native支持不是actual axis在每个mark处的精确x投影认证：它检查finite投影y覆盖与固定selected measured band包含。共同轨仍后接10/27的selected actual无限轴准入，两者不能互相替代或混写。

选择函数的`geometry_changed=false`仅指不改被选有限候选的坐标；本轮最终native相对父产物可能由拒绝空输出变为所选几何，必须据真实结果报告，不能误读为所有native与父轨相同。

## 3. 配对来源与完整库存

直接parent为`.runtime/experiments/g2-mark-admission-dev-20261027-001/normal.json`中的完整`mark_admission`48行。parent normal SHA `d804a590cf850d792de92a48cbfd735037d126e5abeff8e9cfebd7c40e76de3a`，parent plan SHA `d2edde10506c3ad6872c6e8508fd4f7e1e667de98d793c3f3e14a90038538fc0`。新freeze仍锁定直接依赖与自身source/config身份；不从旧evaluation复制分数作为正常输入。

| 库存 | 定义 | 计划行数 |
|---|---|---:|
| cached_parent | 10/27预先指定mark_admission整轨原几何 | 48 |
| 新轨未改臂 | base/TLS/RANSAC各自2对象×2分辨率×2尺度，缓存未改几何 | 24 |
| 新轨受影响臂 | baseline/cylinder/boundary各自2对象×2分辨率×2尺度 | 24 |
| 总库存 | 2对象×2处理分辨率×6臂×2尺度×2轨道 | 96 |

六臂为base、baseline、cylinder_support、depth_tls_single_span、depth_ransac_single_span、baseline_boundary；尺度仍0.0025/0.005。不根据状态或评分挑父行；10/22及10/24历史24失败留在原run，不重复拼入本配对库存，也不隐去历史失败。

本轮重做baseline/cylinder native身份选择及native boundary；未变base/TLS/RANSAC缓存。仅native实际变化时重算受影响共同graph，使用相同匹配base、保存context、既有reader及10/27输出准入规则；未变化的共同几何引用缓存并单独标识。两轨采用相同准入定义，不能让新方法绕过旧准入获得不同评价条件。

应分别记录“native变化”“共同reader重算”“共同准入后变化”：native accepted不保证共同reader会输出，也不证明目标恢复。原生轨与完整候选共同轨同时保留，不能用原生成功替代共同失败或反之。

## 4. 冻结、验证与GT评价

先按本次核心风险完成5–10个反例，再freeze→normal完整96行/明确失败→evaluate一次。重点覆盖：唯一充分支持候选、全marks/多行约束、unknown竞争者阻塞、多个supported不强选、原有限/留一/cylinder拒绝不能被marks救回（包含真实`build_anchor_proposals`少于4个fit view的原几何拒绝）、非法/重复marks、保存候选搜索不完整及被选有限几何保持。实际测试列表由测试助手与主代理固定，不能以测试数替代通过证据。

冻结时固定候选集合与ordinal、原输入/marks、parent track、源码/config、共同reader与准入层、物理评价策略。保留原多视图/唯一性/留一重投影约束，不用评价结果重新标注或扫描阈值。只校验本轮直接依赖，不递归全部祖先、不全仓库回归、不默认第二遍全量运行。

全部正常行和失败记录完成后统一评价两轨，继续原25mm曲线容差、2mm采样间距、原声明坐标系、端点及null规则。已见开发GT评价与方法输入隔离；报告可解释既有分数，但不能称盲测。empty的P=null，不是完美精度；rejected/unresolved/error/complete-empty需分别报告。

## 5. 成本与必要字段

以下为结果必须保存的字段建议；实际schema与调用数以冻结runner和执行收据为准，不提前把计划写成已运行：

| 项目 | 记录内容 |
|---|---|
| 直接来源 | run/track、normal与plan SHA、原rods/观测/marks/context/base身份、来源成本owner |
| 候选库存 | 每快照每family的保存候选数/原ordinal、原几何门控结果、全marks支持状态、supported/possible数量、selected ordinal或拒绝原因 |
| 新调用 | view/观测恢复、proposal build、finite/LOO/cylinder门控、identity selector、native boundary、完整点云reader、输出准入的实际调用次数 |
| 复用 | 未改臂行数、native未变导致缓存共同graph的行数、实际重算graph行数；不能把重复两尺度评分算两次native拟合 |
| 时间 | freeze/normal/evaluate命令外层和内部时间；每快照的读取/恢复、候选原门控、身份选择、boundary、受影响reader/准入分别计时，父子计时不重复相加 |
| 资源与失败 | 实际新DA3/标定/搜索/标记修改次数、失败/超时/重试与错误；仅报告确实测得的资源峰值，缺失写未记录 |

原模型、原搜索和历史标注成本继续归来源，不能补为0。本轮新增候选有限/留一/cylinder处理属于真实工作，不得沿用10/27“原native重算0”的旧结论。全reader只在native改变时运行，本轮实际12次，36个新轨graph复用。无可比工作量时不报整体加速比。

## 6. 责任与阶段口径

主代理负责核心路线/执行判定，runner助手与测试助手负责薄入口及必要反例；本助手负责本协议、[结果报告](2026-10-28-g2-native-stroke-identity.md)、完成后的96行/精确公共JSON及G2状态。journal/HANDOFF由主代理写，同文件单一写入者。物理DeepSeek0，Codex内部子代理另计。

当前G2约70%、总约55%，五工作包75/75/75/50/75，0/5证据项完成、5项进行中；本轮形成basket恢复开发证据，但独立范围尚未闭合，工作包粗档不变，进度不涨。之后依据真实正负结果决定是否保留开发候选，不自动升级稳定补丁或G2验收。

## 7. 已完成反例与freeze收据

`.runtime/work-logs/20261028-g2-native-stroke-checks-001.json`记录8项核心反例仅执行1次、exit0，内部0.338秒、外层3.7831692秒；测试及selector Ruff仅执行1次、exit0，外层1.3840970秒。真实`build_anchor_proposals`的3个支持view案例未通过原finite/LOO最少view门控；selector保留该几何拒绝，另覆盖cylinder最终拒绝、unknown竞争者、全部marks与有限端点/缺口不变性。这些是解析契约验证，不是数据集恢复或full-pool身份证明。

`.runtime/work-logs/20261028-g2-native-stroke-runner-001.json`记录runner Ruff一次通过、配置ConvertFrom-Json通过；未提供独立检查时长，不补写0。runner SHA为`cc5b586713011f168a7e57addf9f31a4211d585c3b5ebc8e3d04169a37c76a6a`，该收据自身未执行正式实验；主代理后续freeze另记。

| 冻结身份 | SHA-256 |
|---|---|
| protocol/config | `b96d04d9890c250ee6ecd20ebb0907cbbb98175c955ab1950e6c23234cd87b31` |
| plan | `e3db34fb35bc70c9e15e876892ee5253c11014f42520614367b3d1cff69c55d8` |
| cached-normal | `e0947b588296b434ea39ee4562c79b2b6e6b643c066c2321ad6a4abf6877514a` |

主代理freeze命令`python -B scripts/run_g2_native_stroke_identity.py freeze --run-id g2-native-stroke-identity-dev-20261028-001`一次exit0。内部20.1919119秒、外层34.8473672秒，外层2026-10-28T14:51:02.1862113+08:00→14:51:37.0435893+08:00；freeze-timing记录无递归祖先审计、GT读取false。收据为`.runtime/work-logs/20261028-g2-native-stroke-identity-freeze-001-command.json`。normal/evaluate随后各一次exit0；完整收据见下一节。

## 8. 完整执行记录（不修改冻结定义）

两轨各48complete/0failed、评分错误0，实际新增4context restore、8bundle build、16finite proposal build、8identity、4boundary、12完整reader、12axis admission，新轨36条共同graph缓存。新DA3/标定/图像证据提取/association搜索/context搜索/depth控制重拟合/marks修订均0。新轨admission状态36admitted/6abstained/6parent_empty包含缓存状态，不等于48次新准入。

normal内部总54.1761673秒（execution51.3892803）、外层58.1743083；evaluate内部总1.9389829秒（scoring1.1613594）、外层5.4641802。主代理主审计确认12条basket受影响共同几何变化，其余36完整graph与父缓存相同；truss24共同/native保留，三种受影响臂各条件下几何两两相同。basket共同/native R99.8571429%、P100%、误长0，但native较1.4m真值短46.6133mm、端点约27.8285mm，不宣称精确恢复。完整96行及范围限制见[结果报告](2026-10-28-g2-native-stroke-identity.md)。公共JSON SHA `5f7a24452b908ad5c8b16f5f455489540e5c260ba10abe2eacb387106ff11df6`。G2约70%/总约55%、未验收维持。
