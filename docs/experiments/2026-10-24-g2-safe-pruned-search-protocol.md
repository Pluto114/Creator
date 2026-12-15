# G2：全pair必要条件门控开发协议（2026-10-24）

状态：8项核心反例/契约检查一次通过、相关Ruff通过，freeze/normal/evaluate均exit0。新48行complete、缓存48保留24失败；GT前truss原19条正链集合及24个共同输出完全保留。执行与结果见[完整报告](2026-10-24-g2-safe-pruned-search.md)。协议冻结定义与预算保持不变，G2约70%/总约55%，未验收。

下列第1–6节保留运行前的研究定义与待验证目标；执行后证据以上述状态、后附收据及结果报告为准。run中的protocol SHA对应冻结配置JSON，不是这份持续追加状态的说明文档。

## 1. 问题、范围与假设

10/23的窄seed family只保留truss原19条条件后正链中的2条，并出现共同读出退化，已经被主代理淘汰为稳定替换。本轮保留全部原pair seeds，研究在执行完整池匹配前用原标记支持条件拒绝不可能成为最终正链的proposal。basket01/truss01均为已见对象，只能称开发/诊断；本轮不新增独立对象、盲测或实拍证据，不重开G1。

待验证目标是：在新旧两条搜索均完成、参考原穷举有充分预算的条件下，最终条件后正链集合相等。**当前这是目标，不是已证实结论；不宣称旧raw预算拒绝、fallback、audit或中间计数行为等价。** 本轮门控与预算核算同时明确记录，不能称预算完全不变。

## 2. 唯一搜索路线与保留语义

1. 按原顺序和原几何公式枚举全部跨view原pair seeds，不限制为少数标注view seed，也不以新子池替换原seed family。
2. 用原公式得到3D proposal及其投影。对每个marked view，先检查该投影能否按原匹配规则匹配至少一个“支持该view全部原marks”的候选。任何marked view的此类匹配数为零时作必要条件拒绝；不得用GT、分数或目标端点决定门控。
3. 幸存proposal仍执行原完整候选池匹配、原至少4-view要求及原conditioning。不能将门控子池直接当作最终匹配池，不能用门控通过替代原完整匹配与conditioning。
4. 原几何/匹配阈值、数值判断、chain构造及conditioning语义保持；未获充分验证时只称拟安全门控，不称已经证明完整解不遗漏。

新方法必须同时记录raw枚举规模、被门控拒绝数、full-match幸存数、各预算状态、未conditioning signature数、最终正链数及context身份。只有正常完成的最终正链集合参与等价性结论；预算中断不能冒充空的完整解集。

说明性必要性论证：对marked view v，记原完整匹配的候选集合为M_v，支持该view每一个原mark的候选集合为S_v=各mark supported集合的交集。原conditioning后的正链必有M_v与S_v的交集非空；若该交集为空，后续原conditioning不可能把它变成正链。因此门控使用原投影和匹配语义检查这个必要条件，幸存仍需全部原步骤。去重仅删除完全相同的候选index tuple，不合并不同成员；确定性交集与这种同一tuple去重可交换。该论证的范围是充分预算下完成搜索后的最终正链，不包含中间audit、旧预算拒绝或fallback行为等价。

## 3. 明确预算

| 预算/约束 | 固定值 | 解释 |
|---|---:|---|
| raw enumeration cap | 1,000,000 | 全部原pair枚举的上限；与旧raw pair上限不同 |
| full-match survivor cap | 500,000 | 通过门控后进入原完整池匹配的proposal上限 |
| survivor unconditioned signatures cap | 100,000 | 保持原未conditioning signature上限；不是最终正链上限 |
| batch size | 512 | 固定批量，不扫描 |
| worker timeout | 900秒 | 每worker预算；超时/中断保留失败，不自动重试 |

原500,000的raw-budget拒绝行为与本轮双层预算不等价。预算上限、门控规则或候选池不因看到输出而调整；不因basket失败或truss退化换对象、修改标记或追加参数搜索。

## 4. 数据、缓存与运行库存

| 组 | 行数 | 来源/调用口径 |
|---|---:|---|
| cached_original | 48 | 复用`g2-independent-objects-20261022-001/normal.json`完整库存，含原24行失败；统一评价，不复制旧scores为方法输入 |
| 新safe-pruned context/reader | 48 | 2对象×2分辨率×6臂×2尺度；4个worker各12行 |
| 合计 | 96 | 计划库存数，不表示成功行数 |

对象basket01/truss01；处理分辨率504/756；六臂base、baseline、cylinder_support、depth_tls_single_span、depth_ransac_single_span、baseline_boundary；reader跨度比例0.0025/0.005，两尺度均报告。原图640×480，756为上采样处理，不新增拍摄信息。

沿用原匿名RGB、RGB标定相机、公开参考CAD、原marks、四份prediction/base及已有原native几何，保持各快照匹配关系。稳定boundary-patch-1、BracketedOccupancyReadout与物理评分固定：25mm曲线容差、2mm采样、原端点保护及尺寸参考世界坐标，不另对齐或按结果裁剪。

计划新增context4次、boundary精修4次、共同readout48次；新增DA3、RGB标定、原native重拟合和marks修订均0。boundary精修是实际新工作，不把“原native重拟合0”写成所有拟合调用0。旧正常记录/失败及稳定源码不回写。

## 5. 执行次序与验证边界

先完成不依赖评测GT的必要测试，再冻结完整协议、配置、直接来源及输入身份。之后形成全部normal输出或明确失败库存，再统一evaluate；不得读GT来决定门控、预算或选择成功对象。

本轮必须验证原truss的19条条件后正链全部保留：需要按完整链成员/signature集合核对，不以数量相同代替集合相同；504/756各自匹配来源context。对充分预算原穷举的最终正链等价性应给出测试证据与适用范围，不将有限实例测试扩大为任意输入的完整数学证明。basket旧搜索因预算未完成，其原0条不能当作正确完整参考；basket是否改善仍未知。

需要覆盖的契约是：全pair枚举没有缩seed；门控拒绝不遗漏原可接受正链；幸存仍执行原完整池匹配与conditioning；预算边界/失败保留；原19条truss正链保留。具体测试、命令与真实结果随后在报告中记录，不从代码存在推断测试通过。

## 6. 结果、成本与决策

结果报告保留全部96行的共同/原生状态、R/P、容差外长度、端点及段数。失败、拒绝、空输出、not_applicable和端点null分别记录，不填0；旧24失败不因新行成功而改写。分别判断执行预算是否解除、最终正链是否保留、共同输出是否保持以及boundary相对base有无净收益。

记录freeze、normal、evaluate内部与外层成本及四worker的加载/context/门控与匹配（如有实测分项）/boundary/reader成本；缺失分项保留缺失，未确定延迟不归因算法。历史DA3/标注成本归原source owner，不算本轮0成本，也不据共享桌面单次整体耗时宣称加速比。

是否保留该开发路线由主代理根据真实测试和结果判定。当前工作粗估维持G2约70%、总约55%，未验收；建立协议不预支结果。完整报告入口：[本轮报告](2026-10-24-g2-safe-pruned-search.md)。

## 7. 已执行检查与冻结身份

测试收据`.runtime/work-logs/20261024-g2-safe-pruned-checks-001.json`记录：`tests/test_g2_safe_pruned_search.py`仅运行1次，8项全部通过，测试内部1.837秒、外层6.7015237秒；相关测试与模块的Ruff exit0、外层1.3716659秒。构造的五view反例中，窄seed最终0链，原穷举和safe各为同一条最终正链，safe枚举10对。这是核心反例/契约证据，不替代正式run中原truss19条链集合核验，亦非任意输入的实测穷尽证明。

冻结protocol SHA为`146e786627fd28618faeac911e3116cdfad294e7104c9679a0e2e62522fd390a`，plan SHA为`6844b956f81b8d320aa5afa5d6bdcc868463dd5b2969dc0b868576fcae3c8546`，cached-normal SHA为`675b9be7522a7fd515d88b5822e8ef117a1502d47a26d073e5c83846ad4826f9`。来源normal SHA为`3aed5b214d9e27525477990c9d4edfa511e57b3147308ce1397ae4eeb9223536`；原4次DA3及922.7823713秒normal仍归10/22来源run。

freeze内部19.6865848秒、外层33.8880468秒，exit0；直接来源核验1遍、无递归祖先审计、gt_read=false。内部各项计时见run的`freeze-timing.json`及[本轮报告](2026-10-24-g2-safe-pruned-search.md)；外层命令收据为`.runtime/work-logs/20261024-g2-safe-pruned-freeze-001-command.json`。本次记录没有读取GT或评价，进度维持70%/55%。

## 8. 执行完成记录（不修改冻结定义）

正式normal形成96行，新增48行complete/0failed，缓存48行保留24complete/24failed；evaluate评分错误0。GT前保留性收据`20261024-g2-safe-pruned-retention-001.json`确认truss两分辨率各19条最终正链集合完全相同，24个共同segments数组与原缓存完全一致。basket全枚举628210对、门控拒绝628184、full-match26、最终5链；truss全枚举222631对、拒绝222601、full-match30、幸存未conditioning签名22、最终19链。basket旧预算失败不提供充分预算穷举的完整参考。完整分数、失败/空/N/A、成本及主代理判定见结果报告，不以执行完成替代补丁净收益或G2验收。
