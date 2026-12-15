# G2：原标记输出准入开发协议（2026-10-27）

状态：7项核心反例一次通过、相关Ruff通过；freeze、normal、evaluate各一次且全部exit0。run为`g2-mark-admission-dev-20261027-001`。当前G2约70%、总进度约55%，G2未验收；本轮未形成目标恢复/独立范围闭合，进度不涨。

## 1. 问题、范围与单一干预

10/24完整正链搜索已解除两个对象的配对预算阻塞，并保留truss原19条正链及24个共同输出；basket仍错读或为空。今日检验保守的输出准入：旧reader选出的actual TLS轴必须与全部原标记的`foreground_bands`一致，才允许原共同几何继续输出。它只可能保留或删除原输出，不移动坐标、不新增拟合、不补段，也不声称恢复目标。

主代理的GT外现有快照观察为：basket504有38个supported points且仅一个轴，所选轴对原bands的excess约18.9/20.5 px，旧reader仍输出；basket756有31个点，但已在dominant_axis阶段拒绝。原native baseline因5个互相竞争的多视图线解释而ambiguous，旧native API不接anchors；其拒绝与本轮共同输出准入分开。原生拒绝细节及边界见`.runtime/work-logs/20261027-g2-native-inspection-001.md/json`。这些是本轮干预的动机，不能据已见GT选择一个“正确”候选或更改标记。

对象basket01/truss01已见并参与开发，本轮是开发消融，非新独立测试。原10/22的24个失败保留在原run与历史报告中，本轮以10/24成功完成的48行作为直接parent，不把历史失败重新拼入本96行。

## 2. 正常输入与GT边界

正常阶段允许读取冻结的原RGB身份/尺寸、从RGB尺寸参考导出的相机与投影观测、原marks、保存的safe-pruned context、匹配原base身份，以及10/24保存的完整共同graph/原native产物。原base只用于身份与已存诊断，不重新加载完整点集执行reader。投影view恢复仅使用已有导出观测，不重新标定。

直接parent是`.runtime/experiments/g2-safe-pruned-search-dev-20261024-001/normal.json`中`track=safe_pruned_search`的48行正常几何，不能复制旧evaluation分数作为新评分输入。其normal SHA为`361d51782513ca2e97fbc40532013f25d762d8bf813189977c66f0bea818e2a8`，旧plan SHA为`6844b956f81b8d320aa5afa5d6bdcc868463dd5b2969dc0b868576fcae3c8546`；本轮仍需freeze直接依赖与新协议/source身份。

输入/anchors核对收据见`.runtime/work-logs/20261027-g2-input-inspection-001.md/json`：12点均与manifest的case/view/RGB声明SHA相符且在原640×480图内，但它们仅声明稀疏正前景成员，不能当跨view三维对应。原RGB/marks不改，原504/756快照各自配对使用，不能用处理分辨率直接解释原像素坐标。

禁止把GT、生成目标几何/真实相机、旧评价评分或本轮评价结果输入准入判断。主代理及报告已见历史分数，因此本轮不称盲测；评价数据隔离仍须保留。只有全部96行正常库存或明确失败记录形成后才evaluate。

## 3. 输出准入定义

1. 对保存的旧graph及其selected actual TLS轴执行一次准入检查，使用原相机/投影公式和原`foreground_bands`，不重拟合，不重排候选或选择另一个轴。
2. 所选无限轴必须通过全部原band的像素区间检查；不要求/不证明有限段覆盖所有mark行或目标身份。每band数值容差为`64 * np.finfo(float).eps * max(1, abs(left), abs(right), abs(projected_x))`原图px，无可调px容差。共线契约另用`64 * eps * max(1, max(abs(segments)), max(abs(center)))`米。投影无法确定则abstain；非空graph缺合法model或输出不共线则ValueError失败。支持full/compact保存graph，不重选另一轴。
3. 任何band越界，新的共同输出`segments`置空，并保留原图、原几何身份与拒绝原因。输入中已空输出保持为空；错误/缺少必要身份或数据要如实留失败/诊断状态，不能伪装成通过。
4. 通过者逐项保留原共同几何；所有原native几何/来源状态保持不变。native不因共同轨准入而改分段、补拟合或转为新方法成绩。

这个干预发生在既有reader选择之后。它测试“拒绝违背已给标记的所选轴”能否减少误输出，不回答如何选到正确目标、如何恢复缺失几何，也不自动证明相机、标记或身份全部正确。truss应保持的预期必须由实际产物验证，不提前写成结果。

## 4. 完整库存与调用预算

| 轨道 | 来源/操作 | 行数 |
|---|---|---:|
| cached_parent | 10/24的safe_pruned_search正常几何，原样缓存 | 48 |
| mark_admission | 同一48行graph逐行执行保守准入 | 48 |
| 合计 | 2对象×2处理分辨率×6臂×2尺度×2轨道 | 96 |

六臂为base、baseline、cylinder_support、depth_tls_single_span、depth_ransac_single_span、baseline_boundary；两尺度为相机跨度比例0.0025/0.005。全部行、全部拒绝/空/失败均保留，不按结果删臂、删尺度或删对象。

实际新增4次projection-view恢复和48次graph admission调用；新DA3、RGB标定、context搜索、boundary精修、完整点云reader、原native重拟合和marks修改均0。冻结/normal/evaluate的实测内外墙钟分列，恢复与admission成本单独记录；旧模型/搜索/标注成本引用来源，不补写历史零成本，不与不同工作量旧批次计算整体速度比。

## 5. 反例、执行顺序与评价

7项核心反例一次验证通过后，执行freeze→normal完整96行→evaluate，各一次、exit0。由主代理/测试助手固定并执行反例，至少覆盖原轴合法保持、一个band明显越界拒绝、数值边界/epsilon、原输出为空、退化或缺少轴信息、native不变与输入不被改写等实际契约；准确case清单及结果写收据，不因测试数达标宣称机制普适成立。

freeze锁定新配置/直接源码/parent几何/投影view依赖，保留失败，不重跑旧完整批次。normal形成所有行和失败收据后，evaluate用原物理策略统一评分两轨：curve tolerance 25 mm，curve spacing 2 mm，原坐标系、端点/空输出规则不改，不用GT选准入阈值或追补提示。

结果分别回答：是否遵守全部原marks、多少旧输出被置空、是否保留truss共同几何、是否减少容差外误长、恢复率与空输出成本怎样变化。empty的P=null、端点不适用/null与失败必须分开；降低误长不等于增加召回，更不等于目标恢复。

## 6. 责任、公开记录与阶段状态

主代理与runner助手负责实现、冻结、真实执行及研究判定；报告助手负责本协议、[结果报告](2026-10-27-g2-mark-admission.md)、完成后的96行表/精确公共JSON和G2状态同步。实际冻结身份与执行状态见下方收据。

物理DeepSeek本轮0次；Codex内部子代理另计。G2约70%、总约55%，五工作包75/75/75/50/75，五证据项仍进行中。后续进度仅按真实成果由主代理判定，本轮减少误输出但没有恢复或独立验证闭合，因此维持不变。

## 7. 真实执行收据

`20261027-g2-mark-admission-checks-001.json`记录7项核心测试仅执行1次，内部0.059秒/外层1.6661586秒，exit0；相关Ruff外层0.4824973秒、exit0。测试前静态发现缺model字段原抛KeyError，主代理已修为契约要求的ValueError，再执行唯一一次测试；没有失败测试调用或真实旧快照重跑。

冻结protocol SHA `d8b41985e664da59b72632334b230b6d1f82f068c02b4f9ce5554a6a5eed2744`，plan SHA `d2edde10506c3ad6872c6e8508fd4f7e1e667de98d793c3f3e14a90038538fc0`，cached-normal SHA `a2e4206a4f2d162f9940084578cd03014c9e230579e2e80ac64df49560b434be`。freeze内部8.7486793秒、外层14.2136277秒；无递归祖先审计、无未使用base数组哈希、GT读取false。

normal：cached_parent48+mark_admission48=96，两轨各48complete/0failed，准入状态12abstained（basket504）、12parent_empty（basket756）、24admitted（truss），准入errors0。4次投影view恢复、48次准入，其余计划禁止的新调用均0。normal内部总1.6008973秒，其中execution1.1950640秒，外层3.1617586秒。

evaluate评分错误0，评分内部0.2273062秒、阶段内部总0.3896900秒、外层1.8050341秒。共同empty不是恢复，所有原native保持复用。完整96行与主代理判定见[结果报告](2026-10-27-g2-mark-admission.md)，公共JSON SHA `88549608ba3183f909d5e62fcaa7f7871d526f2e444c2c53a40f38c9d8033e7c`。上述为执行记录，不修改冻结定义。
