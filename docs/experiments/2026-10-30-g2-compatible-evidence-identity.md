# G2 兼容视图扩展身份选择：开发结果

日期：2026-10-30。run `g2-compatible-evidence-identity-dev-20261030-001`，方法`compatible-view-extension-1`。[协议](2026-10-30-g2-compatible-evidence-identity-protocol.md)在新批次结果前写入。**已完成：上一轮11行误接受全部退回未决，两个相同轴正控制保留；basket cylinder四行既有恢复保持。保留为保守研发候选，不升级稳定版本，不宣称G2通过。**

## 1. 改了什么

新增`rod_compatible_evidence_identity.py`，冻结历史raw-token-only规则不改。新策略仅允许增加完整视图，要求共享拟合line和完整row/pair相同、原finite门控和输入绑定有效、有限分量数一致，匹配端点变化不超过原网格步长；胜出者须原marks全部supported并直接覆盖每个possible竞争者，不沿兼容链传递。原几何与marks审计保留，不做重拟合或几何拼接。

网格容忍是新增研究判断，非物理身份等价或原门控已有的保证；每个端点最多一格变化仍允许缺口宽度变化至两格。equal tokens和未被直接覆盖的unknown继续阻塞。没有GT阈值扫描。

## 2. 实际跑了什么

freeze、stress-normal、stress-evaluate、real-normal、real-evaluate各执行一次，均exit0；两个normal库存分别完整落盘后再评价。16新stress行与48新开发行均0执行失败、0评分错误。压力批达到预定继续条件，才进入图像管线缓存批次。没有修改冻结后方法、参数扫描或正式重试。

| 阶段 | 外层秒 | 内部秒 |
|---|---:|---:|
| freeze | 14.6965098 | 11.9534236 |
| stress-normal | 7.7845470 | 4.8076874 |
| stress-evaluate | 3.0830121 | 0.3123786 |
| real-normal | 34.3249939 | 31.0965083 |
| real-evaluate | 4.2957849 | 0.5696832 |

压力阶段实际复用16包、执行16次新selector；没有重新生成输入、执行finite或重复旧selector。图像管线阶段实际4次context恢复、8次selector、4次boundary，复用8包186个finite；48个graph均与父轨完全相同，因此新reader/准入均0。新轨共同/native的96个评价槽位复用，fresh geometry scoring为0；其中base的native为不适用，不把96槽位当作96个有效原生曲线分数。旧对照另计32条stress及48条图像管线缓存行。缓存有历史运行成本，不计成本为零的独立新实验。

正式实验批次新增DA3、RGB渲染/标定、图像提取、association搜索、cylinder筛选、finite构建、标注、物理DeepSeek均0。unit构造另有真实finite/LOO调用，未单独计数，不并入缓存批次的0次；不为补计数重跑。六项unit测试仅运行一次，unittest报告12.416秒、外层14.920564秒；测试Ruff首次通过、外层0.410666秒。核心首次Ruff通过但耗时未计，保留null；runner首次Ruff通过、外层0.4126873秒，随后修正父来源元数据后再次检查通过；AST/JSON解析及`--help`导入检查通过。手工unit几何只是契约测试，不当作新finite拟合证据。

## 3. 对照来源与范围

第一阶段使用10/29已见八个analytic候选接口条件的16包，只新增16次selector；原strict与raw-dominance的32行对照直接引用。候选/marks是显式注入，不是新RGB、原图像pool可达证明或真实错误率。

第二阶段使用既有controlled-synthetic RGB管线的basket/truss、504/756共八包186个finite候选，新增八次selector，形成48新方法行与48缓存父轨。这里的“图像管线候选”不是实拍；本矩阵也不是原快速研发50配置或旧对象完整回归。native和下游条件完全一致时复用graph与评分，差异才执行受影响阶段。

缓存来源分别为`g2-evidence-dominance-stress-20261029-003`及`g2-evidence-dominance-identity-dev-20261029-002`；后者finite包仍绑定`g2-all-assignment-identity-dev-20261029-001`。原cap8、三视图seed、nearest匹配等覆盖限制保持，并非全图像解释穷举。评价沿用25mm曲线容差、2mm采样、25mm gap guard及原世界坐标，不对齐、不缩真值域。

## 4. 关键正负结果

压力批新规则接受3行、未决13行，容差外误接受0、相对原strict新增误接受0、正guarded-gap增量0；两个stress01正控制均接受。原strict接受1/未决15，旧raw-dominance接受14/未决2且误接受11，均以缓存原结果保留。**11行误接受被阻止的方式是空输出、R=0/P=null，不能表述为这些场景的目标已恢复。**

| 已见条件 | 新baseline | 新cylinder | 结果解释 |
|---|---|---|---|
| stress01，相同轴完整view扩展 | 接受B | 接受B | R/P100/100，误长0，端点2.5mm |
| stress02，30mm偏轴 | 未决 | 未决 | 阻止旧两行误接受 |
| stress03，60mm偏轴 | 未决 | 接受A | baseline误接受被阻止；cylinder原先已筛掉B，保留原正确A |
| stress04，宽band偏轴 | 未决 | 未决 | 阻止旧两行误接受 |
| stress05，partial缺markedview且偏轴 | 未决 | 未决 | unknown不再由不兼容候选覆盖 |
| stress06，相等tokens | 未决 | 未决 | 保持竞争 |
| stress07，额外rows跨缺口 | 未决 | 未决 | 原550mm guarded-gap误填退为0，来自空输出 |
| stress08，额外rows延长端点 | 未决 | 未决 | 原500mm端点错误不再输出，端点评分为null |

这批反例是已见接口条件，结果不是新未见确认。stress07的旧partial仍有50mm guarded-gap残差；本轮没有修复其finite几何，也不能据新空输出称缺口重建成功。

图像管线开发批48个新graph、native几何与父轨保持，所有评分复用；本轮没有新增恢复量。basket baseline仍有独立竞争解释，baseline/boundary继续空；cylinder仍选原ordinal0，四行共同/native R99.8571429%、P100%、容差外误长0。truss24行与父轨完全一致，boundary仍无独有净收益。

| basket cylinder | 共同R/P % | 共同端点误差mm | native端点误差mm |
|---|---:|---:|---:|
| 504 / 0.0025 | 99.8571429 / 100 | 27.828529 | 27.828529 |
| 504 / 0.005 | 99.8571429 / 100 | 27.909398 | 27.828529 |
| 756 / 0.0025 | 99.8571429 / 100 | 27.828529 | 27.828529 |
| 756 / 0.005 | 99.8571429 / 100 | 27.828529 | 27.828529 |

native长度1.353386739m，对1.4m真值仍短46.613261mm，不是100%恢复或端点精确。一次只读核验确认24/24原proposal_audit、supported/possible计数保持，real八份bundle来源SHA相同。basket cylinder两分辨率的partial2/4/5均直接被0覆盖，候选间端点差约0.0374/0.4247/0.3128mm，原步长6.414155162mm；这些是候选间差异而非GT误差，也不证明物理同杆。审计记录在`.runtime/work-logs/20261030-g2-compatible-audit-001.md/json`，没有额外评分。

## 5. 下一步与进度

主代理判定：保留本轮保守规则为研发候选；优先执行旧chair/aframe完整回归，并冻结新的、可由RGB管线产生的压力条件，不再在这八个已见条件上追分调规则。独立实拍/外部证据仍缺；不升级稳定版本。

原始产物位于`.runtime/experiments/g2-compatible-evidence-identity-dev-20261030-001/`；命令、stdout前缀为`.runtime/work-logs/20261030-g2-compatible-{stage}-001-*`，五项主日志为`.runtime/work-logs/20261030-g2-main-001.md/json`。详见[新交接](../HANDOFF-2026-10-30.md)。

| 冻结或公共产物 | SHA256 |
|---|---|
| plan | `3c3e534a4a097c81e1662e08ab12884e3c65a40a162dfaeacf12e20702098efb` |
| config | `8cbcb15702fb21c5400ea4c7ffc588ce961508680d3aafaf5604711b244c3ac3` |
| 方法源码 | `c9397f4706db15fa305858e21f2b6b8957c1cad2e18004012628bc40daa145ad` |
| [压力评价精确副本](results/2026-10-30-g2-compatible-evidence-identity-stress.json)，86,667字节 | `c4cbd7aa8bfb6fdbbf44705c04ca9c405c7ab960a487e102a7155dffa828f0b0` |
| [图像管线评价精确副本](results/2026-10-30-g2-compatible-evidence-identity-real.json)，4,842,685字节 | `b42dcf8ae8d27fd2a388e0c593d0667ddcc6e5a9be1b4934a4baf6fc13119c9c` |

G2约70%；总进度约55%。尚未验收，稳定版本未升级；证据项0/5完成、5项进行中，工作包粗档75/75/75/50/75不变。
