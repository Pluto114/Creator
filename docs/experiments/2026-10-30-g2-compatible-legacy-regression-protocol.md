# G2 兼容身份选择：旧对象完整回归协议

日期：2026-10-30，第二轮。run `g2-compatible-legacy-regression-20261030-002`，入口`scripts/run_g2_compatible_legacy_regression.py`，配置`configs/g2_compatible_legacy_regression_v1.json`；三阶段为freeze、normal、evaluate。本轮将第一轮冻结的`compatible-view-extension-1`原样应用于旧chair01/aframe01完整开发矩阵，不修改核心规则，不重跑上一轮unit、接口stress或basket/truss缓存批。

## 问题与判定范围

本轮只问：包含完整assignment保留、兼容身份选择和原标记输出准入的当前方法，在既有chair/aframe四快照上保留了哪些恢复，又引入了哪些退化或拒绝？必须保留全部48新行及48旧对照，分别报告正常执行完整性与几何质量，不能把执行成功当作候选通过。

本轮不会因为结果不好修改方法、挑分辨率/尺度、删行或追加调参重跑。预先固定稳定升级阻断条件：任一原共同输出为clean（P=1且R>0）的行出现R下降，或任意共同输出相对父轨增加容差外误长/guarded-gap；仅用`1e-12`排除数值舍入差异，不是新几何容差。完整48新行跑完，不因单行触发而删减后续库存；若触发则阻断稳定升级，不调参挽救，也不立即追加同路线GPU实验。新RGB准备可保留供后续，不计本轮验证。

旧正确非空变空及其他召回下降也逐对记录；拒绝导致误长下降时同时写明R=0/P=null，不能称目标恢复。旧Aframe已有容差外误长，不将其绝对值全部归成本轮新增；共同输出和native新增曲线分开比较。完整96/0软件错误只表示执行完成，上述阻断规则不替代整个G2验收要求。

## 冻结方法与输入

核心版本与第一轮相同，源码`experiments/src/creator_eval/rod_compatible_evidence_identity.py`，SHA `c9397f4706db15fa305858e21f2b6b8957c1cad2e18004012628bc40daa145ad`。整view扩展、共享line/完整rowpair一致、原finite门控有效、分量数一致及原grid尺度内端点兼容、supported候选直接覆盖全部possible等规则不变。网格容忍仍是研究选择，不是物理同杆保证或亚网格缺口安全证明。

四快照为chair01/aframe01×504/756，共用各对象原五张RGB、RGB参考标定相机、原六marks及匹配base。直接bindings来自`.runtime/experiments/g2-readout-diagnostic-20261019-001/plan.json`。正常阶段按原`g2.build_context`重建四次context，并核对历史context SHA；不得将旧不完整序列或别的快照context视作同一输入。

完整旧48对照取`.runtime/experiments/g2-resolution-dev-20261018-002/normal.json`，评价来源为同目录`evaluation.json`。10/19只有base/baseline/boundary三臂24缓存行，不能替代完整父轨。旧normal没有当前axis_admission和selected_readout，故本轮是当前完整方法回归，**不是只改selector的单因素实验**。all-assignment候选保留、身份选择与输出准入均与旧轨存在差异，结果不能唯一归因于兼容规则。

| 快照 | raw/rods来源 | base来源 |
|---|---|---|
| chair/aframe 504 | `g1-end-to-end-20261013-001/repeat-0/{case}/` | `g1-stable-replay-20261017-001/repeat-0/{case}/bundle/base` |
| chair/aframe 756 | `g2-resolution-dev-20261018-001/{case}-756/` | 同目录`bundle/base` |

以上目录均在`.runtime/experiments/`。首次freeze绑定新runner/config、原核心及直接输入，不递归重算全部历史祖先。旧001收集失败、002恢复历史及此前各轮成功/失败保留，不覆盖。

## 完整库存与实际成本

2对象×2分辨率×6臂×2跨度比例，完整新48行；六臂为base、baseline、cylinder_support、depth_tls_single_span、depth_ransac_single_span、baseline_boundary，两尺度为0.0025/0.005。完整旧48轨缓存，合计96行；这是既有旧对象矩阵，仍不是原快速研发50配置，也不是新独立测试。

正式计划工作为4context重建、4all-assignment搜索、4cylinder筛选、8finite bundle、8identity、4boundary及48共同reader/准入。原生finite实际proposal数、搜索尝试数及失败从真实输出记账；旧chair参考尝试241、aframe5120，不把所有快照硬编码为5120。所有原finite/LOO/cylinder门控按既定规则执行，原marks不会参与几何拟合。

base/TLS/RANSAC的原native几何沿用对应父轨，包含拒绝和错误几何；它们仍随当前统一reader/准入重读，不从旧评价分数挑选。新增DA3、标定、RGB渲染与标注为0；本轮不运行新的unit fixture。物理DeepSeek仅`D:/deepseek/collaboration`一个，本轮不调用。正在准备的新RGB条件不计入本回归的已执行范围。

## 正常输出、评价与报告

freeze后执行一次完整normal，所有正常输出或显式失败记录固定后才evaluate。正常方法不得读GT、旧评价或生成配置选候选；评价单独读取旧固定truth。禁止按结果改marks、目标域、容差或输出。

沿用原世界米制坐标，无对齐；曲线容差25mm、采样2mm、gap endpoint guard25mm。行对应键为`(case_id, process_res, variant, fraction)`，旧repeat=0。保存`physical.recovery_fraction`、`precision_fraction`、`boundary_max_error_m`、`guarded_gap_false_length_m`以及顶层`false_predicted_length_m`；native使用对应`native_physical`及`native_false_predicted_length_m`。null与边界数不匹配保持，完整轨失败不可补成功分数。

旧对照共同48行均complete、非空、0评分错误，guarded-gap均0。旧chair全patch臂和756 base为R/P100/100、误长0；504 base细/粗R96.129/98.194%。旧Aframe存在明显尺度敏感：756 base粗R/P53.688/79.381%、误长224.336mm，boundary粗71.584/70.483%、误长490.273mm，而boundary细100/99.642%、误长5.998mm。上述是评价前已知的历史记录，不是新结果或调参目标。

报告新/旧完整库存、native选择状态、准入拒绝、R/P/误长/端点/缺口的成对变化、真实命令及分项时间。每行保存`pre_admission_graph`作为准入前正常诊断，不另外评分，也不将其当作独立消融。评价`rows`为新48行、`cached_controls`为旧48行，`comparisons`保存预声明增量，`summary`记录稳定升级阻断状态。固定五项主日志：改了什么、实际跑了什么、对照来源、关键正负结果、下一步。未完成范围不写通过，不凭48/96行增加独立对象数量。

G2约70%、总约55%，尚未验收；独立实拍/外部证据仍缺。协议已执行；完整结果与阻断判定见[结果报告](2026-10-30-g2-compatible-legacy-regression.md)，以上规则未按结果修改。
