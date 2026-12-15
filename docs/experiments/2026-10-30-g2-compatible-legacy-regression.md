# G2 当前完整方法旧对象回归：2026-10-30 第二轮

**回归触发预声明阻断：16条旧clean共同结果召回下降，停止当前整体方案的稳定升级。** 新48行和旧48控制完整、执行/评分错误0，只表示实验完成。没有改核心或调参挽救，也没有继续新RGB/GPU实验。

run `g2-compatible-legacy-regression-20261030-002`；[协议](2026-10-30-g2-compatible-legacy-regression-protocol.md)预先固定方法、完整库存与停止条件。[完整评价JSON](results/2026-10-30-g2-compatible-legacy-regression.json)精确复制原评价，保留全部新48、旧48及配对差值。

## 1. 改了什么与对照边界

核心`compatible-view-extension-1`原样冻结，SHA `c9397f4706db15fa305858e21f2b6b8957c1cad2e18004012628bc40daa145ad`。新增旧对象回归runner/config；将当前all-assignment保留、原finite/LOO/cylinder门控、兼容身份选择、boundary、共同reader和mark admission应用于旧chair/aframe四快照。

完整旧48轨来自`g2-resolution-dev-20261018-002`；其graph没有当前axis_admission/selected_readout，不能当当前graph缓存。本轮包含候选域、身份选择与准入等多处历史差异，**不是只改selector的单因素消融**。新结果无法全部归因于兼容规则。四快照bindings来自`g2-readout-diagnostic-20261019-001/plan.json`，正常context按原构建方式重建并核历史SHA，原RGB、相机、marks与匹配base保持。

2对象×2分辨率×6臂×2跨度比例构成48新行，并非原50配置或新独立对象。旧模型、标注成本仍存在，本轮只是没有新增模型/标注。此前collector失败与恢复历史不覆盖。

## 2. 实际运行与成本

freeze、normal、evaluate各一次exit0；全部正常输出形成后才评价。没有重跑第一轮unit/stress/basket-truss，也没有核心参数扫描或正式重试。runner首次Ruff发现import格式/unused问题，修复后两次通过；主代理冻结前修正评价键为`recovery_fraction`及context失败路径，最终AST/JSON、依赖/CLI导入检查通过，原失败输出保留。

| 阶段 | 外层秒 | 内部秒 |
|---|---:|---:|
| freeze | 15.9570255 | 12.7841761 |
| normal | 304.7658908 | 300.2250041 |
| evaluate | 5.0334358 | 0.7946710 |

实际4context构建、4native all-assignment搜索、4cylinder筛选、8finite bundle共98 proposals、8identity、4boundary、48完整reader与48admission。98是finite proposal构建数，内部线性拟合/LOO次数未单独统计。新48的共同/native共96次评分，旧48评分缓存；`pre_admission_graph`每行保存但不另外评分。

| 每快照 | 尝试/全部组合 | 生成假设 | 不同assignment | baseline/cylinder finite |
|---|---:|---:|---:|---:|
| chair01 504 | 241/241 | 22 | 5 | 5/2 |
| chair01 756 | 241/241 | 22 | 5 | 5/2 |
| aframe01 504 | 5120/5120 | 221 | 42 | 42/0 |
| aframe01 756 | 5120/5120 | 221 | 42 | 42/0 |

四快照search_complete，旧baseline/cylinder assignment均被包含、missing=0；这里仍只覆盖原cap8/seed/nearest库存，非全图像对应。新增DA3、RGB标定、图像渲染、标注、depth控制重拟合、物理DeepSeek均0。

## 3. 完整结果与退化

新48行全部complete，0评分错误；准入26 admitted、22 abstained。原共同48行全非空，新22行空。28条共同行的R下降，其中16条父轨原P=1且R>0，触发冻结阻断；容差外误长增加0、guarded-gap增加0。旧12条已有容差外误长在新输出中均降为0，但伴随大面积空输出与恢复损失，不能称整体质量提高。

冻结clean回归阈值只用`1e-12`排浮点误差。16条clean损失分布如下；表中R为百分比：

| 快照/分支 | 行数 | 旧共同R → 新共同R |
|---|---:|---|
| chair504 baseline/boundary，两尺度 | 4 | 100 → 96.129（细）/98.194（粗） |
| chair756粗：base/baseline/boundary/RANSAC | 4 | 100 → 0 |
| aframe504 base/cylinder/TLS/RANSAC，两尺度 | 8 | 33.132（细）/33.736（粗） → 0 |

全部新48共同结果可按相同输出汇总如下。空代表R=0、P=null、端点null；非空行P均100%，所有新共同误长与guarded-gap为0。细/粗分别为0.0025/0.005相机跨度比例。

| 快照 | 分支组 | 行数 | 细R % | 粗R % |
|---|---|---:|---:|---:|
| chair504 | base、baseline、boundary | 6 | 96.129 | 98.194 |
| chair504 | cylinder、TLS、RANSAC | 6 | 100 | 100 |
| chair756 | base、baseline、boundary、RANSAC | 8 | 100 | 空 |
| chair756 | cylinder、TLS | 4 | 100 | 100 |
| aframe504 | 全六臂 | 12 | 空 | 空 |
| aframe756 | 全六臂 | 12 | 58.646 | 空 |

native层：两对象baseline两分辨率均未决，boundary均拒绝；chair cylinder接受，两分辨率×两尺度共4行native R99.225806%、P100%、误长0，长度1.498616647m对1.55m仍短51.383353mm、最大端点36.070032mm。aframe cylinder继续拒绝。TLS/RANSAC沿用父native，不因共同准入变空就把其原生错误几何改写为正确；native/共同完整精确值见JSON。

主代理对已保存几何作了一次零算法/零新评分归因，见`20261030-g2-legacy-attribution-002.md/json`。16条clean损失分为4条admitted和12条abstained：前4条是chair504 baseline/boundary，native未决后共同几何精确退到父base；后12条准入前几何均精确匹配同快照某个旧clean父graph，其中10条与同分支父图相同，2条chair baseline/boundary匹配父base。因此可以定位实际损失环节，不需要重评分或将所有损失归因于兼容selector。

被拒绝的chair756粗四行，RANSAC最大band越界约0.000803px，其余约0.006214px；aframe504上述八行约0.607749/0.749238px。旧P=1只表示25mm评价容差内，不证明严格影像band没有越界。结果暴露零几何容差准入的脆弱性，不能用这几个数值直接放宽阈值。

## 4. 并行新RGB准备

已准备一个断杆家族、clean/neighbor两条件的新生成配置及入口：`g2_rgb_gap_challenge_generation_v1.json`、`blender_g2_rgb_gap_challenge.py`、`prepare_g2_rgb_gap_challenge.py`。一份AST/结构检查0.7225459s和一次Ruff0.4395605s通过。**实际生成/渲染/标定/DA3/标注/GT生成/评分全部0**；10帧、12点、4DA3、48行均为后续计划，不是本轮结果。

条件共享object group/asset/seed，不能算两个独立对象；生成流程仍共享renderer，不是实拍。新当前方法正常推理入口及RGB-only标注尚待完成。[新RGB预声明](2026-10-30-g2-rgb-gap-challenge-protocol.md)已在旧回归评价前形成；本轮阻断后只保留准备，不启动同路线GPU测试，未来换方法需新的测试协议。

## 5. 决策、文件与进度

停止当前完整方案稳定升级。下一轮优先研究由像素/标定不确定度支持的准入与读出选轴，先针对已保存失败冻结新协议，再做旧对象/已见失败回归，随后决定新RGB确认；不能按本轮band越界数值放阈值。保留本轮失败和第一轮局部成功，不凭误长归零掩盖退化，不追加本路线GPU试验。

原run位于`.runtime/experiments/g2-compatible-legacy-regression-20261030-002/`，命令/stdout前缀为`.runtime/work-logs/20261030-g2-legacy-{stage}-002-*`，runner与主日志分别为`20261030-g2-legacy-runner-002.md/json`和`20261030-g2-main-002.md/json`。新RGB准备日志`20261030-g2-rgb-gap-prepare-002.md`只计准备成本。

- plan SHA：`12b6b0fd107907b43ecf9eb700ec43bcf86c7a0caefcbd8bd66d46bbea489d90`。
- config SHA：`738ca1c325bac34e719592942f81f855b725eead732fd0c17353e9aef616a88e`。
- 公共评价7,493,285字节，SHA：`573ca7741274964cff27d44da8ede399b85353851e518b9c0d02d941f01a604e`。

G2约70%；总约55%，尚未验收。工作包75/75/75/50/75，证据0/5完成、5项进行中保持；[第二轮交接](../HANDOFF-2026-10-30-02.md)记录后续入口。无commit/push。
