# G2 固定轴actual点球支持：两条真实反例结果

2026-11-01第三轮，run `g2-actual-ball-support-counterexamples-20261101-003`。**固定1voxel欧氏球政策未通过反例门，已停止；没有执行96/50配置。** chair完整恢复保持，Aframe误长减少但未清零。结论仅限本轮政策，不泛化为所有空间支持方法无效。G2约70%、总约55%，未验收。

## 1. 改动与固定范围

按[预声明协议](2026-11-01-g2-actual-ball-support-protocol.md)，`actual_ball_support_clip.py`/`actual-ball-support-1`将原1voxel轴向支持数值改成actual点欧氏球与固定selected轴的解析交集，取union后与父segment及原观测extent相交。仅保留父段子域，不重拟合、重选轴、桥接或改q。1voxel是新政策，不是已验证物理半径或置信区间。

父图来自第一轮quantized normal，固定chair01和aframe01的756/base/0.005两条；不串联第二轮失败clip。两份原selected actual点集count/SHA精确绑定：chair2061点、Aframe607点。2新＋2缓存quantized＋2缓存strict，共6条已见开发记录，不是完整回归或独立确认。正常两图先形成再评价，GT不进支持判断。

## 2. 实际执行

8合同首次全部通过，内部0.061s/外0.6713369s；core/test/runner Ruff均一次通过，核心无补改。freeze/normal/evaluate各一次exit0，0执行/评分错误，外层2.193633/1.6317144/1.7512119s。正式2clip、2新共同评分、2native评分缓存；chair几何仅浮点变化也按未精确相同重新评分。正式context恢复/拟合/reader/search/finite/model/calibration/annotation/图像提取/物理DeepSeek均0。

正式0fit不代表整轮0fit：前置诊断2context恢复、2support vote、3chain mask、1已知assignment grouping、1历史seed expansion/TLS，内部24.0908763s/外25.5868846s；unit另调用1次旧actual_axis/TLS。两处不改变正式固定selected轴，不读GT或新评分。分项执行耗时不是整轮研发耗时。

## 3. 真实结果

共同读出沿用25mm曲线容差、2mm采样和25mm gap guard，无对齐。以下为quantized父图→本轮，R/P均为百分比。

| 条件 | R | P | 容差外误长mm | 段数 | 总长m |
|---|---:|---:|---:|---:|---:|
| chair756/base/0.005 | 100→100 | 100→100 | 0→0 | 1→1 | 1.538546735→1.538546735 |
| Aframe756/base/0.005 | 53.688029→53.688029 | 79.380936→80.614106 | 224.335986→203.911916 | 3→4 | 1.088002776→1.051857161 |

chair端点误差17.716mm保持，裁减4.44e-16m仅roundoff。Aframe总裁减36.145615mm，误长减少20.424071mm，仍203.911916mm；端点为null，边界数不匹配。两条native均沿用原空输出，R0/Pnull，不把共同恢复归为native收益。strict两条原为空；本轮相对strict新增误长1条、gap增量0、clean召回损失0。chair保持门通过，Aframe“误长归零且不损召回”门失败，`counterexample_gate_passed=False`。

球内点数chair1776/2061、Aframe508/607。前置诊断Aframe两外段13/17个点均在1voxel内，结合本轮残余误长说明**错误输出也有近轴实际点支撑，不能仅靠本项距离约束区分**；没有新增证据确认这些点属于哪个物体。局部改善保留，不通过调半径把失败改写为成功。

## 4. 产物与下一步

[完整评价精确副本](results/2026-11-01-g2-actual-ball-support.json)：695,928字节，SHA `ed55a9edbdaca10c45c2597eb28e7f19ac195612c0cafb18f6153360556851c6`。plan SHA `f6ba085cdafd503998777685c94a88bdb140b4121bc478e40d0793dba496ad26`；core SHA `f66af2d25084ee9c60b8e1d67b5762b6b3722f5539db3d9ccc9c48ccb2cdd3a1`。原run的plan保留两份点集身份、source snapshot和全部正常/评价记录。

主五项日志`.runtime/work-logs/20261101-g2-main-003.md/json`；runner日志`20261101-g2-actual-ball-runner-003.md/json`；诊断前缀`20261101-g2-actual-support-diagnostic-003`，unit/core/test Ruff日志同目录。报告仅汇总既有记录与精确复制，不重评分。

停止固定1voxel球支持单独修复路线，不扫r/q、不扩大96/50或追加GPU；下一轮应围绕实际支持归属与目标身份形成可区分的证据和新协议，不能先把近轴点当目标真值。新RGB仍准备状态，独立实拍/外部证据、同版本完整回归与boundary独有收益未闭合。进度70/55、工作包75/75/75/50/75、证据0/5完成保持，无commit/push。
