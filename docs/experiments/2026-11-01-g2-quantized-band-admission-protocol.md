# G2 原测量量化相容性准入：开发协议

日期：2026-11-01。run `g2-quantized-band-admission-dev-20261101-001`；配置`configs/g2_quantized_band_admission_dev_v1.json`，入口`scripts/run_g2_quantized_band_admission.py`。本协议在正式结果前写入，不预记通过。

本轮只改变输出准入：固定既有reader已选择的实际轴与完整几何，检查原detector声明的半像素量化范围，能否恢复10/30被严格band准入清空的输出，同时保留历史basket误轴拒绝。相对strict出现任一新增容差外误长/guarded-gap，或没有召回增益，则停止本路线稳定升级；全库存保留，不扫容差或按分数换band/axis。

## 1. 规则、来源与限制

新模块`experiments/src/creator_eval/rgb_quantized_band_admission.py`，VERSION `quantized-band-admission-1`。原`rod_observations.py`给原始pair声明`quantization_half_width_px=0.5`。本轮采用这一既有detector量化模型作为相容性容忍；**它不是总像素误差、标定不确定度置信区间或物理轮廓/目标身份保证**。calibration padding固定为0，不由已见的0.0008/0.0062/0.61/0.75px残差调参。

仍先按原`foreground_bands`选窄的、包围原mark的band，再精确匹配该view、原整数row及left/right到原raw candidate，读取其q。左右边各扩展q，即`[left-q,right+q]`；不先扩band再挑更容易通过的pair。相同边界对应多个candidate时全部匹配来源必须支持冻结q；q缺失、非法或不为0.5时报错，不回退到默认值。narrow pair仍仅为photometric evidence，不因此声称轮廓宽度已解析。

每个band保留原strict残差、未扩展状态和raw来源，另记量化相容状态。投影不可确定继续拒绝；仍要求原selected actual轴与输出共线。实际轴、candidate编号、native几何、有限端点/分量及reader输出原坐标不变；只允许原完整输出通过或置空，不重选轴、不拟合、不补段、不把marks当三维对应。允许通过不证明有限段覆盖所有marks或目标身份。

## 2. 固定库存与对照

| family | 新准入前正常图 | strict缓存对照 | 新/旧行数 |
|---|---|---|---:|
| legacy | `g2-compatible-legacy-regression-20261030-002/normal.json`各行`pre_admission_graph` | 同行`graph` | 48/48 |
| guard | `g2-mark-admission-dev-20261027-001/normal.json`的`cached_parent`轨 | 同run `mark_admission`轨 | 48/48 |
| 合计 | 各family同一原轴/图，只换准入 | 96条已保存strict结果 | 96/96 |

legacy覆盖chair/aframe各504/756快照；guard覆盖历史basket/truss各504/756快照。每family均2对象×2分辨率×6臂×2尺度，完整保留192条新旧记录；两尺度0.0025/0.005为相机跨度比例。此96新矩阵不是原50配置，也不新增独立对象。

guard源是10/27所用的历史safe-pruned旧native/readout，不是最新basket/truss整体方法。它用于已知误轴的负例保护，不能据此宣称最新四对象完整方法回归。两个family内各自只改admission，不能跨family把不同native历史拼成同一最新系统。

legacy四context取10/30各快照保存文件及raw/rods绑定；guard四context取10/27 plan指向的10/24safe-pruned context。正式计划8次projection/context恢复、96次新admission；无reader、context搜索、association、finite、cylinder、boundary重算、模型、标定或标注。旧几何/score有历史成本，不计本轮为零成本独立实验。

## 3. 执行、评价与停止

先完成与本次规则直接相关的少量契约测试，再冻结新config/source、正常输入和缓存身份；新目录不覆盖历史产物。一次normal形成全部96新行与明确失败记录，完成前不读取GT/旧评价选候选。随后evaluate读取旧严格准入评价作对照，只对共同几何发生变化的新行评分；未变共同几何、全部native分数及旧strict分数均缓存。不可将缓存评分算作本轮新调用。

评价沿用25mm曲线容差、2mm采样、25mm gap endpoint guard、原世界米制坐标且无对齐。报告成对召回/精度、容差外误长、guarded-gap、端点与空输出；null、失败和无新增native保持原语义。相对strict的恢复不能冲销任一新增错误几何；没有召回增益也不追加长检查挽救路线。执行/评分错误、strict clean召回回退同样阻止局部候选通过。停止条件由冻结runner完整评价判定，不在完成后更改。

局部量化路线与完整系统状态分开：`quantization_route_failed`判断本轮相对strict是否有益且未新增上述失败；`stable_promotion_blocked`还保留旧整体回归中尚未恢复的clean损失。legacy原clean参照10/18父评价，直接复用10/30评价`cached_controls`中的历史值，不重评分。局部增益不能被写成整套稳定升级通过。

这批是已见受控合成开发对照，非盲测、实拍、独立确认或新RGB生成。只检验保存实际轴的量化相容性；未解决的identity歧义、>0.5px偏差、模型/标定误差和新RGB可达范围继续保留。10/30的新断杆RGB方案仍只是准备，本轮不预记执行。

## 4. 日志与进度

保存五项日志：改了什么、实际跑了什么、对照来源、关键正负结果、下一步。实测调用、耗时、检查失败与缓存来源分列；不重跑旧整批或全仓库检查。物理DeepSeek仅`D:/deepseek/collaboration`一个，本轮不调用；Codex内部助手工作不归给DeepSeek。

G2约70%、总约55%，尚未验收；工作包75/75/75/50/75、证据0/5完成与5项进行中保持，不因已有条件重测或文档数量涨进度。

实际执行状态：已完成三阶段各一次，6条相对strict新增误长触发预声明停止条件；规则未按结果修改，详见[结果报告](2026-11-01-g2-quantized-band-admission.md)。
