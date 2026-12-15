# G2 五视图选择与连续长度诊断 / 2026-11-09

接续 [上一轮三因素报告](G2-EVIDENCE-FINITE-2026-11-09.md)。本轮完成两个新实验组的 **480 条正常输出**，与已封存的 **960 条历史记录**组成 1,440 条对照目录。正常执行、旧采样评分、新连续计量均无错误；所有 native 几何及两套评分保持原值。五个实验组的旧保留门仍全部为 false，不替换稳定算法、不签署 G2 GO。

主要进展是验证裁剪的连续误检长度单调性，并明确五视图保护的收益边界。有限区间组在连续计量下无召回损失、无误检长度增加，20 条误检长度减少、28 条间隙误检减少；其分段和端点问题仍存在。五视图选择对 86 对候选全部保留旧输出，没有新选择收益。

## 实现与冻结范围

- [五视图候选选择](../experiments/src/creator_eval/multiview_candidate_selection.py)：从原保存 assignment 与 raw measurement row 提取所有关联解释一致的单一量化带；五个原视图都须有共识证据，候选在每个视图的矛盾行数、最大中心残差、等行权 RMS 均不恶化，至少一个非锚定视图改善，同时满足原 raw 排序和有限形状保护。证据不足则精确保留旧图。没有新增经验阈值、case 名称规则或新拟合。这些视图已参与原候选生成，不是独立留出。
- [连续线段计量](../experiments/src/creator_eval/continuous_segment_metrics.py)：求有限目标段的端帽/柱体距离约束在源段参数上的覆盖区间，取并集与补集并按长度积分。直接累加未覆盖长度，避免从离散点精度反推长度；同时记录双向覆盖、完整 gap 与 guarded gap。物理距离和 gap guard 仍为 25 mm，旧采样评分/门槛完全不动。
- [保存输入恢复](../scripts/g2_saved_evidence_inputs.py) 与 [完整内容指纹](../experiments/src/creator_eval/evidence_fingerprint.py)：逐次绑定真实内容；点数组仅核文件 SHA、NPY header 和先前语义收据，不加载坐标。旧 JSON 上下文摘要按完整内容指纹复用，不能只凭对象地址或 association 标签复用。
- [有限处理适配器](../experiments/src/creator_eval/finite_evidence_replay.py) 使用上一轮未改的区间见证核心，重新绑定源段与上下文；没有新拟合。执行/评价入口为 [runner](../scripts/run_g2_multiview_continuous.py)、[evaluator](../scripts/evaluate_g2_multiview_continuous.py)。

Run：`.runtime/experiments/g2-multiview-continuous-dev-20261109-001`；335 份源码快照、237 份直接输入。完整方案见 [冻结协议](experiments/2026-11-09-g2-multiview-continuous-protocol.md)。两个原始 run 固定 repeat 0，历史 factorial run 引用完整 720 条；不存在把重复运行或引用行算作新数据的情况。

## 完整结果

每个实验组 240 条，包含 parent/strategy 两轨、504/756 两分辨率、五案例、六 arms、两尺度。下表全部相对同槽原始输出；连续列是诊断，不能替代旧验收列。

| 实验组 | 旧采样：召回增 / clean 召回损失 / 误检增 | 连续：召回增 / clean 召回损失 / 误检增 | 连续：误检减少 / gap 减少 | 旧保留门 |
| --- | ---: | ---: | ---: | --- |
| selection_only（历史） | 22 / 12 / 0 | 22 / 12 / 0 | 20 / 12 | false |
| finite_only（历史） | 0 / 0 / 8 | 0 / 0 / 0 | 20 / 28 | false |
| combined（历史） | 22 / 12 / 0 | 22 / 12 / 0 | 24 / 28 | false |
| multiview_selection（新增） | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 | false：无收益 |
| multiview_combined（新增） | 0 / 0 / 8 | 0 / 0 / 0 | 20 / 28 | false |

新 selector 的 240 条中，154 条复用不适用选择的旧路径，86 条评估候选后保留旧路径，0 条切换。源码输入冒烟确认 78/86 对拥有五视图共识；756 A-frame 的 24 对均有五视图证据，但 view01/view04 残差冲突，不能用旧两视图改善推出全视图改善。新选择输出与原始输出完全一致，新 combined 因而与 finite_only 的几何和质量一致。旧 selection/combined 的 A-frame 12 条召回退化仍保留在报告中。

三组有限变换共 720 对，在 epsilon=1e-12 下连续误检长度、guarded gap 误检和召回覆盖都非增。裁剪的召回非增是几何性质，不是召回改善；相对原始的 finite_only 召回损失为 0。720 对里旧采样显示 22 条裁剪后误检长度微增（8+6+8），连续计量全部非增。原先 finite_only 的 8 条中，细尺度连续变化仅 `2.78e-17 m` 数值舍入，粗尺度实际减少约 `0.423228 mm`；旧采样增加 `0.010886 mm` / `0.006987 mm` 的历史结果未被改写。22 条包含同几何跨 arms/轨道/组的重复，不能当成 22 个独立对象。

有限结构仍是明确阻断。finite_only 和新 combined 各有 **96 条段数改变、44 条可配对端点误差增加、8 条端点误差减少、132 条端点比较不可用**。其中 unavailable 不是通过。新 combined 共 216 条几何改变；新 selection 为 0。连续 R/P 保护不能掩盖分裂与端点代价。

## 实际执行与验证

prepare / normal / evaluate 均各执行一次，wall 分别 `8.970108 / 923.446806 / 121.273186 s`。正常计时字段在总结果写盘/目录构建前结束（830.633892 s），不能替代完整 wall。两个新增组实际有 880 个适用 common/native 旧采样槽位，169 次新几何评分、711 次完全相同几何复用；历史 960 条采样评分引用原封存值，0 次重算。连续计量覆盖全部 2,640 个适用槽位，197 次独立几何计算、2,443 次精确复用；base-native 不适用项不算成功。

80 次不同输入变换、160 次同输入复用；25 次不同候选选择、80 次有限处理。新 RGB、DA3、native、reader、关联搜索、拟合均为 0。输入恢复有 224 次首次/224 次末次文件 SHA 校验，点数组加载 0，旧上下文 JSON 摘要新计算 9 次；helper 的 432 次全内容指纹共 264.721329 s。该计数不包含其他模块自己调用的指纹，不能当作全程序 profiler。

46 项最终实现/合同测试（选择11、输入8、连续18、执行/评价9）以及独立区间检查器4项反例已验证。保留真实失败历史：输入测试两次夹具绑定错误已修正；连续计量的近乎平行穿越反例先失败，修复根公式后通过；guard 裁剪后浮点坍缩反例先失败，增加有效段校验后通过。所有修正发生在 freeze 前；最终 runner/evaluator/adapter 与合同测试哈希一致。Ruff 通过。

先于 GT 读取的 [几何核查](../.runtime/diagnostics/g2-multiview-continuous-root-20261109-001/normal-geometry-review.json) 验证了 240 条选择来源和 720 条子集关系。评价后的 [独立算术复算](../.runtime/experiments/g2-multiview-continuous-dev-20261109-001/independent-review.json) 通过 59,715 项检查，用时 65.254567 s，完整比较矩阵和摘要精确一致。另有 [独立区间检查](../.runtime/diagnostics/g2-continuous-interval-review-20261109-001/review.json)，使用单独 stdlib 距离实现，覆盖 197 份缓存评分、8,865 个内点谓词/13,704 次有限段距离计算；每个区间取四分位、中点、四分之三点，数值审计容差固定 1e-10 m，不是全实数区间证明，也不改变物理门槛。0 失败，最大积分差 0、长度分区残差 `2.22e-16 m`。独立 720 对裁剪复核还明确记录 binary64 下误检差的最大微正值 `4.44e-16 m`、召回差的最大微正值 `2.22e-16`；结论是冻结容差内非增，不宣称浮点逐位严格单调。

DeepSeek 完成专用只读源码任务 `g2-continuous-metric-review-20261109-001`，根代理做了 19 项独立文件/范围核查。其没有运行测试、模型或真实数据。建议中的“小系数直接视零”、合并微小正 gap 等未采用；近乎平行反例帮助发现并修复了数值缺陷。工作日志保留模型建议与实际执行的区别。

## 开销与下一步

本轮 aggregate normal 为 719,209,406 bytes，上一轮 720 条 normal 为 91,265,430 bytes。[独立吞吐诊断](../.runtime/diagnostics/g2-multiview-throughput-20261109-001/receipt-size-diagnosis.json) 只读十个 case 分片各一次：选择收据的嵌入字节为 671,481,392（总 normal 的 93.36%），其中共识证据 321,833,812、双候选审计 341,685,016 bytes；原 validation 约 6.54 MB，并非主要来源。480 份选择收据仅有 27 份完整不同内容；按独立缩进序列化计，493,359,472 bytes 中 423,162,508 bytes（85.77%）是重复值，和嵌入字节口径不同。case 加 aggregate 共存储 1,438,349,008 bytes。它们是容量核算，不是控制变量运行提速。

输入恢复避免坐标加载，但不能据此宣称端到端加速。完整内容指纹与重复收据序列化均须优化。下一版可将不可变共识/候选/区间证据按内容 SHA 单独保存并由槽位引用，保留输入绑定、错误槽位、文件完整性和输出可追溯性；必须使用新源/新 run，不能删减本轮冻结证据。

下一轮先把有限段数和端点退化定位到同链区间结构，并研究能满足多视图证据的新候选生成/身份判别；不按已见 A-frame/r01 评分调回退阈值。连续诊断可继续用于识别采样误差，但任何新验收政策应另行预注册，历史失败不回写。独立未见/实拍数据仍未提供；504 同机重复与 504/756 同版本回归已完成，不重复列作待办。最新全流程 G3、新环境交付与正式 G2 签署仍待完成。

[下一轮交接](HANDOFF-2026-11-09-06.md) · [进度](PROGRESS-2026-11-09-06.md) · [主五键日志](../.runtime/work-logs/20261109-g2-multiview-continuous-main-001.json) · [最终闭合](../.runtime/diagnostics/g2-multiview-continuous-root-20261109-001/final-closure.json)
