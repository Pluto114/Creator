# G2 标记视图有限段支持裁剪：开发协议

日期：2026-11-01，第二轮。run `g2-marked-finite-clip-dev-20261101-002`；入口`scripts/run_g2_marked_finite_clip.py`，配置`configs/g2_marked_finite_clip_dev_v1.json`。核心`experiments/src/creator_eval/rgb_marked_finite_clip.py`，VERSION `marked-quantized-finite-clip-1`，API `clip_graph`。本协议在正式批次结果前固定，实际source/config身份以冻结plan为准。

## 1. 问题与单一改动

正常诊断已确认选中轴与有限输出共轴，本轮不按“输出用错轴”修补。只检验：已有最终有限段在原marked views的投影各处均要求原raw正观测支持，能否切除上一轮量化准入放行的错误部分，同时保留正确恢复。方法输入是上一轮quantized正常图；不读取GT、旧分数、生成目标或本批评价来裁段。

每个原marked view中，每条投影row须有原raw candidate按既有q=0.5支持。按精确projective cells划分原segment并取所有marked views同时支持的子域；unknown/outside没有正支持。保留原支持子段的交集，不用min/max包络、不桥接缺口、不添加新段域、不refit或重选轴，原native不变。最小片段只用原`1e-10m`数值floor，不把4voxel轴资格门槛应用到已有短段的裁剪。

候选支持取每行raw candidates的union，只表示possible photometric support，不证明这些pair属于同一物理杆或跨view对应。q仅为原detector量化声明，不是总像素/标定置信区间；不扫q、加calibration padding或按GT改row/band。只使用原marked views，不声称检查所有视角或解决目标身份。

## 2. 固定正常输入与三组对照

源为`g2-quantized-band-admission-dev-20261101-001/normal.json`全部96个新graph，包含其空输出；原raw frames、相机、marks与context绑定保持。新处理无法从父空图恢复新几何。

| 组 | 行数 | 本轮操作 |
|---|---:|---|
| marked finite clip | 96 | 对全部父quantized图执行固定裁剪 |
| cached quantized | 96 | 缓存上一轮完整图与评价 |
| cached strict | 96 | 缓存上一轮所配严格准入完整对照 |
| 合计 | 288 | 不删失败、未决或空行 |

每组的legacy48来自10/30 chair/aframe完整回归，guard48来自10/27历史basket/truss safe-pruned旧native路径。**单因素比较是quantized图与其clip结果；strict是额外保护对照，不能把相对strict的差异称作仅改裁剪。** guard继续只代表历史负例保护，不升级为最新basket/truss完整方法回归或独立对象证据；96矩阵不等原50配置。

正式计划8次projection/context恢复，96次clip，无admission重算、完整reader、context/association搜索、native/finite拟合、cylinder/boundary重算、模型、标定或新标注。输出新增独立`finite_support_clip`收据，原`axis_admission`记录保持；核验每个新输出段均为某原段的内缩子域。实际调用与耗时由收据报告；只读诊断与unit分开记账，不混进正式零拟合成本。

## 3. 执行与停止条件

先执行约8个与本次改动相关的合同测试，再冻结新config、source、直接输入与缓存身份。freeze→normal→evaluate各一次，全部96个新正常结果或明确失败记录形成后才评价。仅共同几何变化时新评分，未变共同与所有native/历史对照复用既有评分，不额外重算未改controls。

评价仍为25mm曲线容差、2mm采样、25mm gap endpoint guard、原世界米制坐标且无对齐。预声明停止条件：执行/评分错误；相对strict新增容差外误长、guarded-gap或clean召回下降；相对quantized clean召回下降；或没有相对strict召回增益。完整批次跑完后判定，不逐行择优；发生失败保留，不调整容差、最短片段、marks、候选union或案例来挽救。clean及数值roundoff按冻结runner定义，不另设物理门槛。

特别报告Aframe756粗六个相关分支的旧误长是否清零、chair756粗四行正确恢复是否保留；这是已见开发问题，不是独立确认。六个相关分支不能算六个独立对象。空输出的P/null、端点数不匹配及切碎/丢失长度必须保留，不能只看误长下降。

## 4. 范围与记录

不预写新结果或稳定升级。即使本批通过，仍只证明固定已见范围内的改善，不证明身份、标定置信界、全视角支持或所有细小缺口安全。10/30新断杆RGB仍只是准备，本轮不预记GPU/渲染执行；整体G2旧范围、独立对象与实拍/外部证据仍需闭合。

保存五项日志：改了什么、实际跑了什么、对照来源、关键正负结果、下一步。冻结历史成功/失败不覆盖，物理DeepSeek仅`D:/deepseek/collaboration`一个，本轮调用0。进度G2约70%、总约55%，未验收；不凭文档、合同数或已见行数增加进度。

执行记录：固定三阶段各一次，normal退出1并保留两条error；完整库存评价显示大量clean召回下降且Aframe误长未清零，触发上述停止条件。未按结果修改规则，详见[结果报告](2026-11-01-g2-marked-finite-clip.md)。
