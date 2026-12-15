# G2 标记视图有限段裁剪：2026-11-01 第二轮结果

**停止此裁剪路线：它降低了大量已有正确输出的召回，没有清除Aframe误长，并出现2条数值端点核验错误。** 不修报错后重跑来掩盖方法退化，不放宽q或补洞挽救。

run `g2-marked-finite-clip-dev-20261101-002`。[预声明协议](2026-11-01-g2-marked-finite-clip-protocol.md)与[完整评价](results/2026-11-01-g2-marked-finite-clip.json)保留288条新旧记录，公共JSON为精确副本。

## 1. 改了什么

先对两条缓存正常记录做几何算术诊断，确认有限输出与selected actual轴数值共轴；没有GT、拟合或评分，不证明物理正确。新`marked-quantized-finite-clip-1`保持该轴，只取原segment中在所有原marked views各投影row均有raw candidate q=0.5支持的子域。使用精确projective cells，不拼envelope、不桥接、不refit/重选轴；仅原1e-10m数值floor，不用4voxel删除已有短段。

每行候选union只是possible photometric support，非同杆归属或标定置信界。新`finite_support_clip`收据独立保存，旧axis_admission与native保持。此单因素对照是父quantized图与clip结果；strict是额外保护对照。

## 2. 实际运行与成本

输入上一轮96个quantized正常图（含空）；另缓存96 quantized与96 strict，合计288。legacy/guard来源不变，guard仍为10/27历史basket/truss旧native保护，不是最新全方法或独立测试。正常96条全部保存后才评价。

| 阶段 | exit | 外层秒 | 内部秒 |
|---|---:|---:|---:|
| freeze | 0 | 2.5400144 | 1.3494036 |
| normal | **1** | 7.3962628 | 5.4361541 |
| evaluate | 0 | 2.9103275 | 0.5556076 |

各阶段仅一次，无正式重试。实际8context恢复、96clip；94条正常完成、2条显式error。共同评分入口调用60次：58条成功裁剪结果、2条错误不可用记录；36个parent-empty共同结果与全部96 native分数缓存。0评分器错误不代表0执行错误，两条失败physical=null，未补R0或成功分数。

正式批次新admission、reader、搜索、finite/native拟合、模型、标定、标注、图像提取和物理DeepSeek均0。8个analytic合同首次全通过，内部0.052s/外层0.6100273s，test Ruff一次通过0.177924s；core/runner Ruff各一次通过，AST/JSON/import及依赖库存检查通过，无core修改或补跑。合同未覆盖这次真实缓存中的端点数值问题及质量退化。前置两记录诊断内部0.062448s/外层0.2347174s，另计；这些不是研发轮总耗时。

## 3. 正负结果与执行失败

58 clipped、36 parent_empty、2 error。相对strict的clean保护失败44条＝42条已评分召回下降＋2条结果不可用；相对quantized为48条＝46条已评分下降＋同2条不可用。相对strict仍有10条召回增益，但6条新增误长保持，gap增量0，`finite_clip_route_failed=true`。

| 重点输出（756粗） | 行数 | quantized R/P % → 新R/P % | 段数 | 每行误长 |
|---|---:|---|---|---:|
| chair base/baseline/boundary/RANSAC | 4 | 100/100 → 99.354839/100 | 1→1 | 0→0 |
| aframe全六臂、同一相关图 | 6 | 53.688029/79.380936 → 52.478839/78.061534 | 3→6 | 224.335986mm保持，仅roundoff差 |

chair四行的100%完整恢复保留数为0/4，**仍有约99.35%召回，不是恢复归零**。每行长度约1.53855m裁至1.50019m（RANSAC约1.50010m），端点误差约35.7mm。Aframe长度1.088002776m变1.022569169m、更加碎裂，误长未下降；端点仍因边界数不匹配为null。六行非六个独立对象，也未定位错误几何对应哪个物体或具体端点原因。

| 不可用行 | 错误 |
|---|---|
| guard/truss01/504/RANSAC/0.005 | `OverflowError('marked_finite_emitted_endpoint_unresolved')` |
| guard/truss01/756/RANSAC/0.0025 | 同上 |

数值执行错误与大量已评分召回损失是两类问题；即使日后修复端点核验，也不能据此抹去本轮方法退化。

## 4. 决策与下一步

按预声明停止所有marked views逐行AND裁剪路线升级，保留成功、错误和缓存对照。不继续放宽像素阈值或补洞；下一步转向实际点云选轴与支持归属的诊断/约束，机制尚未定位，须另起协议与版本。新RGB/GPU实验未启动；独立实拍、外部证据和最终完整范围未闭合。

G2约70%、总约55%，未验收；工作包75/75/75/50/75、证据0/5完成与5项进行中保持。无commit/push。

## 5. 文件身份

原run`.runtime/experiments/g2-marked-finite-clip-dev-20261101-002/`；命令前缀`20261101-g2-marked-clip-{stage}-002-*`。主五项日志`20261101-g2-main-002.md/json`、runner `20261101-g2-marked-clip-runner-002.md/json`、诊断`20261101-g2-axis-finite-diagnostic-002.*`及unit/Ruff收据均在`.runtime/work-logs/`。[最新交接](../HANDOFF-2026-11-01-02.md)记录下一步。

- plan SHA `fb20511c00f02eec9f48a453ff84f23d15a09256d0c9fef0798a800e92c6524d`。
- config SHA `e0cd169dff3254c5f1eb2cb5ada73be6ea0fbb3cdb2a41f4ce301d1412ab55dd`。
- core SHA `c60bdab9ef96d63cffc9fef815be20b3255a45bdff5e842e26b3a89ebb3ed201`。
- 公共评价27,804,360字节，SHA `d724f888b1d7b3ccf7b15f157518f1d98918f08a1acf1063a36df6814cccd4c7`。
