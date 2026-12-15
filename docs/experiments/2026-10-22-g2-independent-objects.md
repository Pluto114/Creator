# G2：首轮受控合成跨对象测试（2026-10-22）

状态：本轮生成、正常库存、failure-context诊断及evaluate均已结束。48行中24行complete、24行failed，评分错误0；4次新DA3全部返回，basket两个worker整合失败，truss两个完成。**完整库存不等于48行成功；本轮没有新增跨对象补丁净收益证据。G2工作粗估约65%，总进度约55%，G2仍未验收。**

## 固定范围

对象为`basket01`与`truss01`，均为预先固定的新装配拓扑、`controlled_synthetic_test`、test split；共享既有作者、renderer、参考CAD与拍摄配置，非独立实拍或独立人工盲测。独立性来自新对象结构，不来自随机背景：新reference seeds已冻结，但fixture替换会移除旧随机参考纹理。

方法配置为`configs/g2_independent_objects_test_v1.json`。计划2对象×504/756×6臂×两尺度，共48行；四个worker各12行，实际新DA3 LARGE调用4次且全部返回。六臂为`base`、`baseline`、`cylinder_support`、`depth_tls_single_span`、`depth_ransac_single_span`、`baseline_boundary`；reader尺度0.0025/0.005为相机跨度比例。保持稳定boundary-patch-1与既有共同reader，不裁剪、不扫描参数、不自动重试或看结果替换对象。

每对象5张原始640×480 RGB；756是上采样处理，不新增采集细节。相机由RGB参考标记重新标定并由两个分辨率共享，不能使用真实相机。全部对照共享匿名RGB、公开尺寸参考CAD、固定屏幕guide与冻结RGB-only内部成员提示。主方法只能读取允许输入，不读取生成配置或GT。局部域覆盖预先声明的完整目标杆与两端点；全部返回段参与评价，不做评分后裁剪。

## 已完成的数据生成

场景ID：`g2-independent-scenes-v1-20261022`。主代理实际执行`python -B scripts/prepare_g2_independent_pack.py`，exit0，10/10 RGB完成；13,800个独立ray samples、0 surface mismatch。只保留必要mesh、真实相机和render probes于真值包，不生成全图depth/mask/normal数组。数据检查不等于方法恢复成功。

| 数据生成成本 | 秒 |
|---|---:|
| prepare内部总计 | 37.5499788 |
| prepare外层墙钟 | 38.8325754 |
| basket01 Blender子进程（内部总计子项） | 20.2077102 |
| truss01 Blender子进程（内部总计子项） | 6.1068631 |

生成前冻结12份直接源码/config/CAD；未递归审计旧祖先，未改旧生成器。Blender 5.2.2 LTS、OpenCV 4.11.0、NumPy 1.26.4。数据来源为`.runtime/experiments/g2-independent-scenes-v1-20261022/prepared.json`与`.runtime/work-logs/20261022-g2-generate-001-command.json`。

| 数据身份 | SHA-256 |
|---|---|
| 生成config/protocol | `efc822a5cadf735091653dfd7138d70345467ed611b30e873dd8d9eb19de718a` |
| inputs manifest | `a5ff416be703e39a66eb1851d17fe90edcc8298d0daa7e37953a8187ba41003d` |
| truth manifest（仅抄prepared收据） | `2c2253e3904b356d1824b9ae238e53b15992cbe7e56079ab530215891b490832` |
| generation-freeze | `45c09c26b69ec6777dbdb6cd8908a08ab0179a5357861c741cbd6b1d8da8b0ea` |

## 正常阶段状态与实际成本

四个worker均完成DA3 forward；basket01的504/756在`matched_snapshot_and_six_arm_integration`阶段抛出`Complete original foreground chain context required`。stderr的xformers缺Triton提示是非致命提示，不是本次模型失败原因。basket的24行按失败库存保留，不能凭已经落盘的原生几何替代共同轨失败或恢复其他共同臂为成功。

主代理薄诊断指出basket RGB pools为309/205/139/278/335，组合628,210对超过冻结上限500,000；boundary拒绝raw fallback，共同reader亦不可测。本轮不放宽预算、重跑模型或挑选对象。单独的failure-context诊断run为`g2-independent-failure-diagnostic-20261022-001`，4/4 job已diagnosed，额外重建context4次；成功truss的context SHA与原运行匹配。诊断不新增模型、标定、拟合、boundary精修、共同readout或GT评分，也未恢复失败的共同行；不增加原生评分。

| worker | 共同库存 | exit | DA3调用/返回 | 外层墙钟s | worker内部s | load s | infer s | integration s | allocator allocated/reserved MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| basket01-504 | 12失败行 | 1 | 1/1 | 185.598 | 178.601 | 11.580 | 4.964 | — | 4088.8/5504.0 |
| basket01-756 | 12失败行 | 1 | 1/1 | 201.299 | 190.256 | 9.492 | 27.437 | — | 6538.6/9750.0 |
| truss01-504 | 12正常行 | 0 | 1/1 | 167.372 | 157.753 | 9.433 | 5.306 | 86.951 | 4088.8/5504.0 |
| truss01-756 | 12正常行 | 0 | 1/1 | 239.562 | 227.715 | 9.629 | 13.526 | 147.155 | 6538.6/9750.0 |

load/infer取各worker `depth/report.json`；integration取成功worker normal；basket该字段未形成，保留缺失。子项不与外层墙钟重复相加。GPU为RTX4060 Laptop（报告total8187.5MiB）；allocator reserved的9750MiB是进程分配器记录，不能解释为整卡物理峰值。504实际张量为5×378×504，756为5×574×756；单次共享桌面运行不作控制速度比。

normal内部922.7823713s，外层命令926.8598138s（exit1）；freeze外层10.2918127s（exit0）。RGB标定2次：basket优化0.0257660s/整体预处理77.2801806s，truss优化0.0357125s/整体预处理50.1592432s；这些不是额外DA3调用。标注助手实际墙钟145.7167886s，非用户人工工时，详见`data/inputs/g2-independent-rgb-anchors-v1-20261022/annotation-audit.json`。

来源：方法run的`normal.json`、四个`<case>-<res>-capture.json`、各worker `depth/report.json`、`normal.json`或`failure.json`，以及`.runtime/work-logs/20261022-g2-{freeze,normal}-001-command.json`。normal声明`gt_read=false`。

方法protocol SHA `92381f111e93156d51cfaf5164ee156a5ae72799e95c25f22116655e8d7653b7`；plan SHA `490d10f7684bc22e9b79470b2f5a5b8e7b3514bc2681c653cde57c77789d847d`。

## 全部48行评价

每个对象/分辨率均保留六臂×两尺度的12行。R/P单位%，误长/端点单位mm；共同误长为容差外共同预测长度，原生误新增为容差外新增patch长度。`—`保留null：失败无可用分数，空原生段P为null，边界数不匹配的端点亦为null；都不补0。boundary=baseline_boundary，TLS=depth_tls_single_span，RANSAC=depth_ransac_single_span。

共同24complete/24failed，评分错误0，共同空结果0（仅计complete行）。truss原生16行空，其中base4行无新增段，baseline/cylinder_support/boundary共12行rejected；TLS/RANSAC共8行accepted_change。basket24行native_state=error、physical/native_physical均null；诊断看到的原生文件仅属metadata，不替代这些正式失败行。

### basket01 / 504

| # | arm | 尺度 | 共同R/P % | 共同误长/端点 mm | 共同段数/状态 | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源状态 |
|---:|---|---:|---:|---:|---|---:|---:|---|
| 1 | base | 0.0025 | — / — | — / — | —/error | — / — | — / — | —/error |
| 2 | base | 0.005 | — / — | — / — | —/error | — / — | — / — | —/error |
| 3 | baseline | 0.0025 | — / — | — / — | —/error | — / — | — / — | —/error |
| 4 | baseline | 0.005 | — / — | — / — | —/error | — / — | — / — | —/error |
| 5 | cylinder_support | 0.0025 | — / — | — / — | —/error | — / — | — / — | —/error |
| 6 | cylinder_support | 0.005 | — / — | — / — | —/error | — / — | — / — | —/error |
| 7 | TLS | 0.0025 | — / — | — / — | —/error | — / — | — / — | —/error |
| 8 | TLS | 0.005 | — / — | — / — | —/error | — / — | — / — | —/error |
| 9 | RANSAC | 0.0025 | — / — | — / — | —/error | — / — | — / — | —/error |
| 10 | RANSAC | 0.005 | — / — | — / — | —/error | — / — | — / — | —/error |
| 11 | boundary | 0.0025 | — / — | — / — | —/error | — / — | — / — | —/error |
| 12 | boundary | 0.005 | — / — | — / — | —/error | — / — | — / — | —/error |

### basket01 / 756

| # | arm | 尺度 | 共同R/P % | 共同误长/端点 mm | 共同段数/状态 | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源状态 |
|---:|---|---:|---:|---:|---|---:|---:|---|
| 13 | base | 0.0025 | — / — | — / — | —/error | — / — | — / — | —/error |
| 14 | base | 0.005 | — / — | — / — | —/error | — / — | — / — | —/error |
| 15 | baseline | 0.0025 | — / — | — / — | —/error | — / — | — / — | —/error |
| 16 | baseline | 0.005 | — / — | — / — | —/error | — / — | — / — | —/error |
| 17 | cylinder_support | 0.0025 | — / — | — / — | —/error | — / — | — / — | —/error |
| 18 | cylinder_support | 0.005 | — / — | — / — | —/error | — / — | — / — | —/error |
| 19 | TLS | 0.0025 | — / — | — / — | —/error | — / — | — / — | —/error |
| 20 | TLS | 0.005 | — / — | — / — | —/error | — / — | — / — | —/error |
| 21 | RANSAC | 0.0025 | — / — | — / — | —/error | — / — | — / — | —/error |
| 22 | RANSAC | 0.005 | — / — | — / — | —/error | — / — | — / — | —/error |
| 23 | boundary | 0.0025 | — / — | — / — | —/error | — / — | — / — | —/error |
| 24 | boundary | 0.005 | — / — | — / — | —/error | — / — | — / — | —/error |

### truss01 / 504

| # | arm | 尺度 | 共同R/P % | 共同误长/端点 mm | 共同段数/状态 | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源状态 |
|---:|---|---:|---:|---:|---|---:|---:|---|
| 25 | base | 0.0025 | 93.091 / 100.000 | 0.000 / — | 12/complete | 0.000 / — | 0.000 / — | 0/base |
| 26 | base | 0.005 | 96.121 / 100.000 | 0.000 / — | 6/complete | 0.000 / — | 0.000 / — | 0/base |
| 27 | baseline | 0.0025 | 93.091 / 100.000 | 0.000 / — | 12/complete | 0.000 / — | 0.000 / — | 0/rejected |
| 28 | baseline | 0.005 | 96.121 / 100.000 | 0.000 / — | 6/complete | 0.000 / — | 0.000 / — | 0/rejected |
| 29 | cylinder_support | 0.0025 | 93.091 / 100.000 | 0.000 / — | 12/complete | 0.000 / — | 0.000 / — | 0/rejected |
| 30 | cylinder_support | 0.005 | 96.121 / 100.000 | 0.000 / — | 6/complete | 0.000 / — | 0.000 / — | 0/rejected |
| 31 | TLS | 0.0025 | 93.091 / 100.000 | 0.000 / — | 12/complete | 0.000 / 0.000 | 1634.204 / 288.901 | 1/accepted_change |
| 32 | TLS | 0.005 | 96.121 / 100.000 | 0.000 / — | 6/complete | 0.000 / 0.000 | 1634.204 / 288.901 | 1/accepted_change |
| 33 | RANSAC | 0.0025 | 93.091 / 100.000 | 0.000 / — | 12/complete | 1.939 / 2.184 | 804.529 / 1318.142 | 1/accepted_change |
| 34 | RANSAC | 0.005 | 96.121 / 100.000 | 0.000 / — | 6/complete | 1.939 / 2.184 | 804.529 / 1318.142 | 1/accepted_change |
| 35 | boundary | 0.0025 | 93.091 / 100.000 | 0.000 / — | 12/complete | 0.000 / — | 0.000 / — | 0/rejected |
| 36 | boundary | 0.005 | 96.121 / 100.000 | 0.000 / — | 6/complete | 0.000 / — | 0.000 / — | 0/rejected |

### truss01 / 756

| # | arm | 尺度 | 共同R/P % | 共同误长/端点 mm | 共同段数/状态 | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源状态 |
|---:|---|---:|---:|---:|---|---:|---:|---|
| 37 | base | 0.0025 | 100.000 / 100.000 | 0.000 / — | 2/complete | 0.000 / — | 0.000 / — | 0/base |
| 38 | base | 0.005 | 100.000 / 100.000 | 0.000 / 14.958 | 1/complete | 0.000 / — | 0.000 / — | 0/base |
| 39 | baseline | 0.0025 | 100.000 / 100.000 | 0.000 / — | 2/complete | 0.000 / — | 0.000 / — | 0/rejected |
| 40 | baseline | 0.005 | 100.000 / 100.000 | 0.000 / 14.958 | 1/complete | 0.000 / — | 0.000 / — | 0/rejected |
| 41 | cylinder_support | 0.0025 | 100.000 / 100.000 | 0.000 / — | 2/complete | 0.000 / — | 0.000 / — | 0/rejected |
| 42 | cylinder_support | 0.005 | 100.000 / 100.000 | 0.000 / 14.958 | 1/complete | 0.000 / — | 0.000 / — | 0/rejected |
| 43 | TLS | 0.0025 | 100.000 / 100.000 | 0.000 / — | 2/complete | 0.000 / 0.000 | 1632.303 / 256.000 | 1/accepted_change |
| 44 | TLS | 0.005 | 100.000 / 100.000 | 0.000 / 14.958 | 1/complete | 0.000 / 0.000 | 1632.303 / 256.000 | 1/accepted_change |
| 45 | RANSAC | 0.0025 | 100.000 / 100.000 | 0.000 / — | 2/complete | 100.000 / 100.000 | 0.000 / 19.885 | 1/accepted_change |
| 46 | RANSAC | 0.005 | 100.000 / 100.000 | 0.000 / 14.920 | 1/complete | 100.000 / 100.000 | 0.000 / 19.885 | 1/accepted_change |
| 47 | boundary | 0.0025 | 100.000 / 100.000 | 0.000 / — | 2/complete | 0.000 / — | 0.000 / — | 0/rejected |
| 48 | boundary | 0.005 | 100.000 / 100.000 | 0.000 / 14.958 | 1/complete | 0.000 / — | 0.000 / — | 0/rejected |

## 失败诊断与实际结论

独立于评分的failure-context诊断保留冻结配置，basket五视图候选池309/205/139/278/335形成628,210对，超过原上限500,000；truss为164/95/49/160/310，共222,631对，未超限，其两个分辨率context身份与成功运行一致。basket的boundary在缺完整原前景链context时拒绝raw fallback，共同reader同样不可测，因此24行保留失败。诊断没有把现存native文件补评分或宣称其他共同臂获救。

主代理判定：本轮boundary相对强基底没有新增跨对象净收益证据。basket不可评分；truss的baseline、cylinder_support与boundary原生均rejected、0段，boundary共同结果与base完全一致。truss504两尺度R为93.091%/96.121%、P均100%；756两尺度R/P100/100，但细尺度仍2段、端点null，粗尺度1段、最大端点14.958mm。不能把强base本身的覆盖率当成补丁收益。

强对照正负结果同时保留：truss RANSAC756原生R/P100/100、端点19.885mm、误新增0；RANSAC504原生仅R1.939/P2.184、端点1318.142mm、误新增804.529mm。TLS两分辨率原生均R0/P0，504/756误新增1634.204/1632.303mm、端点288.901/256.000mm。共同reader仍可选择基底支持，所以原生对照的失败不能从共同R/P看起来良好而略去，也不据一组原生RANSAC结果宣布普遍胜出。

## 评价、诊断与证据副本

evaluate内部0.1885995s、外层3.5278872s，exit0；failure-context诊断内部37.1088389s、外层41.6303268s，exit0。诊断的4次context重建为新增CPU工作，原4次DA3成本仍归主run，不重复计入；新模型/拟合/readout/GT调用均0。生成、标注、标定、normal与worker成本见前表。

方法运行根目录为`.runtime/experiments/g2-independent-objects-20261022-001/`，诊断根目录为`.runtime/experiments/g2-independent-failure-diagnostic-20261022-001/`。命令收据位于`.runtime/work-logs/20261022-g2-{evaluate,failure-diagnostic}-001-command.json`。完整源/输入身份见冻结plan与manifest；本次normal形成全部成功或失败记录后才evaluate，normal的`gt_read=false`与evaluation的`evaluation_gt_read=true`分阶段保留。

| 原始文件与精确公共副本 | SHA-256 |
|---|---|
| evaluation：[公共结果](results/2026-10-22-g2-independent-objects.json)，1,573,682字节 | `298d1f00eca9ad8f0f60210baa27b91d744f814903fbc30e8d53b18f999d0d7b` |
| diagnostic：[公共诊断](results/2026-10-22-g2-independent-failure-diagnostic.json)，217,359字节 | `7d4662b8521bd6dc5f71a05110be5320d3cfa7e0a0df202c0cd3855836ef3bdb` |
| normal | `3aed5b214d9e27525477990c9d4edfa511e57b3147308ce1397ae4eeb9223536` |
| diagnostic plan | `d3656188583e3700e01bc156e0f44c01e0b572ce5bf5ae3e24b61f75296fd833` |

两个公共JSON均原字节复制，未改行、字段、null或精度。表格仅转换百分比/mm并四舍五入，不重算几何评分。

## 阶段状态与下一轮

工作粗估更新为**G2约65%、总进度约55%**，不是成功率、Gate验收或时间保证。五工作包粗档为协议75/强基线75/消融50/独立对象50/读取失败成本75；五项证据均进行中、完成0/5。该负结果批次补齐了实际跨对象测试及失败成本证据，不能据此宣称G2通过。

下一轮由主代理冻结候选搜索预算单因素开发；basket/truss本轮已见，后续开发或复测不得继续称独立盲测。保留强基底下零补丁收益结论，独立实拍、外部对象/操作者证据及完整阶段验收仍未完成。

主代理负责最终研究判定与进度；本报告助手直接汇总已完成normal/evaluation/diagnostic、成本收据并精确复制JSON，未重新读原始GT、评分、跑模型或改冻结输入。三个Codex内部助手与物理DeepSeek分开记录，物理DeepSeek本轮0调用。动作日志：`.runtime/work-logs/20261022-g2-independent-report-{prep,normal,results}-001.md/json`。
