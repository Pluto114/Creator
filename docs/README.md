# 文档索引

**当前入口（2026-11-11）：** 项目已进入 G3 收尾，G1 与限定合成 G2 的结论以[研究索引](RESEARCH-INDEX.md)为准。使用本地 0.4.0 请看[隔离试用](USER-TRIAL-0.4.0.md)、[完整复现](REPRODUCE.md)与[工作台报告](G3-WORKBENCH-2026-11-11.md)；接续工作读[最新交接](HANDOFF-2026-11-11-04.md)。下文保留历史，不再以历史段落中的“最新”判断当前进度。

最新（2026-10-06）：训练真实距离分组修复真缺口半壳漏读，解析有限门102→103/108，76负例/未决无误输出；完整fixture18行物理不变，6纯base仍空。新增7989收据绑定的normal-only来源/投票诊断，1406全量及追加9项通过。G1按10月11日倒排，转向公平读取、朴素对照和不同对象，不再追解析满分；G1尚未通过。入口：[10月6日交接](HANDOFF-2026-10-06.md)、[报告](experiments/2026-10-06-metric-grouping-and-g1.md)、[日志](journal/2026-10-06.md)、[本周验收清单](G1-2026-10-11.md)。下方历史“最新”按日期读取。

最新（2026-09-30）：完成候选并集/点局部唯一两分支、36 行完整输入回放，确认原始支持丢票与混合点线读取未决/偏轴是不同失败层。两个新分支均不推广，G1 未过。入口：[9月30日交接](HANDOFF-2026-09-30.md)、[完整报告](experiments/2026-09-30-rgb-support-and-mixed-readout.md)、[开发日志](journal/2026-09-30.md)。下方保留历史结果。

最新（2026-09-29）：三组新 DA3、286 万来源点、6 补丁及保存/撤回闭环已接通。最细杆统一 RGB 支持读取 R/P 两尺度均 100%，p95 约 8 mm；完整杆/断杆严重截短，G1 未过。新聊天读[9月29日交接](HANDOFF-2026-09-29.md)、[点云与读取报告](experiments/2026-09-29-fixture-points-and-rgb-readout.md)、[日志](journal/2026-09-29.md)。此前同日完成[1 px 假断口修复](experiments/2026-09-29-unresolved-narrow-rod-evidence.md)与[标定挑战](experiments/2026-09-29-fixture-calibration-challenges.md)。下方保留历史状态，不以旧“最新”覆盖当前结果。

此前（2026-09-27）：已知尺寸标定物与RGB独立相机试行完成15图、6条有限曲线。细杆当时仍有19.219mm假断口、总长少39.631mm，G1未过。409前后收据、25run源码审计与493全量+7追加专项通过。见[旧交接](HANDOFF-2026-09-27.md)、[报告](experiments/2026-09-27-metric-fixture-finite-rods.md)、[日志](journal/2026-09-27.md)、[ADR0021](decisions/0021-metric-fixture-and-finite-completeness.md)。


最新续接（9月26日晚）：新增6RGB/6冻结点击，30旧地图定位60相机，60联合杆决策51保留/9旧拒；24超25mm者仍漏过。评价侧固定旧control对齐做4臂240杆/480投影槽，真K+位姿仍8超差支持，4达标未决；不回写正常方法。截面128fold零共享格，768模型保留全部失败；r1仅修CI夹具，v1快照保留。462回归、421前后收据、21run/883源码引用通过，G1未过。见[新视图](experiments/2026-09-26-heldout-rgb-views.md)、[特权诊断](experiments/2026-09-26-heldout-view-oracle.md)、[截面隔离](experiments/2026-09-26-section-model-trainonly.md)、[日志](journal/2026-09-26.md)、[ADR0020](decisions/0020-heldout-views-inherit-map-bias.md)。下方历史保留。

最新（9月26日）：20种子同背景/同噪声配对完成100相机、400几何、4800相关决策；端点矛盾可查，一致错目标还需额外证据，正常对应通过也存在42mm三维误差。旧7组DA3的70行追加检查保留全部51候选，24个超出25mm者一个没拦。新64截面条件/768拟合发现原始格内位置有帮助，但半面和薄片仍不能可靠辨识；未新增gate/轴。420诊断与核心边界通过，G1未过，约1–2周为条件预算。见[成对证据](experiments/2026-09-26-paired-target-evidence.md)、[旧点击](experiments/2026-09-26-target-projection-replay.md)、[截面诊断](experiments/2026-09-26-section-model-diagnostic.md)、[日志](journal/2026-09-26.md)、[ADR0019](decisions/0019-evidence-roles-and-section-model-diagnostics.md)。下方历史保留。

最新续接（9月24日）：有限杆相机经验范围完成14组旧数据重放及16新解析案/80条件。14组中10完整/4不可用；新16案13完整/3不可用。固定控制相机Sim3用于整组，未按fold重对齐；窄范围仍可整体错118mm或996mm，不能作准确性门。未决读取器去掉假中轴，旧198仍194通过、新正例10→9/16，负例8/8零假线其中4未决；实际84行保留100mm容差下三项损失。378回归、31新增双环境专项与离线包通过；G1未过。见[相机范围](experiments/2026-09-24-rod-camera-envelope.md)、[未决读取器](experiments/2026-09-24-readout-abstention.md)、[日志](journal/2026-09-24.md)、[ADR0018](decisions/0018-empirical-envelopes-and-explicit-abstention.md)。下方为历史。

最新（9月24日）：35相机/70杆留组实验确认相同杆像素下仍有显著三维漂移；40个可比身份对均相同，90文件评价前后不变。新增36背景挑战；持续分隔门及独立边界修复提升新负例4/8→7/8，却使旧198控制197→194并产生双杆假中轴，未推广。340全量+7追加回归、离线构建通过，G1未过。见[相机报告](experiments/2026-09-24-camera-training-sensitivity.md)、[背景挑战](experiments/2026-09-24-readout-background-challenges.md)、[读取器修复](experiments/2026-09-24-readout-valley.md)、[日志](journal/2026-09-24.md)、[ADR0017](decisions/0017-camera-sensitivity-and-supported-splitting.md)。下方为历史。

最新冲刺（9月23日）：三个独立任务完成。候选重拟合14相机任务、112正常/48评价行，没有新的细杆收益，保留像素赋值揭示旧候选唯一性不足；默认不变。全视图相机审计28条件、5,408相关残差，补齐端视角但仍不能识别30mm细杆误差。共同读取器旧198条件189→197达标，7份实际DA3基础/候选84行仍误读背景，未获验收资格。312诊断、204源码、离线构建通过；旧输入与结果完整保留，G1未通过。见[候选报告](experiments/2026-09-23-candidate-refit-sprint.md)、[相机审计](experiments/2026-09-23-camera-all-view-validation.md)、[读取器报告](experiments/2026-09-23-readout-sections.md)、[日志](journal/2026-09-23.md)、[ADR0016](decisions/0016-candidate-completeness-and-real-readout-negatives.md)。下方为历史。

最新续接（9月23日）：新增15张高度配对图、3份新DA3预测及24行杆结果。两阶段普通断杆R/P100%、p95 14.08mm，缺口覆盖仍2.65%；细杆69%/70%、p95 30.35mm，完整/断杆圆柱法拒绝。18行评价侧相机替换发现新断杆全真实相机也有身份候选歧义，不能只归因位姿。完成6份新相机/深度身份点云、5,715,360点、12补丁、24保存视图与精确撤回；深度未修复，共同评分未过。295诊断、194源码、15,400射线、30,720往返、3,840独立来源像素及18协议检查通过。G1未通过，下一步候选稳定性、共同读取器和独立对象。见[报告](experiments/2026-09-23-height-and-camera-versions.md)、[日志](journal/2026-09-23.md)、[ADR0015](decisions/0015-height-is-partial-and-camera-versions-are-explicit.md)。下方为历史。

最新续接（9月23日）：20张参考纹理辅助的新Blender杆图，4份实际DA3预测、16相机/32曲线条件。主两阶段完整杆R/P100%、p95约8–10mm；断杆82%/84%、细杆68%/68%，残余偏移仍不合格。变焦3项均扣留。追加24条评价侧相机替换支持优先处理残余位姿：断杆/细杆只换真实位姿即R/P100%、缺口保护区覆盖0%。289测试、187源码、20,600射线核验通过。参考板是新增采集条件，无独立对象/共同读取器收益，G1未通过。见[报告](experiments/2026-09-23-reference-assisted-rods.md)、[日志](journal/2026-09-23.md)、[ADR0014](decisions/0014-residual-pose-before-rod-extent-changes.md)。下方为历史。

最新（9月23日）：相机联合优化已实现，实际DA3初始化，未用GT拟合。`camera-bundle-pilot-v1-20260923`8项全扣留；`camera-bundle-shared-v1-20260923`10项比较固定镜头/共享焦距及训练错配处理。唯一已知解析正例的两阶段方法将保留点三维中位497→29mm、相机中心47.8→约2mm，注入47条错配后接近。6组入口不足保留原样；4组杆图未校正。像素候选门存在三维不准的通过反例，因此不自动应用，G1未通过。285测试/9项双环境/18候选隔离与尺度审计通过。见[报告](experiments/2026-09-23-camera-bundle-and-fixed-lens.md)、[日志](journal/2026-09-23.md)、[ADR0013](decisions/0013-shared-calibration-and-training-outlier-control.md)。以下为历史。

最新续接（9月22日）：同图ray pose对照普通0正确/3误收，未解决约21cm偏位。完成80对RGB轨迹审计，当前砖墙SIFT虽56/60轨迹正确但侧视覆盖不足；ORB闭环仍常错。15张解析RGB控制发现密集划分缺陷，新固定区域/隔离带回放已修，独特双深度SIFT通过前置检查，平面/重复控制和当前杆图不通过；相机优化器尚未实现。276项全量诊断、58协议、36保存视图、5120像素抽查通过。G1仍未通过。见[报告](experiments/2026-09-22-camera-heads-and-track-availability.md)、[日志](journal/2026-09-22.md)、[ADR0012](decisions/0012-correspondence-availability-before-camera-optimization.md)。以下为历史。

最新追加（9月22日）：第三版读取器旧128条件达标，新64条件58达标，仍未合格；已接4份新DA3估计相机快照、381万点及18个身份补丁。两个正常接受结果偏轴19–24cm，72项特权相机替换支持优先处理位姿，真实相机不回写正常输入。G1未通过，9月27日为冲刺验收日。见[追加报告](experiments/2026-09-22-readout-split-and-estimated-cameras.md)、[日志](journal/2026-09-22.md)、[ADR0011](decisions/0011-estimated-camera-error-before-more-rod-gates.md)。以下保留之前状态。

最新状态（9月22日）：7份历史模型预测、5,821,200点已接入可保存、精确撤回并重开的点补丁试行协议。共同读取器做了两版完整配对回放及256行圆柱控制；第一版漏厚/噪声表面，第二版仍有假中间轴、数值分段和污染问题，均未具备主评分资格。G1仍未通过；9月27日为本周验收目标，接下来先修读取器，再接当代身份方法、估计相机与独立对象验证。见[实验报告](experiments/2026-09-22-point-patch-and-common-readout.md)、[日志与排期](journal/2026-09-22.md)、[点补丁复现](point-patch-pilot.md)、[ADR0010](decisions/0010-materialized-point-patch-and-readout-qualification.md)。

以下为历史：

最新状态：两视图显式前景点身份层已实现，完成旧开发560项和冻结新4布局/20帧的720项回放；这些是重复条件，不是独立物体数。相同点击预算下，旧开发普通/圆柱各12次正确，新主条件普通13次、圆柱8次，均未扰动时零误收。新双杆可按点击切换目标；圆柱退出标注视图导致新缺口/邻杆未知，普通版4px错点产生一次假中间杆。一致错点邻杆仍会误收。20,800条独立射线核验通过，GT与推理隔离，旧数据完整保留。G1仍未通过；下一步验证局部身份观测与视角退出、跨杆假边缘带，再做独立对象/估计相机、共同读取器与实际补丁。不扩UI。 见[前景点身份实验](experiments/2026-09-21-foreground-identity.md)、[日志](journal/2026-09-21.md)。

以下为历史：

最新状态：圆柱轮廓像素筛选与单次视角退出已实现。旧60开发条件从4正确/1误收变为16正确/0误收，实际对应两个物体的重复条件；严格版缺口回退完整保留。冻结后新增6布局/30帧/72条件，基线12正确/0错误，新方法24正确/8错目标，错误来自同一近邻负例；最细约1.2px杆和遮挡仍拒绝。新正确有限轴p95约1.09–1.32mm，真缺口保留两段，但保护区容差接近覆盖为0.87%，非零。圆柱自洽不解决目标身份，G1仍未通过。下一步明确目标身份输入/验收，再做独立物体、估计相机与实拍验证；不扩UI，不发布自动补丁。 见[筛选与新布局报告](experiments/2026-09-20-cylinder-screen-and-new-layouts.md)、[日志](journal/2026-09-20.md)。

以下保留之前的状态：

最新续接：最终支持检查已修复并跑完60条件配对回放（3进程约7分33秒）。合成真缺口s04在两个窗口、两个身份提示下正确恢复两段，2.5cm容差内恢复/精确率100%，有限段p95约0.9mm，缺口内部未误填；四次回放只对应一个物体。干净杆原正确最佳模型仍在，但新增竞争解释导致拒绝；高光误输出被拒绝，近邻杆误收与遮挡拒绝仍在，cap16仍全拒。3009条最终候选支持契约违规为0。新增64个假设的无GT边缘射线宽度诊断，尚未启用新接受门槛。下一步测试考虑像素定位误差的左右边缘联合约束，再冻结规则做独立对象验证；G1开发中未通过。 见[完整配对报告](experiments/2026-09-20-refit-support-and-edge-radius.md)、[日志](journal/2026-09-20.md)。

以下保留前一轮状态：

最新工作状态：9月20日完成固定观测池的60条件开发消融：窗口0/8、候选8/16、身份提示0/8/16独立控制；10组旧条件完整回归通过。cap8有限段5次输出中，正确2次来自同一干净杆的提示回放，另有2次高光偏轴、1次错收近杆；cap16全部拒绝。扩大池没有恢复收益。另定位重拟合后漏验支持契约：前8有18/390、前16有23/736条候选不合格。下一步先在排序去重前补最终支持检查，再验证左右边缘共同几何；G1开发中未通过。 见[本轮报告与原图叠加](experiments/2026-09-20-candidate-window-ablation.md)、[日志](journal/2026-09-20.md)。缓存实现与旧版完整结果严格相等，198项本地诊断通过。

以下保留9月19日状态：
最新工作状态：[9月19日提示偏差与有限杆段](experiments/2026-09-19-identity-stress-and-finite-segments.md)。新增10场景/50帧与30次冻结推理，51,200次独立射线核验通过。有限段已接通，但最终仅2次正确输出、1次高光偏轴、1次错收近邻杆，真实缺口与遮挡均拒绝。全部运行触及2D候选上限；提前guide过滤也不能清除已有的带内歧义。G1开发中，未通过。接下来固定观测池检查guide/窗口混杂和候选截断，再测试物理边缘约束。见[今日日志](journal/2026-09-19.md)。

此前[原图证据原型与保留视角验收](experiments/2026-09-16-rod-evidence.md)、[复现说明](rod-evidence-controls.md)和[裁剪/真实相机/直线对照](experiments/2026-09-14-crop-oracle-line-controls.md)继续保留；独立对象收益、可靠接受/拒绝、共同读取器和正式补丁仍待完成。

日期：2026-09-13。适用根目录：`D:/Creator-newage`。

开发过程与判断记录：[2026-09-14 日志](journal/2026-09-14.md)。

本组架构文档是首版实现规格。依赖锁定与本机验证进度见 [环境说明](environment.md)；正式几何算法及研究效果仍需验证。

项目骨架已建立；已实现内容与运行命令见 [开发说明](development.md) 及 [根 README](../README.md)。下方详细架构仍是目标设计，未实现模块不会假装已完成。

| 顺序 | 文档 | 解决的问题 |
| --- | --- | --- |
| 环境 | [安装与空间管理](environment.md) | 独立依赖、模型下载、缓存、健康检查与 Blender 启动 |
| 实测 | [环境验证](environment-verification.md) | 本机版本、实际模型输出、耗时与显存及其限制 |
| 1 | [系统设计](architecture/01-system-design.md) | 产品范围、五层职责、模块依赖、目录、公开入口与实现顺序 |
| 2 | [数据契约](architecture/02-data-contracts.md) | 每种输入输出的字段、数组、坐标、身份、版本和文件协议 |
| 3 | [重建与局部修复](architecture/03-reconstruction-and-refinement.md) | 适配器、几何服务、候选算法、类与方法、拒绝条件和补丁语义 |
| 4 | [任务运行与 Blender](architecture/04-runtime-and-blender.md) | 进程、缓存、取消、恢复、插件界面、导入和工作副本 |
| 5 | [实验与交付](architecture/05-evaluation-and-delivery.md) | 评测模块、指标、对照、公平条件、关键测试与三个月验收 |
| 决策 | [ADR 0002](decisions/0002-reconstruction-stack.md) | 当前技术栈与本机事实 |
| 决策 | [ADR 0003](decisions/0003-newage-architecture.md) | 详细架构的固定边界和可替换部分 |
| 决策 | [ADR 0004](decisions/0004-evidence-guided-line-recovery.md) | 由裁剪、相机与直线对照选择下一版恢复方案 |
| 决策 | [ADR 0005](decisions/0005-observed-bands-and-correspondence-validation.md) | 由亮度反例与物理对应检查修订观测及相机约束 |
| 决策 | [ADR 0006](decisions/0006-multiview-consistency-is-not-identity.md) | 将多视图一致限定为候选关联证据，不冒充物理身份 |
| 决策 | [ADR 0007](decisions/0007-guide-is-target-identity-input.md) | 将粗guide限定为用户目标身份先验，并保留物理轴验收边界 |
| 决策 | [ADR 0008](decisions/0008-cylinder-consistency-is-conditional-evidence.md) | 限定圆柱约束为几何证据，将目标身份留作独立验收 |
| 决策 | [ADR 0009](decisions/0009-explicit-foreground-identity-input.md) | 明确前景身份输入及成本，保留同预算几何对照 |
| 决策 | [ADR 0010](decisions/0010-materialized-point-patch-and-readout-qualification.md) | 实现点补丁试行协议，共同读取器先独立验收 |
| 决策 | [ADR 0011](decisions/0011-estimated-camera-error-before-more-rod-gates.md) | 根据受控替换，优先验证位姿与内参误差处理 |
| 历史 | [ADR 0001，已废止](decisions/0001-technology-stack.md) | 旧场景生成路线，仅保留决策历史 |

## 如何解释“确定”

- **必须遵守**：坐标定义、不可变快照、版本协议、真值隔离、结果不覆盖人工编辑、取消只影响本任务。
- **首版选择**：Python 核心、DA3 适配器、中心线表示、文件进程协议、照片 ROI、直杆候选修复方法。
- **待验证**：依赖组合、运行预算、对应与拟合参数、算法收益、可靠的半径估计。实验可以推翻这些选择。
- **延后**：任意网格修补、材质恢复、自动完整拓扑、模型训练平台、云服务、多机调度、自写渲染器。

每个文档中的 Python 风格签名都是接口说明，不是实现。`T`、`Sequence[T]`、`ArrayRef` 等表示约定类型；具体 DTO 以数据契约为准。普通内部计算使用函数或小型数据记录，不为每一步建立工厂和继承树。

## 变更与冲突处理

数据字段、单位和身份以 [02 数据契约](architecture/02-data-contracts.md) 为准；任务终态及发布顺序以 [04](architecture/04-runtime-and-blender.md) 为准；质量与实验判定以 [05](architecture/05-evaluation-and-delivery.md) 为准。架构层与包路径以 [01](architecture/01-system-design.md) 为准。

发生矛盾应在实现前修改文档和相应测试，不在代码里偷偷添加另一套约定。模式变更须同步类型定义、导出的 JSON Schema、协议样例及读取器兼容检查。
