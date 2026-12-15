# Creator

**从多张照片恢复细杆的局部几何，并在 Blender 中比较、保留与撤回结果。**

Multi-view thin-structure reconstruction research · Python · Blender

[项目概览](docs/PROJECT-OVERVIEW.md) · [本机试用](docs/USER-TRIAL-0.4.0.md) · [试用与复现](docs/REPRODUCE.md) · [研究与失败记录](docs/RESEARCH-INDEX.md) · [最新交接](docs/HANDOFF-2026-11-11-04.md)

![花架的原始合成输入，以及未修改的共同输出与原生输出局部比较](docs/assets/showcase/comparison.png)

<sub>冻结的花架样例：504 / repeat 0 / 细尺度。中图显示共同输出的局部断口变化；右图保留原生输出仍分段、RANSAC 连续的情况。两图使用同一坐标裁剪与等比例坐标轴，照片仅作输入背景。[数据与绘图来源](docs/assets/showcase/README.md)。</sub>

## 研究什么

细杆在低分辨率预测中容易缺失、断裂，也可能与背景连接。Creator 将基础重建、RGB 目标证据和局部几何恢复接在一起，记录每项修改的来源，并允许证据不足时保留原结果。

当前方法要求**公开标定参考和显式 RGB 目标标记**，研究对象是静态、不透明物体的局部直杆。输出主要是中心线；显示管线的粗细不代表测得的真实表面。

## 现在能做什么

| 能力 | 已验证范围 |
| --- | --- |
| 限定合成研究验收 | 2 个新合成对象，默认 504，两轮通过预定质量门；同一渲染环境，非实拍验证 |
| Blender 样例查看 | 32 份冻结比较记录；安装、切换、撤回与保存重开已有本机隔离验证 |
| 保存输入的真实计算 | 2 项尾段重算、显式导入与封存图精确一致；另有真实取消 |
| 完整照片任务 · 0.3.0 | 一项既有合成 RGB 的全新完整计算、显式导入、比较、保存重开与历史恢复通过；独立运行任务取消后不可导入或恢复 |
| 工作台入口 · 0.4.0 | 面板内选择 manifest 并准备任务，明确运行后再导入；候选可保留为独立可编辑副本。实际验收见[工作台报告](docs/G3-WORKBENCH-2026-11-11.md) |

完整任务首版输入仍限定为 **5 张有序 640×480 RGB、既定公开 fixture CAD、两视图各 3 个目标标记、LARGE / 504**。新案例不需要使用旧对象名称，但这不构成任意照片自动重建或实拍泛化证明。

0.3.0 采用 Blender 5.2.3 LTS 本机隔离后台验证，完整验证外层约 232 秒；新结果保持 `UNASSESSED`，未读 GT 或重新评分。[本轮完整任务报告](docs/G3-PHOTO-TASKS-2026-11-11.md)

## 三步查看样例

已有本机环境可按[隔离试用说明](docs/USER-TRIAL-0.4.0.md)启动预置花架样例；默认命令仅显示计划，显式 `-Open` 才打开窗口。后台准备与保存重开已验证，人的使用反馈仍待完成。

1. 按[试用与复现说明](docs/REPRODUCE.md)准备 0.4.0 ZIP，或使用已有本地旧版。本仓库整理了[32 份小型样例](examples/acceptance/README.md)，可用于重新构建。
2. 在 Blender 安装并启用插件，打开 3D Viewport 的 **Creator** 侧栏，选择 `plantstand01 / 504 / fine / common / vs base`，点击 **Import selected example**。
3. 用 **Both / Candidate / Control** 比较，使用 **Withdraw saved comparison** 撤回。用户修改过的对象会保留；衣帽架 native 的 0 段是未决结果，不是导入失败。

查看样例不需要模型权重。重新计算需要独立 Python、模型与允许的输入，ZIP 不包含完整运行环境。[环境说明](docs/environment.md) · [保存输入任务操作](docs/G3-SOURCE-AWARE-TASKS-2026-11-10.md)

> 本轮展示材料保存在本地，尚未上传新 Release。历史报告内的 `.runtime/` 路径是本机证据位置，不能作为 GitHub 下载链接。

## 方法与工程

```mermaid
flowchart LR
    I[RGB + 公开标定 + 目标标记] --> B[基础重建与相机]
    I --> N[RGB / native 局部证据]
    B --> P[来源绑定的候选与准入]
    N --> P
    P --> C[共同读取与轴精修]
    C --> R[不可变结果与运行收据]
    R --> V[Blender 显式导入 / 比较 / 撤回]
    G[隔离的评测真值] --> E[独立评测]
    R --> E
```

基础模型提供深度与相机；Creator 研究来源绑定、局部恢复、准入与回退，以及混合表示的共同读取。算法、评测和 Blender 宿主分离，界面只在明确操作后导入结果。[术语与模块说明](docs/PROJECT-OVERVIEW.md)

## 结果与仍然存在的问题

以下为 **11 月 10 日冻结批次**，并非此次工程接线产生的新精度结果。配置比较数不等于独立样本数。

| 观察 | 结论与限制 |
| --- | --- |
| 504 两轮质量门通过，48 对输出精确相同 | 仅冻结输出字段重复；完整追踪记录的一致性未通过验证 |
| 花架 common 相对 base **+0.090416 个百分点** | TLS / RANSAC 已达到同值；没有证明普遍优于简单强对照 |
| 花架端点残差约 **89 mm** | native 仍分段、短缺；不能称完整有限杆恢复 |
| 衣帽架 native 为空 | 身份未决；common 保留基底几何不等于 native 恢复成功 |
| 756 质量门失败 | 有 12 项 common clean 召回损失；保持预定 504 默认 |
| boundary 没有独有 common 收益 | 部分 native 退化继续保留，不挑选最优配置隐藏失败 |

完整拓扑、独立实拍、另一台机器复现和稳定产品推广均未验证。两个新合成对象现已见，后续回放只能称集成回归。[完整验收与成本](docs/G2-LIMITED-SYNTHETIC-ACCEPTANCE-2026-11-10.md) · [小型证据清单](docs/evidence/README.md)

## 收尾路线

- 已接通允许输入到完整计算、显式导入、取消和历史恢复，并完成本机代表性验证。
- 已准备 0.4.0 工作台候选包与复现说明；保留已有版本和 G2 证据。
- 完成用户体验反馈与第二环境验证；缺少真实条件的项目保持未验证。
- 整理发布文件与许可决定，再按授权发布并核实链接。

## 代码与文档入口

| 路径 | 内容 |
| --- | --- |
| [`reconstruction/`](reconstruction/) | 核心契约、几何、任务与进程归属 |
| [`backends/da3/`](backends/da3/) | 隔离的基础模型环境 |
| [`experiments/`](experiments/) · [`scripts/`](scripts/) | 研究实现、执行入口与独立评测 |
| [`blender_addon/`](blender_addon/) | 薄宿主、比较和任务界面 |
| [`blender_addon_versions/0.4.0/`](blender_addon_versions/0.4.0/) | 新版准备入口与接受副本；旧宿主源码冻结保留 |
| [`examples/acceptance/`](examples/acceptance/) | 32 份冻结中心线比较及 catalog |
| [研究索引](docs/RESEARCH-INDEX.md) | 阶段证据、关键失败与历史记录 |

项目所有者当前选择保持未授权，先完成本地试用；自有代码许可与素材公开范围仍待决定，第三方模型、依赖的许可分别处理。[发布就绪审计](docs/RELEASE-READINESS-2026-11-11.md)记录具体缺项。此处不附未经确认的许可徽章或当前 CI 通过声明。
