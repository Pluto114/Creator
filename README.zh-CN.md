# Creator

**[English](README.md) · 简体中文**

**从多张照片恢复细杆的局部几何，并在 Blender 中比较、保留与撤回结果。**

Multi-view thin-structure reconstruction research · Python · Blender · [Online Showcase](https://jieruispace.com) · [Download v0.4.0 Add-on](https://github.com/Pluto114/Creator/releases/tag/v0.4.0)

[项目概览](docs/PROJECT-OVERVIEW.md) · [本机试用](docs/USER-TRIAL-0.4.0.md) · [试用与复现](docs/REPRODUCE.md) · [研究与失败记录](docs/RESEARCH-INDEX.md) · [最新交接](docs/HANDOFF-2026-11-11-05.md)

![Creator Visual Overview](docs/assets/showcase/hero-overview.png)

<sub>冻结的合成基准样例（504 / repeat 0 / 细尺度）：左图展示多视角输入照片与两视图共 6 个前景提示点；中图对比基础模型出现的局部断裂缺口（15.7 mm）与 Creator 的连续恢复结果；右图展示多杆身份存在歧义时的显式弃权机制（衣帽架输出 0 根假线并保留基底），以及原生几何与 RANSAC 强对照的诚实对比。[原始对照图](docs/assets/showcase/comparison.png) · [数据与绘图来源](docs/assets/showcase/README.md)。</sub>

## 一分钟下载体验（无需配置 Python 或显卡权重）

任何安装了 **Blender 5.2 LTS** 的用户都可以直接下载安装包体验内置的 **32 组真实三维对比结果**：

1. **下载安装包**：前往 [GitHub Releases v0.4.0](https://github.com/Pluto114/Creator/releases/tag/v0.4.0) 下载 **`creator_recon-0.4.0.zip`**（仅 69 KB，已内置 32 组冻结三维中心线样例）。
2. **安装启用**：打开 Blender → `Edit` → `Preferences` → `Add-ons` → 右上角下拉菜单选择 `Install from Disk...`，选中 `creator_recon-0.4.0.zip` 并勾选启用。
3. **三维交互对比**：在 3D 视口按 `N` 打开右侧 **Creator** 面板，选择 `plantstand01 / 504 / fine / common / vs base`，点击 **Import selected example**：
   - 点击 **Both / Candidate / Control** 实时切换对比修复前后变化；
   - 点击 **Keep candidate copy** 将满意的候选几何保存为独立可编辑网格；
   - 点击 **Withdraw saved comparison** 一键无损撤回对比层（用户手动编辑过的对象会自动保留）。

> 查看内置 32 组样例不需要外部 Python 或模型权重。若需从照片清单重新运行完整计算，需另配独立 Python 3.11、锁定的 Depth Anything 3 环境与复现输入包（`reproduction-inputs.zip`），详见 [环境说明](docs/environment.md) 与 [试用与复现](docs/REPRODUCE.md)。

## 研究什么

细杆在低分辨率三维基础模型（如 Depth Anything 3）预测中容易缺失、断裂，也可能与背景粘连。Creator 将基础重建、高分辨率 RGB 边缘证据和局部多视角几何恢复接在一起，记录每项修改的来源，并在证据矛盾或身份歧义时**显式弃权、保留原结果**，绝不凭空编造假几何。

当前方法针对**公开标定参考和显式两视图 RGB 目标标记**下的静态、不透明局部直杆，输出为中心线几何。

## 现在能做什么

| 能力 | 已验证范围 |
| --- | --- |
| 限定合成研究验收 | 2 个方法冻结后生成的全新合成对象，默认 504 分辨率两轮重复 48/48 输出精确一致并通过预定质量门 |
| Blender 免环境样例查看 | 32 份冻结比较记录内置于插件 ZIP；安装、切换、保留副本、撤回与保存重开已完成隔离验证 |
| 保存输入的真实计算 | 2 项尾段重算、显式导入与封存图精确一致；支持子进程级安全取消 |
| 完整照片任务与工作台 · 0.4.0 | 面板内选择 manifest 准备任务、后台独立进程计算、显式导入对比、保存重开历史恢复与独立可编辑副本保留（见[工作台报告](docs/G3-WORKBENCH-2026-11-11.md)） |

## 方法与工程流水线

```mermaid
flowchart LR
    I[多视角 RGB + 公开标定板 + 6 个提示点] --> B[DA3 基础重建与精确相机]
    I --> N[高分辨率 RGB 边缘与圆柱轮廓筛选]
    B --> P[来源感知准入与显式弃权门]
    N --> P
    P --> C[双轨读取与轴精修]
    C --> R[SHA-256 不可变结果与收据]
    R --> V[Blender 显式导入 / 对比 / 保留副本 / 撤回]
```

## 核心实验发现与诚实局限

以下为 **方法代码 SHA-256 预先冻结后** 在未见合成对象上的双轨评测结论（详见 [完整限定合成验收报告](docs/G2-LIMITED-SYNTHETIC-ACCEPTANCE-2026-11-10.md)）：

| 实验观察 | 结论与诚实边界 |
| --- | --- |
| 504 默认配置两轮 48/48 精确复现 | 输出字段字节级一致；真值（GT）与推理代码严格物理隔离 |
| 花架局部断口闭合（`+0.0904` 个百分点） | 共同读取轨成功弥合基底局部断裂，但同批 TLS / RANSAC 强基线也可达到同值 |
| 多视图几何自洽 ≠ 物理目标身份 | 反例证实高光与重复背景边也能交会出假直线；衣帽架多杆歧义触发显式弃权（0 假阳性） |
| 支腿末端残差约 `89 mm` | 原生输出在部分观测下仍分段且短缺，不夸大为完整拓扑表面重建 |
| 756 高分辨率对照出现 12 项退化 | 如实报告负结果，不按对象挑最优分辨率，维持预定 504 默认配置 |

## 代码与文档导航

| 路径 | 内容 |
| --- | --- |
| [`reconstruction/`](reconstruction/) | 五层解耦核心：数据契约、不可变点云补丁、任务编排与进程监管 |
| [`backends/da3/`](backends/da3/) | 物理隔离的 Depth Anything 3 (`DA3-LARGE-1.1`) 推理适配环境 |
| [`experiments/`](experiments/) · [`scripts/`](scripts/) | 多视角几何恢复算法、双轨评测协议、2,763 项自动化测试入口 |
| [`blender_addon_versions/0.4.0/`](blender_addon_versions/0.4.0/) | Blender 5.2 LTS 工作台插件源码（含对比、任务准备与独立副本保留） |
| [`examples/acceptance/`](examples/acceptance/) | 32 份冻结三维中心线比较数据及 catalog |
| [研究索引](docs/RESEARCH-INDEX.md) | 150 篇实验报告、21 份架构决策记录（ADR）与关键失败档案 |
