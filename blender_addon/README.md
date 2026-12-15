# Blender 研究结果查看器

**当前入口（2026-11-11）：** 0.4.0 工作台已完成本机照片准备/计算、比较与独立接受副本验证。请先看[试用说明](../docs/USER-TRIAL-0.4.0.md)、[复现说明](../docs/REPRODUCE.md)和[工作台报告](../docs/G3-WORKBENCH-2026-11-11.md)。新版本源码在 [`blender_addon_versions/0.4.0/creator_recon/`](../blender_addon_versions/0.4.0/creator_recon/)，本目录的冻结源码继续供旧版复核。下文是按日期保留的早期说明，其“当前/未完成”只代表当时状态。

2026-11-10 的 **0.2.0 验收样例版**提供32个一键导入的冻结比较：两个新合成对象、504/756、两读取尺度、common对base/parent及native对parent/RANSAC。几何来自封存normal；限定G2决定与批次状态分别绑定。504限定范围已签结，756批次失败保留，旧结果与旧任务不被追认为已验收。安装与实际验证见[本轮交付](../docs/G3-ACCEPTANCE-VIEWER-2026-11-10.md)。

当前已支持离线查看和已准备保存输入任务的提交、取消与显式结果导入；照片准备、ROI、完整source-aware照片推理及新环境复现仍未完成。查看样例无需配置Core Python或项目目录，不启动任何任务。

验收样例版使用 `scripts/build_g3_acceptance_addon.py --examples <导出目录> --output <新ZIP>`，把catalog及JSON一起打包，并禁止覆盖已有发布。历史 `scripts/build_addon.py` 只打包Python文件，不用于本次带样例的交付。旧ZIP和历史说明保留。

## 早期能力与通用配置

2026-11-04 首版提供配置面板和离线研究结果查看。可导入从冻结评价导出的两组中心线，切换候选/缓存对照，撤回未编辑的导入对象，保存并重开来源记录。当时G2未验收，任务取消尚未实现；11/05已补保存输入任务的提交与取消。历史样例仍明确标记其当时研究状态。[G3首版记录](../docs/G3-2026-11-04.md)不作为当前功能缺项清单。

目标宿主是 Blender 5.2 LTS。本目录采用 legacy add-on ZIP 布局；不是 Blender Extensions 分发包，暂不提供 `blender_manifest.toml`。许可证继承项目根目录的最终决定，不在此额外声明另一份许可证。

## 安装与配置

1. 使用项目打包工具生成插件 ZIP，ZIP 根目录须直接包含 `creator_recon/`，其下有 `__init__.py`；不要把整个项目 ZIP 当插件安装。
2. 在 Blender 的 Preferences → Add-ons 中选择 Install from Disk，选择 ZIP 并启用 **Creator: Thin Structure Reconstruction**。
3. 打开 3D Viewport 右侧栏（N 键）的 **Creator** 页，或在插件偏好设置中配置两个路径。
4. `Core Python` 指向未来独立核心环境的 Python 可执行文件；`Project root` 指向含有 `reconstruction/pyproject.toml` 的项目根目录。两者默认为空，要求本机绝对路径。
5. **Check configured paths** 只检查文件是否存在及项目布局；检查通过不表示 Python 可执行、依赖已安装或算法可用。更改路径后需重新检查。

插件使用 Blender 自带 Python，只引用 `bpy` 和标准库。不将外部 `creator_recon` 核心包、torch、Pydantic 或 DA3 安装到 Blender 中。插件目录与核心包同名但属于不同解释器；禁止在同一个 Python 进程中把二者混合导入。

## 已实现与待实现边界

| 位置 | 当前实现 | 后续对应设计 |
| --- | --- | --- |
| `__init__.py` | 注册/卸载 Blender 类与 Scene 属性，注册失败回滚 | 完整宿主生命周期入口 |
| `properties/` | `CreatorPreferences`、只用于显示的 `CreatorSceneProperties` | 可序列化案例/版本引用，不保存进程句柄 |
| `operators/` | 路径检查、打包样例/离线结果导入、对照切换、撤回及保存输入任务提交/取消 | 照片导入、完整推理与算法版本接受 |
| `ui/` | `CREATOR_PT_reconstruction` | 照片 ROI 控件、状态与版本比较 |
| `bridge/` | 归属受限的任务控制器、catalog、8 MiB结果格式与来源校验 | 完整照片任务与历史恢复 |
| `session/` | 仅边界说明 | `AddonSession`、`VersionController` |
| `importing/` | 有归属的离线中心线导入及保守撤回 | 大数据分块导入与运行任务联动 |

后续契约见 [任务与 Blender 设计](../docs/architecture/04-runtime-and-blender.md)。Scene 中的离线查看 ID 和状态可保存，配置检查反馈仍使用 `SKIP_SAVE`。它们不冒充核心任务状态。导入对象是 Blender 浮点工作副本，不能送回研究评价作为原始结果。

## 独立注册验证

在项目根目录的 PowerShell 中运行，替换 Blender 路径为自己的安装位置：

```powershell
$creatorBlender = '<absolute path to blender.exe>'
& $creatorBlender --background --factory-startup --python-exit-code 1 --python .\blender_addon\tests\smoke_blender.py
```

验证脚本检查两次完整的注册/卸载，要求不残留 RNA 类或 Scene 属性、不新增场景对象、不导入 torch/Pydantic。后台模式不能验证面板视觉布局、鼠标交互或实际 ZIP 安装，应另外在 Blender 界面中检查；它也不能证明尚未实现的推理/取消/预览流程正确。

## 2026-11-05 宿主任务面板

已支持保存输入任务的提交、取消、状态与显式结果导入，以及文件切换、禁用和退出清理。准备任务仍通过外部CLI；照片全流程尚未实现。最终安装包、操作和真实验收见[宿主任务说明](../docs/G3-HOST-TASKS-2026-11-05.md)。
