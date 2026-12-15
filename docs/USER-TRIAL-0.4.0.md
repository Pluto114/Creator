# 0.4.0 本机用户试用

这个入口为本机建立独立的 Blender 配置、插件目录和 `trial.blend`。默认打开的内容是已冻结的合成样例 `plantstand01 / 504 / fine / common / vs base`，不是本次试用重新计算的结果。32 个样例都可从面板选择。它们显示局部中心线，不是完整物体表面。

## 启动方式

在 `D:/Creator-newage` 打开 PowerShell。只查看计划，不启动 Blender：

```powershell
.\scripts\Start-CreatorTrial.ps1
```

由用户手动执行以下命令，后台准备并核验后打开交互窗口：

```powershell
.\scripts\Start-CreatorTrial.ps1 -Open
```

默认查找本机 Blender、已有外部 Python、冻结 0.4.0 包和已有 manifest，不需要复制 document ID。每次省略 `-Workspace` 都使用新的 `.runtime/trials/creator-0.4.0-…` 目录。命令输出该目录；保留它即可再次打开同一试用工程：

```powershell
.\scripts\Start-CreatorTrial.ps1 -Open -Workspace 'D:/Creator-newage/.runtime/trials/<首次输出的目录名>'
```

只进行后台准备和保存后重开核验，不显示交互窗口：

```powershell
.\scripts\Start-CreatorTrial.ps1 -Prepare
```

找不到本机程序时，命令会提示相应参数：`-BlenderPath`、`-CorePython`。也支持 `-ProjectRoot`、`-PackagePath`、`-ManifestPath`。manifest 必须位于项目 `data/inputs/` 下；当前入口只接受 SHA 已冻结的 0.4.0 本地包及其 `.build.json`。这是本地试用材料，不承诺在没有本地输入/环境的机器上一键安装。

## 隔离范围与可检查记录

试用目录内包含 `config/`、`scripts/`、`extensions/`、`datafiles/`、`tmp/` 和 `trial.blend`。后台安装只写这个目录，不安装到普通 Blender 用户配置，不打开或覆盖已有工程，不写系统级环境变量。失败目录保留，不覆盖重试；`-Prepare` 遇已有目录会拒绝。`-Open` 可复用已通过核验的目录，保留用户对试用工程的后续修改。

`trial-request.json` 记录包 SHA、manifest SHA、绝对配置路径及冻结样例身份；`trial-receipt.json` 汇总准备和独立进程重开核验；两个 Blender 日志及阶段回执保留详细结果。文件自动执行处于关闭状态。请通过启动器复用隔离配置；直接双击 `trial.blend` 会使用普通 Blender 配置，可能没有启用本插件。

生成工程只填写 **Project root**、**Core Python**、**Photo manifest** 和尺度，不调用照片准备或计算。样例查看不需要模型权重、Torch 或 DA3；这个本地准备脚本借用已有外部 Python 执行标准库打包核验，依赖不进入 Blender。真正执行照片任务仍需要已配置的外部环境、匹配源码、本地模型和符合协议的输入。

## 建议试用顺序

1. 窗口打开后在 3D Viewport 按 **N**，选择 **Creator**。样例已载入；若未聚焦，在 Outliner 选择比较对象后使用 **Frame Selected**。
2. 点击 **Both / Candidate / Control**，观察比较切换。切换到其他样例前点击 **Withdraw saved comparison**，再从 **Example** 选择并点击 **Import selected example**。
3. 在 Object Mode 点击 **Keep candidate copy**，到 Outliner 找到 `Creator candidate copy …`，编辑其中的独立网格。重复点击同一比较的保留按钮不会覆盖副本；撤回比较仍保留副本。空候选不能保留。保留几何不意味着质量验收通过。
4. 保存试用工程，关闭后用带同一 `-Workspace` 的命令再打开，检查编辑结果。保留副本不修改包内样例或原始磁盘结果。
5. 若要试照片计算，先阅读[试用与复现](REPRODUCE.md)。在 **1. Prepare from photo manifest** 点击 **Prepare photo task** 后，等待完成并保存 `.blend`，再单独点击 **Run prepared enhancement**。计算不是本试用启动器的自动动作，新的结果保持 `UNASSESSED`。

退出只需关闭试用 Blender。普通 Blender 配置保持原样；不要为清理试用而删除项目 `.runtime/` 总目录。照片任务要求恰好五张图、公开 fixture 和六个显式点，目前没有自由 ROI 或交互标记编辑器。

## 人工反馈记录

可记录 Blender 版本、试用目录和以下结果：能否定位 Creator 面板；比较切换是否清楚；副本名称是否容易理解；编辑后撤回/重开是否保留；失败提示是否可操作。后台生成和重开检查只证明配置与保存状态，不能替代人工视觉体验、第二设备验证或新的研究质量结论。
