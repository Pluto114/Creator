# 试用与复现

Creator 提供冻结结果查看、保存输入尾段计算，以及带公开标定参考和显式目标标记的照片任务。三者的输入条件不同。照片任务输出保持 **UNASSESSED**；完成一次计算不自动获得 G2 的质量签结。

本文命令从项目根目录执行。`.runtime/`、本机模型和输入目录是本地材料，当前没有对应的公开下载承诺。当前 0.4.0 增加面板内准备与接受副本，实际验证结论见[工作台报告](G3-WORKBENCH-2026-11-11.md)和[发布草稿](RELEASE-0.4.0-DRAFT.md)；[0.3.0 发布草稿](RELEASE-0.3.0-DRAFT.md)保留历史范围。

本机 Blender 5.2.3 LTS 已完成隔离后台验证：一个全新照片任务实际执行 DA3 与后续完整方法、显式导入比较、保存重开和恢复再导入；另一个运行中的 worker 实际取消且不可导入/恢复。输入为已有合成 RGB 回放，输出仍为 `UNASSESSED`。这不是人工体验或第二设备验收。

## 先选择要试什么

| 目的 | 需要什么 | 入口 |
| --- | --- | --- |
| 看冻结比较结果 | Blender、带样例的插件 ZIP | 下面的“安装并查看样例” |
| 重算已保存的轴精修输入 | 外部 Python、原本地来源和完整源码 | [保存输入任务说明](G3-SOURCE-AWARE-TASKS-2026-11-10.md) |
| 从照片执行完整现有方法 | Windows、已配置 DA3 环境和本地权重、公开 fixture、符合协议的 RGB 与标记 | 下面的“准备照片任务” |

模型与 NumPy 等依赖放在外部环境，不安装进 Blender Python。照片任务当前只支持 Windows，真实第二设备复现尚未完成。旧[环境说明](environment.md)和[环境验证](environment-verification.md)提供依赖来源与历史记录，不能代替本版全链复现结果。已有环境无需为运行本版重新安装。

## 安装并查看样例

本机已有环境可先使用[隔离试用入口](USER-TRIAL-0.4.0.md)，在新目录安装并生成带冻结样例的工程，避免更改普通 Blender 配置。该入口默认仅预演，显式 `-Open` 才显示窗口。

当前本地包：`.runtime/deliveries/g3-workbench-20261111-001/creator_recon-0.4.0.zip`。它包含宿主插件和 32 个冻结比较样例，不含模型权重、外部 Python 环境或全部研究数据。0.2.0、0.3.0 原包保留；不同版本使用同一插件名，不能同时启用。

1. 保存现有工程。在 Blender Preferences → Add-ons → Install from Disk 选择 ZIP 并启用 Creator。使用旧版时先禁用旧插件；已验证的安装路线为隔离配置，不能视为所有原位升级都通过。
2. 在 3D Viewport 按 **N**，进入 **Creator** 页。只看样例不需要配置 Core Python。
3. 在 **G2 synthetic acceptance examples → Example** 选择样例，点击 **Import selected example**。可从 `plantstand01 / 504 / fine / common / vs base` 开始。
4. 使用 **Both / Candidate / Control** 比较。在 Outliner 选中结果后使用 Frame Selected 聚焦。显示的是局部中心线，不是完整物体表面。
5. 切换样例前点击 **Withdraw saved comparison**。撤回删除未修改的导入对象，保留用户改动的工作副本和自行添加的对象。原始磁盘结果始终保留。

756 样例是失败敏感性对照；衣帽架 native 空输出也是原始未决结果。具体质量边界见 [G2 限定验收报告](G2-LIMITED-SYNTHETIC-ACCEPTANCE-2026-11-10.md)。

## 本地源码与输入附件

0.3.0 交付目录 `.runtime/deliveries/g3-photo-20261111-001/` 保留 `reproduction-inputs.zip`：2,244,892 字节，250 个成员，展开后 4,378,923 字节；SHA256 为 `4e13e727e51c7560533a185fdbd446c005083b35bad519a2563a192ac06d6450`。旁边的 `reproduction-inputs.manifest.json` 记录成员与外置依赖，SHA256 为 `2e5eaf6e1a74fcf760fbbf39f44868244644cec3a83e0d4837fc224fb05b08e6`。

它包含 0.3.0 绑定的项目源码、小型原图/标记/CAD/方法输入、环境声明及说明，不含 Python 环境、模型权重、GT 数据或正常计算结果。93 个已绑定的 DA3 安装源码/配置留在 `required_external_sources` 清单中，须由锁定版本的正常安装提供。0.4.0 附件在此基础上另含版本化宿主源码和 `scripts/prepare_photo_from_host.py`；精确清单见[0.4.0 发布草稿](RELEASE-0.4.0-DRAFT.md)。完整插件和 32 个查看样例仍使用单独的插件 ZIP；输入附件不是可直接安装的 Blender 插件。

需要审阅或恢复附件时，解压到**新的空项目目录**，保留包内相对路径，不覆盖现有工作区。冻结方法元数据已放在原协议所需的 `.runtime/experiments/…/method-freeze.json` 位置，无需手工搬入旧历史实验目录。准备外部 Python/DA3 依赖与本地 LARGE 权重后，加载环境脚本，并使用新的 document ID 和任务目录执行 prepare；包内参考 request/preparation 只供核对，不能提交为新任务。

附件完整性已在本机检查，但尚未在第二台机器安装运行。它是本地复现准备资料，未上传为公开下载，也不包含自有代码或模型的新增许可授权。

现已追加[只读交付预检与本机迁移证据](DELIVERY-PREFLIGHT-2026-11-11.md)：原样解压明确缺少 93 个 DA3 来源和一份权重；仅补这些依赖后，新目录准备和源码重建通过。该验证复用原 Python，没有执行新计算；附件也不包含完整 CI 源码树。外部安装与第二设备全链仍待单独验收。

## 配置外部计算环境

从项目根目录打开 PowerShell：

```powershell
. .\scripts\Enter-CreatorEnvironment.ps1
$env:PYTHONHASHSEED = '0'
(Resolve-Path .).Path
(Resolve-Path .\backends\da3\.venv\Scripts\python.exe).Path
```

把两个输出分别填入插件的 **Project root** 与 **Core Python**；这些设置必须是本机绝对路径。**Check configuration** 只检查路径，不启动模型，也不证明 CUDA 或全部依赖可用。

0.4.0 的照片准备及照片计算可以从普通桌面启动 Blender：新的固定 launcher 在外部子进程内设置项目缓存与临时目录，不修改 Blender 进程环境。项目内必须有匹配的 `scripts/prepare_photo_from_host.py`。旧 0.3.0 或旧保存输入任务仍应先加载上述环境，再从**同一 PowerShell 会话**启动 Blender，例如 `& $BlenderExe`；其中 `$BlenderExe` 为本机 Blender 可执行文件的绝对路径。

本版使用 `configs/models.lock.json` 的 `large` 条目及其固定上游提交。prepare 核对模型声明、大小和小文件；模型加载前由 `smoke_da3` 校验包括权重在内的完整文件 SHA。它使用本地模型并禁止 Hub 联网加载，不自动下载或替换权重。

## 准备照片任务

### 当前输入协议

这是保留现有方法条件的第一个输入版本，不是任意照片或自动目标识别入口。

| 输入 | 必需条件 |
| --- | --- |
| RGB | 恰好 5 张、有序且 view ID 不重复；每张原图 640×480、方向已规范化，记录实际文件 SHA256 |
| 标定 | 与冻结方法相同的公开尺寸参考/CAD；相机在运行时由照片中的 fixture 重新标定，不接收 GT 相机 |
| 目标 | 一段局部直杆的文字说明；两个视图各 3 个不同像素行上的显式 RGB 标记，共 6 个 |
| 标记绑定 | 每点包含 `view_id`、原图 `xy`、`uncertainty_xy_px=[0.5,0.5]` 及该 RGB 的 SHA256 |
| 搜索范围 | 固定屏幕范围：`guide_xyxy=[[319.5,20],[319.5,459]]`；本版没有自由裁剪或交互绘制 ROI |
| 方法 | 固定 source-aware 方法、DA3-LARGE-1.1、`process_res=504` 和 `strategy/baseline`；预选 `.0025` 或 `.005` 尺度 |
| 文档 | 当前 Blender 场景的 document ID；任务归属随请求绑定 |

RGB、CAD、marks 与 manifest 放在项目的 `data/inputs/` 中。JSON 内使用项目相对路径和小写 SHA256；代码会拒绝越界路径、字段缺失、错误校验和及额外结果字段。来源说明是输入声明，不能独立证明拍摄或标注过程；调用者不得用最终候选、GT 投影或评分答案生成标记。

manifest 为 `creator-photo-input-1`，完整字段如下：

| 字段 | 内容 |
| --- | --- |
| `input_id`、`case_id`、`target_request` | 新输入身份、任意有效案例 ID、局部目标描述；不使用案例白名单 |
| `frames` | 5 个 `{view_id, rgb, rgb_sha256, size_wh}`，顺序也是推理视图顺序 |
| `declared_cad`、`marks`、`method_freeze` | 各为 `{path, sha256}`；方法文件须匹配支持的冻结版本 |
| `roi` | `{"kind":"fixed_screen_band","guide_xyxy":[[319.5,20],[319.5,459]]}` |
| `process_res`、`model` | `504`、`"large"` |
| `provenance` | `{kind, source_note, independent_capture}`；kind 为 `existing_synthetic_integration_replay` 或 `user_capture`，前者须声明非独立采集 |

marks 为 `creator-photo-marks-1`，只包含 `schema`、同一 `case_id`、`source="explicit_rgb_annotation"`、`gt_used=false`、`method_outputs_used=false`、`source_note` 和六项 `anchors`。复用旧标记时，`source_note` 应交代原标记生成时的证据条件和当前回放用途，不能把已见对象写成盲测。

精确校验实现见 [输入协议](../scripts/g3_photo_inputs.py)；准备命令见 [prepare 入口](../scripts/prepare_photo_job.py)。当前本地集成回放 manifest 是 `data/inputs/g3-photo-replay-20261111-001/manifest.json`，使用已有合成 RGB 和原始标记、案例 ID 为 `photo-demo`。其小型输入和冻结方法已纳入上述本地源码与输入附件，但尚未公开发布；仅有普通 Git 检出且缺这些材料时，不能直接复现此命令。

### 在 0.4.0 面板生成新任务

在 **1. Prepare from photo manifest** 选择位于项目 `data/inputs/` 下的 manifest 文件和既定尺度，点击 **Prepare photo task**。首次使用自动建立当前场景的文档 ID；准备会在后台校验输入并写入全新任务目录，成功后自动填入 **Prepared task folder**。这一步不运行模型，也不导入结果；仍需单独点击运行。准备期间可用 **Cancel preparation** 取消。

准备完成后、运行前保存当前 `.blend`，让自动建立的文档 ID 持久保留；运行中不要 Save As。这只是 manifest 文件选择入口，没有照片拖入、自由 ROI 或交互标注工具。RGB、CAD 和六个点仍须按上述协议事先准备。新的外层来源收据绑定 0.4.0 宿主源码与 launcher；旧 worker 的来源验证范围保持原协议，不能把外层检查描述成旧 worker 已覆盖新代码。

### 旧版或 CLI 生成新任务

在 Blender 点击 **Copy offline document ID** 并保存 `.blend`。复制出的 ID 替换下面变量的占位值：

```powershell
. .\scripts\Enter-CreatorEnvironment.ps1
$env:PYTHONHASHSEED = '0'
$DocumentId = '<从当前Blender场景复制的ID>'
$NewJob = '.runtime/jobs/my-photo-session-001'
& .\backends\da3\.venv\Scripts\python.exe -B scripts/prepare_photo_job.py $NewJob `
  --manifest data/inputs/g3-photo-replay-20261111-001/manifest.json `
  --document-id $DocumentId --fraction .005
(Resolve-Path $NewJob).Path
```

使用其他符合条件的输入时替换 `--manifest`。prepare 不运行模型或拟合；它核对输入和源码，复制 `source_snapshot/`，再写入 `request.json`、`host-request.json` 与 `preparation.json`。输入缺项或绑定错误不会自动改用旧结果。

**一个任务目录只能准备和执行一次。** 调整输入、源码、配置或再次计算时使用新目录、新请求；保留旧目录，包括失败和取消证据。源码快照用于来源留存，当前运行和历史恢复还要求项目源码与请求绑定一致，不能随意改源码后继续旧任务。

## 在 Blender 执行、取消和导入

1. 在 **Prepared task folder** 填入 prepare 输出的任务目录绝对路径。
2. 点击 **Run prepared enhancement**。固定 runner 在独立进程完成 RGB 标定与 DA3，再生成 native 来源候选，以同批原始图像证据构造 common 读取上下文，经过准入与 unified 尾段形成结果；面板只轮询轻量状态，不在 Blender 中加载模型。
3. 运行中可点 **Cancel enhancement**。取消会请求停止，并在宽限期后终止所拥有的进程树。取消或失败的任务不能导入，也不能复用同一目录重跑。
4. 显示 `complete` 后，点击 **Import completed enhancement**。完成不会自动更改场景；存在当前比较时先撤回。
5. 使用 **Both / Candidate / Control** 比较与 **Withdraw saved comparison** 撤回，必要时保存 `.blend`。

0.4.0 还可在 Object Mode 点击 **Keep candidate copy**：将当前候选的求值网格（含修改器）按当前世界变换复制为独立网格，后续可直接编辑。撤回比较、保存重开或恢复后再次导入不会删除该接受副本；同一比较重复点击不会覆盖已有副本。空候选不能接受。接受仅表示用户保留几何，不提升 `UNASSESSED` 状态或产生质量签结。

运行期间避免切换文件、场景或 Save As。宿主上下文改变会解除旧任务归属，不能把迟到结果自动导入新文档。不要先用 CLI 执行一个目录后再在面板提交同一目录。

查看任务目录的 `status.json`、`completion.json`、`host.log` 和 `worker.log` 可定位阶段与原因。新任务正常结果仍标记 `UNASSESSED / G2_NOT_ACCEPTED_RESEARCH_ONLY`；本版没有自动质量评分。

## 保存后恢复任务

在原文档重开后，重新选择原 **Prepared task folder**，点击 **Restore completed photo task**。恢复核对文档、请求、完成收据、结果、当前方法源码及模型版本/文件大小，然后恢复“可显式导入”的状态；不会重新推理，也不会根据遗留 PID 接管旧进程。

恢复后仍需 **Import completed enhancement**。已有比较保留时无需再次导入；要换入另一结果，先按撤回规则处理当前工作副本。取消、失败、缺完成收据、错文档或版本/来源不匹配都会拒绝恢复。只有本版照片任务拥有这条恢复协议，旧保存输入任务仍沿用其原查看入口。

经 0.4.0 面板准备的任务还会核对 `desktop-preparation.json` 中当前已安装宿主全部 Python 源码与项目 launcher 的 SHA。换版宿主或修改 launcher 同样可能拒绝恢复，需保留匹配版本。旧 0.3.0 / CLI 准备的任务没有该 sidecar，继续使用原恢复协议。

恢复不是模型权重的再次完整哈希检查，也不重新核对整套大型中间产物。模型完整 SHA 在实际计算时验证；当前恢复主要证明可导入结果及其请求/版本绑定。第二设备、人工体验及更广泛的工程迁移仍需独立验证。

## 从源码构建本地包

当前本地源码已整理 `examples/acceptance/` 冻结样例目录，可以生成新的交付目录：

```powershell
. .\scripts\Enter-CreatorEnvironment.ps1
& .\backends\da3\.venv\Scripts\python.exe -B scripts/build_g3_workbench_addon.py `
  --examples examples/acceptance `
  --output .runtime/deliveries/my-workbench-build-001/creator_recon-0.4.0.zip
Get-FileHash .runtime/deliveries/my-workbench-build-001/creator_recon-0.4.0.zip -Algorithm SHA256
```

构建器核对样例 catalog 和每份样例 SHA、检查 Python 语法及 ZIP 成员，另写 `.build.json` 清单；它拒绝覆盖已有包。0.4.0 来源位于 `blender_addon_versions/0.4.0/creator_recon/`；旧 `blender_addon/creator_recon/` 和 0.3.0 构建器保持冻结。这不会重新生成样例、运行模型或改变 G2 结论。CI 配置已在本地增加 0.4.0 构建与准备边界测试，保留旧构建和历史恢复测试；尚未在远程目标提交运行验证。

正式发布前仍需整理可公开的源码/输入/方法文件、构建资料及其许可；当前说明不承诺 GitHub 下载、第二环境一键安装或全范围产品验收。
