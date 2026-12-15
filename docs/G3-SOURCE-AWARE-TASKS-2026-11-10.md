# G3 source-aware 保存输入任务 · 2026-11-10

**已将本轮 G2 新对象的保存输入接入现有 Blender 离线任务流程。** 两项真实任务完成后分别显式导入：衣帽架执行一次种子轴拟合，花架透传不拟合；两份完整结果图均与封存图精确一致。另一个相同衣帽架输入的新任务完成了实际取消覆盖，取消结果不可导入。

本轮复用 [0.2.0 插件 ZIP](../.runtime/deliveries/g3-acceptance-viewer-20261110-001/creator_recon-0.2.0.zip)，SHA256 `7dc70802a486c004f5a838a51e1dac13005aedd482b7fcd7f799c2668f251dd7`，插件源码及 ZIP 未改。新增的是 [输入恢复适配器](../scripts/g3_source_aware_axis_inputs.py) 和 [任务准备 CLI](../scripts/prepare_source_aware_axis_job.py)，继续使用原 `offline_axis_job` 与 `run_offline_axis_job.py`。没有改冻结算法、重新运行 G2 批次、调用重建模型、读取 GT 或重新评分。

## 使用步骤

1. 按[查看版说明](G3-ACCEPTANCE-VIEWER-2026-11-10.md)安装并启用 0.2.0。在 Creator 面板设置 **Core Python** 为 `D:/Creator-newage/backends/da3/.venv/Scripts/python.exe`，**Project root** 为 `D:/Creator-newage`。保存输入任务需要现有外部核心环境、源码和本批原输入产物；仅安装查看器 ZIP 不会提供这些文件。
2. 点击 **Copy offline document ID**，保存当前 BLEND。把复制值填入下面的 `$documentId`；不要使用本轮验证的固定文档 ID。任务准备在外部 PowerShell 中完成。

```powershell
Set-Location D:\Creator-newage
. .\scripts\Enter-CreatorEnvironment.ps1
$env:PYTHONHASHSEED = '0'
$documentId = '粘贴当前 Blender 文档 ID'

& .\backends\da3\.venv\Scripts\python.exe -B scripts/prepare_source_aware_axis_job.py `
  .runtime/jobs/my-source-aware-admitted-001 --document-id $documentId `
  --case coatstand01 --track strategy --variant baseline --fraction 0.005
```

3. 将 **Prepared task folder** 指向刚生成的新目录，点击 **Run prepared enhancement**。完成状态为 `complete` 时，场景仍不会自动变化；点击 **Import completed enhancement** 才导入。已有比较先用 **Withdraw saved comparison** 撤回，再导入新结果。使用 **Both / Candidate / Control** 比较本次计算与输入量化父图。
4. 要查看不拟合的透传路线，准备另一个全新目录，再按同样方式提交和显式导入：

```powershell
& .\backends\da3\.venv\Scripts\python.exe -B scripts/prepare_source_aware_axis_job.py `
  .runtime/jobs/my-source-aware-passthrough-001 --document-id $documentId `
  --case plantstand01 --track strategy --variant baseline --fraction 0.0025
```

5. 运行中点击 **Cancel enhancement** 请求停止。宿主继续沿用原进程归属与取消流程；取消结果不能导入。若任务已完成，就不构成一次取消验证。重新尝试应准备新目录，不手动改写已完成任务或添加取消标记。

每个任务目录只可启动一次，不要先在终端运行后再从面板提交。本轮已经执行的 `admitted`、`passthrough`、`cancel` 目录均是证据，不能再次提交。运行中切换场景、加载文件或 Save As 会改变任务上下文；原宿主文档归属规则继续适用。完整说明见[宿主任务文档](G3-HOST-TASKS-2026-11-05.md)。

入口固定为 **504、repeat 0**，可选择两个封存对象、parent/strategy 两轨、六个既有臂及 0.0025/0.005 两个尺度，共 48 个可选择输入槽。CLI 不提供任意照片、新对象或 756 输入；本轮实际计算验证的是下列两个代表槽，并非重新计算全部 48 槽。

## 输入恢复与来源绑定

来源为 `g2-limited-synthetic-acceptance-20261110-001`。normal SHA 为 `fcd4445442f5cd2c24cd597fd2ff324f896d02b9d0ae1dc5d26d27a457a7dcde`，plan SHA 为 `0fc47d3660c1f634fc3895d846a55aada4401c693fdbace72578e6fb5bd2cc2a`。

原 normal 是**包含最终 graph 的完整载体**。适配器读取并解码该文件后立即投影，只保留允许的原输入字段，丢弃最终 graph；计算入口使用 `pre_unified_graph` 与 `pre_admission_graph`。因此这里的准确表述是“最终图不作为计算输入”，不能声称完全未读取包含候选的文件。外层验证器在两个任务完成后才另取封存最终图作完整结果对照。

拟合分支按封存收据恢复原 seed 点、actual 点、packed mask、已选 assignment 和 RGB/context。相机需要原导出 float32 值，故仅从 `prediction.npz` 读取 `intrinsics`、`extrinsics` 两个小成员；不加载 depth、confidence、images 或基底点云，不读取 `native-flow.json`。恢复后核对原 `cameras_sha256`，再核对完整 `unified_input_binding` 与 route。预测归档只检查已封存大小及这些实际使用的相机内容，**未重新计算整个 NPZ 文件的 SHA**，收据明确记录此边界。透传分支不恢复数组或相机。

准备阶段对 G2 plan 中的 **116 个核心源文件**逐一核对 SHA。新增 CLI 与 adapter 不在旧 `job.sources` 清单中：CLI 将两者的源码 SHA 和完整 `source_receipt` 组成 provenance，计算摘要，把该摘要及完整 normal SHA 写入原请求的 `row_key`；`preparation.json` 另存 provenance、摘要与 request SHA。原请求绑定机制因此也绑定这些字符串，但旧 worker **不读取或重新验证 preparation.json，不重新读取原来源目录**；它校验原 sources 清单与编码后的方法输入。外层本轮验证明确检查 preparation → provenance 摘要 → row_key → request 的对应关系，不能把这描述成旧 worker 自动扩展了 sources 或 sidecar 校验。

两份新结果仍使用 `creator-live-review-1`，`gate_status=UNASSESSED`。本轮提供保存输入计算和一致性证据，不产生新质量评价，也不将已签 G2 限定合成结论自动授予每次新任务。

## 实际验证

本机 Blender **5.2.3 LTS** 在 D 盘隔离配置下安装同一发布 ZIP，通过真实宿主提交、轮询和显式导入流程。**提交与轮询**只读小型任务元数据，回执记录 12 次相关元数据打开；这个限制不外推到显式导入和验证，后者实际读取 result/review 及所需绑定文件。Blender 宿主不加载研究核心或模型依赖，实际计算在外部 Core Python。

| 任务 | 固定输入（均为 strategy、504、repeat 0） | 分支 | 实际种子轴拟合次数 | 结果 |
| --- | --- | --- | --- | --- |
| admitted | coatstand01 / baseline / 0.005 | admitted_seed | 1 | 完成不自动导入，随后显式绑定导入；完整 graph exact |
| passthrough | plantstand01 / baseline / 0.0025 | passthrough | 0 | 完成不自动导入，随后显式绑定导入；完整 graph exact |
| cancel | 另建 coatstand01 / baseline / 0.005 任务 | admitted_seed 输入 | 不据取消任务宣称完成拟合 | `cancellation.status=covered`，不可导入 |

两个完成结果的 `differing_paths=[]`，比较覆盖完整 graph 字段，并非只比较段端点。admitted 的结果文件 SHA 为 `eae8096524acbdaa72e276786890ea2faf05f15c8d8121337d33bb62077fce9a`；passthrough 为 `88714ce7981755ff342bd852d07b43cc64af1fe62299bd96b9eede3d99a44fce`。拟合结果状态为 `refit_admitted`，透传为 `full_stroke_passthrough`。

三个 prepare 的外层 wall 分别为 **5.448 秒、1.426 秒、4.351 秒**；对应 preparation 内部计时为 **4.389 秒、0.478 秒、3.422 秒**。本轮 Blender 验证外层 wall 为 **11.683 秒**，driver 内部 **11.247 秒**；这些嵌套计时不能相加。取消监督回执记录 `state=cancelled`、`exit_code=1`、`elapsed_seconds=1.1441926`，属于本次已覆盖的中止路径，没有成功导入资格。

这些数值包含准备、进程启动、宿主操作和绑定核对等相应开销，是本机本次操作耗时，不是独立算法性能或人工操作时间。准备阶段新增拟合、模型及搜索调用均为 0；运行阶段 admitted 的一次既有种子轴拟合如上保留，不能概括为全程“零拟合”。

这是后台真实宿主验证，`manual_ui_validation=false`，没有冒称人工鼠标面板验收或另一台机器复现。上一轮已覆盖查看器的保存重开、撤回和工作副本保护，本轮未重复该矩阵，也没有重新跑 G2 或扩大测试范围。

[实际 Blender 回执](../.runtime/work-logs/20261110-g3-source-aware-blender-001.json) · [admitted 准备收据](../.runtime/jobs/g3-source-aware-axis-20261110-001/admitted/preparation.json) · [passthrough 准备收据](../.runtime/jobs/g3-source-aware-axis-20261110-001/passthrough/preparation.json) · [cancel 准备收据](../.runtime/jobs/g3-source-aware-axis-20261110-001/cancel/preparation.json)

主验证回执 SHA256：`33e2fd615c23efe4f0e02b8f31552a1864cdb463693a1a09756b38dfdebbb854`。

本轮闭合的是 source-aware **保存输入的 unified 尾段**接入。照片/ROI 准备、完整 RGB/native 流水线任务入口、任务历史恢复、完整版本接受管理、人工交互验收和新环境复现仍有独立工作；现有导入、比较、撤回和取消能力继续复用。
