# Blender 统一种子轴任务

新任务入口把已准入种子轴、被拒原轴恢复和无需拟合的透传接到同一个保存输入流程。算法规则沿用已验证的两条路线；它仍不接受任意照片直接重建。

安装 [本轮 ZIP](../.runtime/deliveries/g3-unified-axis-20261105-001/creator_recon-g3-unified-axis-20261105-001.zip)，SHA256 `6f64614f74983171c402e6ed1956b498f10acbd42a6e3aae657e2bc1e919b9c7`。本版兼容旧任务侧文件格式，新任务自动走固定的新运行器。面板操作及取消、文档归属规则见[宿主说明](G3-HOST-TASKS-2026-11-05.md)；本页补充新的准备入口。

1. 在 Creator 面板配置 Core Python 和 `D:/Creator-newage` 项目根目录，点击 **Copy offline document ID**，保存 blend。
2. 在项目终端准备一个全新任务目录，替换下面文档 ID。示例选取 Aframe504 的已保存输入，不读取评分或已保存结果来构造候选。

```powershell
. .\scripts\Enter-CreatorEnvironment.ps1
& .\backends\da3\.venv\Scripts\python.exe -B scripts/prepare_offline_axis_job.py .runtime/jobs/my-unified-axis-001 --document-id "粘贴当前文档ID" --case aframe01 --resolution 504 --fraction 0.005
```

3. 将面板 **Prepared task folder** 指向新目录，点击 **Run prepared enhancement**。完成后点击 **Import completed enhancement**；完成本身不会修改场景。已有结果先撤回再导入。

任务仅可启动一次，不能先从终端执行再从面板提交。终端单独执行时使用 `scripts/run_offline_axis_job.py run <新任务目录>`。修改绑定源码后应重新准备新任务；不覆盖旧输入或结果。

## 输入、执行与边界

`unified_seed_axis.refine_graph` 强制携带原始准入前图和量化父图，检查原几何、选中读数、保留/清空字段、分支及完整输入摘要。两条拟合分支必须有原种子、实际点和局部相机/RGB上下文；透传不得夹带未使用数组。契约错误向上传播，不换另一算法掩盖失败。子算法完整结果保持原样。

`g2_unified_seed_inputs.py` 供开发批与离线准备共同使用：读取原正常输入和直接恢复收据，核对支持点/assignment/上下文，仅恢复原始输入。它不读取新方法参考输出、GT或评分，不重新运行扩张或模型。当前范围是冻结的 96 条 stage 输入，不是通用新案例准备。

新 request schema 为 `creator-offline-axis-request-1`，小型宿主 sidecar 为 `creator-offline-axis-host-1`，绑定方法 `unified-seed-axis-1`。宿主只接受固定的旧/new schema→runner 映射，任务文件不能提供任意脚本路径。大请求、数组和计算留在外部进程；旧Windows作业树与完成清单/最终导入绑定保持。

本轮为兼容性和运行接入工作，不新增精度结论。G2 仍有 chair504 四条历史 clean 损失、完整照片管线、独立实拍及 RGB gap 挑战等未完成项。任务历史/重启恢复、人工鼠标面板验收和新机器复现也未完成。结果仍标为研究、未验收。

## 实际宿主验证

9 项统一核心合同、7 项新任务合同和 1 项固定宿主路由合同通过。初版 8 项核心合同之后，只读审查发现透传可重绑定不一致 pregraph 的漏洞；补齐完整保留字段及被清空的 selected readout 配对后，最终 9 项通过，旧记录保留。

本机 Blender 5.2.3 LTS 完成 8 项聚焦检查：Aframe504 被拒恢复、Aframe756 已准入，两任务分别完成不自动导入、显式绑定导入、保存重开后结果保留且任务不恢复；另一个真实 worker 被取消并无法导入；提交/轮询只打开小型元数据。没有重跑旧 13 项生命周期矩阵，也没有冒称人工鼠标验收。[实际回执](../.runtime/work-logs/20261105-g3-unified-axis-blender-001.json)

两个完成任务的监督耗时分别为 19.461/19.659 秒，包含输入/源码校验和进程开销，并与开发批并行；不是独立性能基准。被拒恢复结果 SHA `f72a3a207ddc8b05fbd42a41bf6862ecaab2549af33a568d9d199f07893bfa33`；已准入结果 SHA 仍为 `6366db882d3bb44752db5775dab1abdb28b64772dc5c6ee9f3496979c4a309a8`。

额外通过真实 CLI 准备及监督执行一个 chair504/base/.005 透传任务：准备 4.821 秒，监督执行 1.212 秒。它补充验证 prepare CLI，而非新增几何方法对照。

可显式查看本轮[被拒恢复结果](../.runtime/jobs/g3-unified-axis-20261105-001/rejected/review.json)、[已准入结果](../.runtime/jobs/g3-unified-axis-20261105-001/admitted/review.json)和[保存的 Blender 文件](../.runtime/jobs/g3-unified-axis-20261105-001/unified-review.blend)。这些目录已经执行，不能再次提交；使用前述命令新建自己的任务。
