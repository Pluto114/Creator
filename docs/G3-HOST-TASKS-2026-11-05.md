# Blender 保存输入任务面板

本轮将已有离线 worker 接入 Blender：从面板提交已准备任务、取消、查看状态，并显式导入已完成结果。加载文件、切换场景、禁用插件和退出会释放该宿主拥有的进程树。核心算法仍是 `live-seed-axis-1`，没有新增准确率结论。

## 安装和使用

安装 [最终 ZIP](../.runtime/deliveries/g3-host-tasks-20261105-002/creator_recon-g3-host-tasks-20261105-002.zip)，SHA256 `1b9147cda9ca9af53db76785cf7260fa5b9645990dae9765e8e300ca6a3edf7d`。在 Creator 面板配置外部 Core Python 与项目根目录。Blender 不加载研究核心或模型包。

1. 点击 **Copy offline document ID**，保存 blend。若当前文件中复制的场景共用 ID，此操作会为当前场景生成新 ID。
2. 在外部终端按 [任务准备说明](G3-OFFLINE-WORKER-2026-11-05.md) 生成新任务目录，`--document-id` 使用复制值。准备仍由外部脚本完成；目前只支持已有冻结输入计划中的指定行。
3. 在 **Prepared task folder** 选择该目录，点击 **Run prepared enhancement**。面板显示 running、cancelling、complete、cancelled、failed 或 detached。
4. 需要停止时点击 **Cancel enhancement**。任务完成后点击 **Import completed enhancement**；完成不会自动改动场景。已有导入结果须先撤回。

不要先从终端运行同一目录再点击提交；任务只能启动一次。任务输入绑定代码摘要，代码改动后必须新建任务。旧已完成结果仍可通过手动保存结果入口显式查看，但活动任务按钮只接受本次会话、当前场景及提交时的任务身份。

## 生命周期和边界

- `host-request.json` 只有 schema、job ID、document ID 和 request SHA。宿主读取它及至多16 KiB的完成状态；完整请求校验、数组加载与计算都在外部进程。
- Blender 持有外层 Windows Job Object；原监督者持有内层作业，worker 为其后代。参数数组启动、隐藏终端、日志写文件。宿主取消先请求停止，2秒后可关闭外层归属句柄；UI回调不等待进程退出。
- 完成须有退出成功、正确的任务/文档/请求身份与完整清单。每次完成后轮询会重新检查小清单；最终导入再次绑定提交身份、输入摘要与结果摘要，不能用同文档另一套有效产物替换。
- 文件加载前清理任务和定时器；运行中场景或文件路径变化会解除归属。完成后切换文档也不能使用旧活动任务按钮导入。保存为另一文件会改变上下文，运行中应避免 Save As。
- 手动导入 live 结果同样拒绝当前文件内重复的场景文档 ID。跨文件复制 blend 会继承持久 ID；手动选择旧产物是显式离线查看，不是克隆检测或认证。
- 强制关闭/切换产生的未完成目录可能没有 `completion.json`，绝不补造成功清单。迟到取消与完成发布竞争时，带取消标记的产物保守拒绝导入；用户可查看 host.log/worker.log。
- 注册中途失败会撤销本次安装的属性、类和生命周期回调。正常退出使用 atexit，异常进程退出另由非继承 Job handle 的关闭语义清理后代。

当前仅 Windows。尚未实现照片全流程、任务历史/重启恢复、通用新案例准备、完整算法版本管理、跨机器复现和人工鼠标面板验收。`creator run/case` 依然是旧拒绝骨架，不宣称已变成通用 CLI。

## 实际验证

最终版本共有24项相关合同通过：本地 Codex 助手执行9项控制器合同（0.327秒）；主代理执行9项 worker/序列化/最终导入合同（11.000秒）及6项原查看格式合同（0.089秒）。范围内 Ruff 与 diff whitespace 检查通过，没有全仓回归。

本机 Blender 5.2.3 LTS 真实运行13项生命周期检查：完成不自动导入、最终身份错误拒绝、真实 worker 显式导入、迟到取消不破坏已完成结果、真实取消、场景切换清理、重复ID拒绝、手动入口同样拒绝、load_pre 清理、禁用清理、注册失败回滚、重新启用单一回调，以及提交/轮询只读小元数据。后台验证显式调用已注册定时器函数，不冒称人工鼠标操作或GUI定时器调度性能。

另一个独立 Blender 进程在 worker 已启动后退出。外部观察确认 worker PID 不再存在，且未产生完成清单。[生命周期回执](../.runtime/work-logs/20261105-g3-host-blender-lifecycle-002.json) · [退出回执](../.runtime/work-logs/20261105-g3-host-blender-exit-002.json)

正常任务仍使用 `legacy / aframe01 / 756 / base / 0.005`。本轮首次恢复44.474秒；最终轮复用已核验的同一输入数组，重新绑定当前协议源，未重复恢复。最终监督运行11.008秒，结果SHA仍为 `6366db882d3bb44752db5775dab1abdb28b64772dc5c6ee9f3496979c4a309a8`，与上一轮完整算法结果一致。取消用例来自相同正常输入的单次任务副本；没有新重建模型、GT访问或新评分。时间含宿主/进程与校验开销，不是算法性能基准。

最初ZIP001的11项检查通过；审查进一步发现最终身份绑定和注册回滚缺口后，形成ZIP002及新任务目录，最终13项检查和退出检查通过。保留001产物，不把增强后的验证结果写回旧版本。没有重跑50/96配置算法评价。

## 协作

物理 DeepSeek 任务 `g3-host-lifecycle-review-20261105-001` 只读上一版监督器快照，交付生命周期审查及工作日志；没有运行测试。主代理接受其完成清单/取消竞态分析，并纠正 worker 文件存在检查不能证明OS归属、缺键访问时点及轮询预算表述。另一个本地 Codex 助手实现纯标准库控制器并执行9项合同；只读审查助手发现的公共导入及注册回滚问题已修复。原始回执和独立验收保留于 `D:/deepseek/collaboration/runs/`。

依据：[Blender handlers](https://docs.blender.org/api/current/bpy.app.handlers.html)、[Blender timers](https://docs.blender.org/api/5.0/bpy.app.timers.html)。实际能力以本轮回执为准。
