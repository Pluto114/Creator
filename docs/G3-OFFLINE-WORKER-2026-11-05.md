# 保存输入的离线增强任务

本轮已完成从保存的量化父图、种子、实际点与相机/RGB 上下文到独立进程计算、完成清单、Blender 显式导入的工程闭环。核心仍为 `live-seed-axis-1`，没有改变拟合、准入、短孔或候选选择规则，没有新增精度结论。G2 正式验收仍未通过。

## 本机可用入口

- [准备任务](../scripts/prepare_offline_seed_job.py)：读取 11/05 冻结正常输入计划，恢复指定行，生成新的独立任务目录。
- [运行任务](../scripts/run_offline_seed_job.py)：`run` 监督独立 worker，仅在退出成功且文件校验通过后发布 `completion.json`。
- [任务协议](../experiments/src/creator_eval/offline_seed_job.py)：严格 JSON 加 numeric/boolean NPY；显式保留 tuple、数组类型/形状、缺失浮点槽和 None。拒绝 pickle/object 数组。普通有限 JSON 子树紧凑保存，避免大型原始检测记录逐元素包装。
- [Windows 进程归属](../reconstruction/src/creator_recon/infrastructure/process_supervisor.py)：挂起创建，加入 Job Object 后恢复，关闭归属句柄终止后代，参数数组启动且日志重定向。当前实现只支持 Windows。
- [插件 ZIP](../.runtime/deliveries/g3-offline-worker-20261105-001/creator_recon-g3-offline-worker-20261105-001.zip)：SHA256 `31c79945430505bdee29c7276ee65407f85bc81ca3b2c36d0966c4f2ab09304b`。

此处是外部命令行增强、Blender 手动导入。面板没有提交/取消按钮，也没有照片重建入口。`creator run/case` 仍是原来的拒绝骨架；不能把新脚本描述为通用 CLI 已打通。

## 使用

安装本轮 ZIP 后，在 Blender 的 Creator 面板选择 **Copy offline document ID**，保存当前 blend。将复制的 ID 用作下列 `--document-id`。这是该场景的持久标识；克隆 blend/场景会继承自定义属性，不把此标识当作防伪认证或克隆检测。

```powershell
Set-Location D:\Creator-newage
. .\scripts\Enter-CreatorEnvironment.ps1
& .\backends\da3\.venv\Scripts\python.exe -B scripts/prepare_offline_seed_job.py `
  .runtime/jobs/my-new-offline-job --document-id '粘贴当前文档ID' `
  --case aframe01 --resolution 756 --fraction 0.005
& .\backends\da3\.venv\Scripts\python.exe -B scripts/run_offline_seed_job.py `
  run .runtime/jobs/my-new-offline-job
```

任务目录必须尚不存在。运行中按 Ctrl+C，或由另一个终端在该任务目录新建 `cancel.request`，请求取消。worker 在加载后、计算后检查；监督进程给 1 秒宽限，再终止自己拥有的作业树。此版本不在核心内部插入更细的协作取消点。不要在已完成任务上再创建取消标记；导入端会保守拒绝带该标记的目录。

完成后在相同 Blender 文档选择 **Import saved research comparison**，打开任务目录中的 `review.json`。保留同目录的 `request.json`、`result.json`、`completion.json`；它们参与绑定检查。失败、取消、缺完成清单、摘要不符、文档 ID 不符均不能导入。不会自动把后台结果加入场景。

任务输入摘要用于一致性检查，不是签名或不可信进程的系统沙箱。生产级请求分发、任意照片输入、机器迁移、完整任务 UI、重启恢复与版本管理仍待实现。

## 实际证据

1. **9 项任务合同通过**，最终运行 9.869 秒；覆盖真实 worker 与直接核心计算一致、dtype/shape/NaN/tuple 往返、110 万元素紧凑 JSON、输入破坏、失败/旁路/取消、重复启动、未完成与跨文档拒绝。Windows 实测包含后代进程在强制终止、归属句柄关闭、宿主被终止时退出。
2. 6 项既有查看格式合同、8 项既有核心合同通过；改动范围 Ruff 与 diff whitespace 检查通过。没有全仓回归。
3. 单次真实工程样例为 `legacy / aframe01 / 756 / base / 0.005`。输入恢复 29.414 秒，监督任务 8.246 秒；请求 JSON 16,832,436 字节。拟合、RGB 裁剪、准入、短孔、选择各一次，选择 seed，输出 3 段。完成后才读参考正常结果，完整图（含 live 收据）精确一致。
4. 正常参考是 `g2-live-seed-axis-dev-20261105-002/normal.json`，SHA256 `a3f5b129687a2dbbeff4b48b7e3b959aaae64ab0164df5b7c61519a8d17d3999`。本轮 [任务002](../.runtime/jobs/g3-offline-seed-20261105-002/completion.json) 结果 SHA256 `6366db882d3bb44752db5775dab1abdb28b64772dc5c6ee9f3496979c4a309a8`，比较记录在同目录 `comparison.json`。没有读 GT/评分，没有新增模型调用。
5. 本机 Blender 5.2.3 LTS 使用独立 profile 安装新 ZIP；错误文档拒绝、完成结果导入、对照切换、保存、另一个进程重开、撤回和新文档拒绝全部通过。[保存回执](../.runtime/work-logs/20261105-g3-offline-blender-save-001.json)、[重开回执](../.runtime/work-logs/20261105-g3-offline-blender-reopen-001.json)。没有人工鼠标面板检查或新机器复现。

这是一个保存输入的工程样例，不是新的 50/96 条算法评价、独立对象测试或照片全流程实验。原核心与阈值未改，未重算上一轮完整批次和旧 controls。

## 失败及助手

首次真实任务001在输入导出时因普通检测记录触发百万节点预算而失败；尚未写出 request，不可导入。失败日志、部分数组及失败版本 codec 在原目录保留。修复采用紧凑普通 JSON 子树，没有去掉数组/文件预算或缺失值检查；新增规模反例在原有合同内验证，另建任务002成功。

物理 DeepSeek 真实调用一次：`g3-worker-input-review-20261105-001`。只读一份核心快照，交付序列化接口审查和本人日志，未执行命令或测试。主代理核验后接受，纠正一处字段简称：结果实际为 `input_binding`，不是 `binding`。总览为 `D:/deepseek/collaboration/WORK_LOG.md`，独立验收为该任务 `runs/.../review.json`。本轮源码、运行和 Blender 验证均由 Codex 完成。

Windows 机制依据：[Microsoft Job Objects](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects)、[AssignProcessToJobObject](https://learn.microsoft.com/en-us/windows/win32/api/jobapi2/nf-jobapi2-assignprocesstojobobject)。本轮结论以实际合同和回执为准。
