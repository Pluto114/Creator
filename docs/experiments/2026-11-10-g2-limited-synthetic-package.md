# G2 限定合成验收证据包

本包用于复核两个新合成对象 `coatstand01`、`plantstand01` 的冻结方法、输入、144 行正常输出、264 个适用评分槽、504 两次输出重复性和最终结论。它不是实拍数据验收，也不是完整安装包；包成员完整不等于算法通过。最终结论以主任务指定的结论文档为准，旧质量门和严格 trace 结论不由打包器改写。

## 生成与检查

主任务完成全部正常输出、评价封存以及最终结论文档后，才运行以下命令。`--evaluation-sha256` 必须填写本轮封存评价的真实 SHA，`--conclusion` 可接收最终报告及 handoff 多个仓库相对路径。`--output` 必须是 D 盘全新目录；脚本不会覆盖、重跑推理或评分。

```powershell
. .\scripts\Enter-CreatorEnvironment.ps1
$env:PYTHONHASHSEED = '0'
& .\backends\da3\.venv\Scripts\python.exe -B .\scripts\package_g2_limited_synthetic_acceptance.py build --output D:/Creator-newage/.runtime/deliveries/g2-limited-synthetic-acceptance-20261110-001 --evaluation-sha256 <sealed-evaluation-sha256> --conclusion <final-report-relative-path> <handoff-relative-path>
```

脚本先核对完整正常/评价/重复性封存及六个成功 worker 的收据，之后才复制 GT 域文件。它不调用 runner 的完整验证器，避免再次读取大预测和点云；正常执行到评价的完整验证由既有 runner/evaluator 负责。本包额外检查包含文件的字节、SHA 和路径，以及外部文件的存在和大小。

```powershell
& .\backends\da3\.venv\Scripts\python.exe -B .\scripts\package_g2_limited_synthetic_acceptance.py verify --output D:/Creator-newage/.runtime/deliveries/g2-limited-synthetic-acceptance-20261110-001
```

独立 `verify` 仅校验包内清单、成员大小和 SHA，不访问外部模型/产物，不调用模型或评价。构建会自动进行这一次成员完整性检查，无需在原机器额外重复。失败保留部分目录和 `package-failed.json`，不会把它视作完成包。

## 内容与边界

`package-complete.json` 绑定 `package-manifest.json`；后者列出每个包内成员的仓库相对路径、大小、SHA 和角色，以及未复制的大产物收据。成员路径保留原目录结构。

- 本批 `source_snapshot`、方法预冻结记录、协议、配置和环境版本；生产者冻结源码与生成记录。
- 十张输入 RGB、公开参考 CAD、参考图案、独立于方法输出记录的视觉标记及来源元数据。
- 已完成评价使用的 GT 声明、目标几何和生成产物；它们仅属于评价域，不是正常方法输入。
- 总体、批次、worker 正常结果；完整评价、重复性记录、监督日志、绑定收据和主任务给定的最终结论文档。
- 本打包脚本及说明，标记为运行完成后新增交付工具，不冒充方法预冻结源码。

模型权重、worker 的 `native-flow.json`、预测数组和点云不复制。外部清单保留原路径、字节数和已有 SHA 的来源，并明确 `content_rehashed_by_packager=false`。native-flow 字节数来自打包时 stat，SHA 来自生成时已封存的绑定；打包器不重新扫描其内容。模型的固定版本和依赖版本保存在 `plan.json`、`environment.json` 及模型元数据中，运行时/Blender/CUDA/依赖和模型权重须另行提供。

复核现有质量结果可直接阅读包内 normal/evaluation/repeatability。若要恢复既有 runner 的完整产物验证，还需按外部清单补齐原模型/中间产物，并自行校验这些外部文件。重新推理属于新的复现活动，应使用独立干净工作区，按本批 source_snapshot 恢复原相对源码、环境及允许输入，再执行冻结的 prepare → normal → evaluate；原 run 使用固定 ID 且禁止覆盖/恢复，不能在证据包或原封存目录直接重跑。生产者快照单独保存，不应覆盖方法快照。GT 域始终留在正常方法允许列表之外。
