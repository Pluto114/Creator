# 0.4.0 发布验收与后续操作手册

当前仅准备本地材料。用户明确选择先保持自有代码未授权、完成本地试用；本手册不授予提交、推送、tag、上传或改许可的权限。检查器没有这些执行能力，也不调用网络。原 0.4 源、旧 ZIP 和旧回执均保持冻结。

## 本地验收目录与生成顺序

由协调方指定一个新的物料目录，例如 `.runtime/deliveries/g3-prerelease-20261111-001/`。每次记录使用新文件名；不要覆盖旧失败、快照、报告或包。

1. 稳定新构建器、离线 CI runner、gate、测试、模板和两份本轮说明；一次性生成最终 `source-review.zip` 与 `source-review.manifest.json`。`provisional` 必须为 `false`。
2. 本轮将快照解到 `D:/Creator-release-verification/g3-prerelease-20261111-001/source`，放在原 Git 仓库之外以避免父 `.git` 暗依赖。CI 在此树执行，环境依赖由现有受控外部环境提供；输出放物料根下 `ci-checks/`。通用场景也可用物料根下 `source/`，但它仍必须是独立快照。CI 不改源码清单，清单中的 `ci_validated:false` 不追写，真实结果由独立 receipt 表达。
3. 原样复制两个冻结附件到物料目录。不得替换模型、运行旧 G2 大矩阵或修改包来使检查通过。
4. 从 `schemas/release-gate-0.4.0.template.json` 复制新的 `release-metadata.json`。将快照里的候选说明原样复制到物料根 `notes/RELEASE-CANDIDATE-0.4.0.md`；填实际文件的相对路径、字节数与 SHA、源码 `source_id` 与 manifest 自身 SHA。CI 失败或未完成时仍保留实际失败，不能填造 receipt。
5. 运行下面的 local 检查，再运行默认 public 检查，分别保存新报告。当前预期是本地技术材料可通过、公开发布因待决门槛拒绝。

metadata 中的物料引用相对于 `--material-root`，使用 `/` 分隔，不允许绝对路径、`..` 或链接逃逸。源码 manifest 内的 `archive`、`exclusions`、`git_status` 相对 manifest 所在目录解析，仍须留在物料根内并逐项核对 SHA/大小。`--source-root` 指向用于验收的快照解包目录，可以位于物料根之外；此时将两份说明按原字节复制到物料根并正确填写文档引用。模板中的 `null` 是有意留下的未完成项；模板本身不能通过本地验收。发行说明与限制文档内容必须在源码快照中，修改后需新快照和新验收。

```powershell
. .\scripts\Enter-CreatorEnvironment.ps1
$materialRoot = 'D:/Creator-newage/.runtime/deliveries/g3-prerelease-20261111-001'
$sourceRoot = 'D:/Creator-release-verification/g3-prerelease-20261111-001/source'
& .\.venv-tools\Scripts\python.exe -B .\scripts\check_release_gate.py `
  --metadata "$materialRoot/release-metadata.json" --material-root $materialRoot `
  --source-root $sourceRoot --mode local --report "$materialRoot/gate-local-001.json"
# public 为默认模式；当前待决状态应返回 1，不应把它当作待修复的测试失败。
& .\.venv-tools\Scripts\python.exe -B .\scripts\check_release_gate.py `
  --metadata "$materialRoot/release-metadata.json" --material-root $materialRoot `
  --source-root $sourceRoot --report "$materialRoot/gate-public-001.json"
```

| 返回码 / 字段 | 含义 |
| --- | --- |
| `2` / `local_materials_valid:false` | 输入、快照、文件散列或本地 CI 证据不完整/不一致；不能越过继续发布 |
| local 模式 `0` / `public_release_ready:false` | 本地材料核验通过，公开发布仍被未完成条件阻止 |
| public 模式 `1` | 本地有效，但许可、人工体验、第二设备、目标 CI、目标版本或显式授权缺项 |
| public 模式 `0` / `public_release_ready:true` | 所有声明和已绑定证据一致；仍不是执行许可的来源，也不表示已经上传成功 |

报告给出 `metadata_sha256`、`source_id`、`source_manifest_sha256` 和 `release_fingerprint`。后者绑定版本、快照、附件与说明文档；改任一项会使旧外部验收不再适用。

## CI 与外部验收接口

本地 CI 使用 `creator-release-ci-1`：`passed`、`suite_completed`、`offline` 必须为布尔 `true`；`source_id` 与 `source_manifest_sha256` 必须一致；`remaining_stage_ids` 必须为空。每个 `stages` 项须有非空 `id`、布尔通过、整数退出码 0、相对 receipt 目录的日志路径与真实 `log_sha256`。`artifacts` 的 `{path,bytes,sha256}` 也相对 receipt 目录，必须包含与发布附件相同的重建 add-on。`machine_id` 是稳定设备代号。缺检查、只写总 `passed:true` 或换用其他源码的旧 receipt 都不能通过。

许可/UX/第二设备/目标 CI/授权五项使用独立 JSON 文件，元数据中记录 `{status:"approved",evidence:{path,bytes,sha256}}`；尚未完成时必须保留 `pending` 与 `null`。统一证据字段如下，示例是格式说明，不是验收记录：

```json
{
  "schema": "creator-release-evidence-1",
  "kind": "human_ux",
  "passed": false,
  "source_id": "从已验收source manifest复制",
  "source_manifest_sha256": "实际manifest文件SHA256",
  "release_fingerprint": "gate报告中的本批物料标识",
  "recorded_at": "实际验收时间",
  "reviewer": "实际人员或审阅责任人",
  "scope": "实际完成项目及观察；保留失败和限制",
  "human_performed": false,
  "full_checklist_passed": false
}
```

| `kind` | 必填的附加条件 | 需要保留的实际证据 |
| --- | --- | --- |
| `licenses` | `decision:"authorize_distribution"`；`own_code`、`blender_host`、`materials`、`model_usage`、`third_party_notices` 均为 `resolved`；非空 `license_files` 引用列表 | 所有者真实决定、适用文件/用途范围、对应声明文本。当前保持未授权，不填通过 |
| `human_ux` | `human_performed:true`、`full_checklist_passed:true` | 人实际安装/启动、找面板、切换比较、接受/编辑、重复接受、撤回、保存重开和失败提示反馈；未完成或阻碍须保留 |
| `second_machine` | `independent_device:true`、`full_flow_passed:true`、不同于本地 CI 的 `machine_id` | 另一真实设备的环境来源、安装、准备/取消、完整计算/导入、编辑/撤回/重开回执；不能只证明复制文件成功 |
| `target_ci` | 与 publication 完全相同的 `target`、`target_tree_matches_source:true`、可核实的 HTTPS `run_url` | 最终目标 commit 的 CI 结果、源树对应关系与实际检查阶段；历史或本机 CI 不适用 |
| `authorization` | 相同 `target`、`explicit_owner_authorization:true`、`action:"commit_tag_upload"` | 所有者对该源码/附件和目标渠道明确授权的事实记录；本手册和工具输出不能代替它 |

`publication.target` 包含 HTTPS `repository`、40 位小写 Git `commit` 与 `tag:"v0.4.0"`。它与 tag/远程 CI 尚未确定时保留 `null`。检查器核对一致性而不鉴定自报身份或法律真伪，协调方须审阅原始证据，不能只改布尔值。

## 将来获得明确授权后的顺序

1. **先明确范围和许可。** 所有者确认源码/素材/模型使用边界与提交、目标仓库等具体权限。若需新增许可文本或调整打包，使用新产物与新快照；旧 0.4 不覆盖。先完成 local gate 及人测/第二设备/许可证据。
2. **提交用于审阅的精确候选。** 只有另有明确提交/推送授权时，按源码清单逐项检查工作树、暂存与差异；不用 `git add -A`。先确认快照与将提交的文件内容一致，再提交到明确的审阅分支。目标提交产生前无法拥有该提交的远程 CI，public gate 应继续拒绝；不得把这一阶段称为发布完成。
3. **绑定目标提交与远程 CI。** 对最终 commit 运行目标 CI，核对 source_id/源码树，保存真实运行 URL 与结果。填写目标 commit；所有者针对该最终目标的发布授权也须记录。重新填绑定证据，再运行 public gate。
4. **通过后才 tag 与上传。** 确认远程不存在冲突的 tag/版本和同名不同 SHA 附件；依据明确授权创建指向已验收 commit 的 tag，准备 Release 草稿，上传已绑定附件与校验和。人工审阅草稿中的未评测、依赖与已知限制后，按授权发布。
5. **发布后另做下载核实。** 从公开页面实际下载到新目录，逐项比较文件名、字节与 SHA，核对 tag/commit、发行说明和目标 CI URL；保存独立下载回执。下载失败或散列不同不得记录发布完成。

本轮不执行这些 Git/网络写动作，也不提供自动上传器。用户未来已给出的明确权限应按实际会话适用，不另造重复确认步骤；本轮“暂不授权”没有被这些预备说明撤销。

## 停止与回退

local gate 失败时停在原阶段，保留失败报告、源码与日志；修正后使用新目录/新编号，不追写旧通过结果。人工或第二机失败时按事实维持 pending；修改冻结 UI 需要新宿主版本。

提交之后发现问题，先保留证据与审阅分支，不自动 reset/clean 或改动用户文件。tag/草稿/上传任一步失败时停止后续步骤，记录远程实际状态；没有权限时不删除、不强推 tag。已公开内容若错误，先向所有者报告确切附件/哈希与影响，按明确授权撤下或标注问题，再用新版本/新附件修复，不能静默替换旧文件并沿用原签结。

记录按五键 `changed / actual_ran / source / outcome / unfinished` 保存于快照外。只有真正执行的发布及下载核验才计入发布工作；本文与工具完成不增加人工体验、第二设备或发布进度。
