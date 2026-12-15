# G3 工作台入口与接受副本 · 2026-11-11

0.4.0 本轮目标是减少使用完整照片任务时的手工接线：在 Blender 选择现有输入 manifest，由独立进程准备任务；运行入口自行设置项目缓存环境；把选定候选保留为独立工作副本。它沿用 0.3.0 的冻结输入合同和计算方法，不新增质量评价或通用照片能力。

**本轮两个新增技术工作包已通过真实 Blender 集成验证，人工体验和第二设备验收仍未完成。** 旧 0.3.0 源码、任务、ZIP 和 G2 记录不覆盖；新宿主源码位于 `blender_addon_versions/0.4.0/creator_recon/`。

## 输入与安装边界

仍需要配置外部 **Core Python** 和 **Project root**，以及一个满足协议的 manifest。输入是五张有序 640×480 原图、既定公开尺寸参考/CAD、两个视图各三个显式 RGB 标记、固定屏幕搜索范围、DA3-LARGE-1.1/504。输入字段详情见[复现说明](REPRODUCE.md)。本版的文件选择不是自由照片标注器，也没有交互绘制 ROI。

同一 Blender 会话只启用一个版本的 `creator_recon`。安装前保存工程；旧 0.3.0 包保留用于原版本复核。新宿主不把模型装入 Blender，不自动安装或下载 Python/模型依赖。

## 准备、运行与接受

1. 在插件首选项或 Creator 面板配置 **Core Python** 和 **Project root**。使用现有外部环境，无需为此宿主入口先打开 PowerShell 加载环境。
2. 在 **Photo manifest** 选择项目 `data/inputs/` 下符合协议的输入清单。在 **Readout scale** 选择 `Coarse (0.005)` 或 `Fine (0.0025)`；这是冻结读数尺度，不是精度保证。
3. 点击 **Prepare photo task**。外部进程验证输入，自动绑定当前工程的 document ID，并使用全新任务目录。保存 `.blend` 以保留该身份。运行时可点击 **Cancel preparation**。
4. 准备成功自动填写 **Prepared task folder**，仍须点击 **Run prepared enhancement** 才开始计算。准备过程不推理、不自动导入或更改比较场景。
5. 正常完成后点击 **Import completed enhancement**，再使用 **Both / Candidate / Control** 比较。保存后重开可用 **Restore completed photo task** 恢复已完成任务，再明确导入；恢复不重夺遗留 PID。
6. 如需保留当前候选，切回 Object Mode，点击 **Keep candidate copy**。可继续编辑该副本并保存工程。完成比较后可以撤回比较对象。

**Keep candidate copy** 保存的是当前候选的可见求值网格快照，使用独立 collection 和 mesh，不与原候选共享可编辑网格。当前实现对同一 review 重复点击会保留已有副本，不覆盖后续编辑；空候选拒绝。原 base 与比较对象保留，撤回仍按既有规则删除未编辑的比较对象、保留用户编辑；独立接受副本不会被撤回删除。该操作不复制编辑历史、修改器栈或整个场景，也不改变冻结计算文件。

“接受候选”表示用户决定保留几何，不能把 `UNASSESSED` 改为质量合格。失败或取消的准备记录保留；再次准备创建新目录，不能把半成品重用成成功任务。切换文档会分离准备状态，并终止仍归本进程拥有的准备进程；已绑定其他文档的任务不能直接改绑执行。版本不匹配保留原记录并拒绝恢复，不静默重跑。这里描述的是实现约定，实际通过范围见验证节。

## 运行环境与来源边界

固定启动器 `scripts/prepare_photo_from_host.py` 为外部准备/计算进程设置项目内缓存和临时目录，使用与 `Enter-CreatorEnvironment.ps1` 对应的缓存映射。环境设置只作用于拥有的子进程链，不修改 Blender 的父环境，不安装依赖。本轮从清除项目缓存变量、`PYTHONHASHSEED` 和 `PYTHONPATH` 的 Blender 进程完成了准备与计算，未继承项目环境。它不替代新机器安装验证，原 CLI 路线仍遵守其环境加载要求。

新增工作台、启动器与准备流程使用外层来源记录：`.runtime/preparations/<operation>/request.json` 绑定操作、文档、manifest SHA、helper SHA 与安装宿主源码；新任务的 `desktop-preparation.json` 连接外层操作和旧计算请求；计算启动生成 `desktop-launch.json`。新宿主在计算、恢复和导入入口检查外层记录。

既有 `host-request.json` 负责原任务 dispatch 身份，旧计算请求仍绑定既有算法、输入和模型。冻结 worker 不读取新的 sidecar，不能将外层记录称为旧 worker 自动扩展的源码证明。来源版本一致性也不代表质量验收。

## 验证状态

已核对本轮以下回执，主验证从新 ZIP 安装到隔离的真实 Blender 5.2.3 LTS，使用已有合成 RGB 与既有推理前标记进行一次全链重放。它没有新增盲测样本，也没有测试实拍泛化。

| 实际检查 | 结果与边界 | 回执 |
| --- | --- | --- |
| 准备控制器针对检查 | 5 项 stdlib 测试通过，涵盖准备/计算分离、取消与文档分离、终态篡改、固定 runner 与 sidecar 拒绝、缓存环境边界；相关 Ruff、stdlib 导入、helper 帮助入口通过；没有模型运行 | `.runtime/work-logs/20261111-g3-workbench-bridge-static-001.json` |
| 真实 Blender 5.2.3 LTS 边界检查 | 3 项通过：空候选拒绝且无新增几何泄漏、带修改器和变换的候选快照独立且不重复变换、面板 draw 使用真实 RNA 暴露新操作；约 10.96 秒，无模型/GT/评分 | `.runtime/work-logs/20261111-g3-workbench-ui-edges-001.json` |
| 旧版本完整性 | 0.3.0 的 20 个源文件逐项与原 ZIP 比较一致；新 0.4 源 Ruff/AST 通过 | `.runtime/work-logs/20261111-g3-workbench-ui-main-001.json` |
| 新 ZIP | 已核对 69,060 字节、58 个成员、32 个冻结样例、SHA256 与无成员路径越界 | [发布草稿](RELEASE-0.4.0-DRAFT.md) |
| 真实 Blender 完整工作台流程 | 清除继承项目环境后，manifest 准备自动绑定文档且不计算；明确执行全链计算、导入、接受与编辑副本、重复接受不覆盖、撤回、保存重开和历史恢复均通过；另一次准备取消后不可运行 | `.runtime/work-logs/20261111-g3-workbench-blender-001.json` |
| 正常输出与冻结来源 | 12 行新读数 + 12 行 parent 记录，0 执行错误、1 次模型调用、无 GT/评分，仍 `UNASSESSED`；301 项当前源及快照、88 项产物大小与 SHA 核对通过 | `.runtime/work-logs/20261111-g3-workbench-summary-001.json` |

主验证约 343.70 秒，supervisor 约 323.63 秒，正常计算约 304.65 秒；其中 RGB 标定 28.58 秒、DA3 阶段 67.54 秒、几何流程 199.21 秒。这是本机一次运行，不是稳定性能承诺。正常任务为 `.runtime/jobs/workbench-a54ab8be9bb9401aa6518b3c083ba409/`，独立取消准备为 `.runtime/preparations/beee20a9c4904b08bdf6b3396b04d43a/`。

主回执 SHA256：`3f14aac1de17c26c9a2648da8419520ca7f5c913d3fc9696803a01e4f14f5715`；摘要 SHA256：`df5a81cc8098b2c65d23e74e0200e9a81f7adab4d461a8fc0b7949724e41e771`。任务请求 SHA256：`6946e49486e378e5a270fd8a9be7ab562589a75299038bdb0bd7b59527382245`；正常记录 SHA256：`93f0b13fcecb2f6e22358ee8110ed6823b24e74115564d781b8f1e08771febe8`。

面板检查使用记录布局，未渲染像素。鼠标工具两次遇到内核资源路径错误，本轮没有鼠标操作验证或真实人类体验签结；后台宿主的真实流程通过不替代这项验收。

一次真实 DeepSeek 协作仅审阅四份批准快照，提出状态边界与短文案；任务 `g3-workbench-boundaries-20261111-001` 正常退出，耗时 149.139 秒。Codex 独立核验合同、输入及输出 SHA、文件清单和会话后，对建议作编辑修正，未直接照搬其 PowerShell 前置、来源收据或撤回语义。该助手没有执行测试、模型或 GT/评分。原始回执与审阅保留在 `D:/deepseek/collaboration/runs/g3-workbench-boundaries-20261111-001/`；Harness 的单条 permission-preset warning 也保留，未改配置或权限。

## 进度与未完成项

本轮采用[固定进度估计表](PROGRESS-2026-11-11-03.md)。新宿主准备入口和接受副本两项真实验收已通过，G3 从约 70% 计到约 80%；整体权重计算由约 90% 到约 93.3%，对外报告 **整体约 90–95%、G3 约 80%**。

人类使用体验、真实第二设备/干净目标环境复现及正式发布/许可决定仍是独立收尾项。实拍泛化和完整物体拓扑未验证。0.4.0 不修改 756 失败、native 未决/分段、端点残差等历史研究结论。

[0.3.0 技术报告](G3-PHOTO-TASKS-2026-11-11.md) · [本轮发布草稿](RELEASE-0.4.0-DRAFT.md) · [G2 限定签结](G2-LIMITED-SYNTHETIC-ACCEPTANCE-2026-11-10.md)
