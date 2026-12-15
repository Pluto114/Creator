# 0.4.0 公开发布就绪审计 · 2026-11-11

**结论：按用户本轮决定，先保持自有代码未授权，完成本地试用，暂缓公开发布。** 本机工作台流程已验证，可以继续既定本地试用和验收；未来公开发布仍有自有代码许可、素材公开范围、DA3-LARGE-1.1 许可冲突、最终 Git 提交与目标 CI/下载核实等条件。本报告只核对实际文件和公开许可来源，没有选择许可证、安装依赖、运行测试/模型、读取 GT、暂存、提交或发布。下文许可条目是未来分发条件，不作为当前本地试用的新增阻断。

审计根目录为 `D:/Creator-newage`，基准 HEAD 为 `ad511dcaf0b9dcc6c4038ce534c11deb19c6650d`。冻结来源、旧失败、旧包与旧日志不修改。本报告不把资料整理记作发布完成；整体估计维持约 **90–95%，G3 约 80%**，以[既定进度基准](PROGRESS-2026-11-11-03.md)为准。

## 实际交付物及边界

| 已存在的本地文件 | 实际内容 | 公开发布缺口 |
| --- | --- | --- |
| `.runtime/deliveries/g3-workbench-20261111-001/creator_recon-0.4.0.zip` | 69,060 字节、58 成员：25 个宿主 Python 文件、catalog 与 32 个冻结比较样例 | ZIP 内没有 `LICENSE` / `NOTICE` / `COPYING` 或第三方声明；没有模型或外部环境 |
| 同目录 `creator_recon-0.4.0.build.json` | 每个包成员的路径、大小与 SHA，绑定真实新宿主包 | 证明本地产物来源，不能替代源提交、许可或公开下载验证 |
| 同目录 `reproduction-inputs.zip` | 2,312,200 字节、282 成员；原 250 成员原样保留，增加 30 个 0.4 来源与 2 份新元数据 | 未包含完整 CI 源树、新报告、93 个已安装 DA3 源、Python 环境或权重；也没有许可/NOTICE 文件 |
| 同目录 `reproduction-inputs.manifest.json` | 281 个 payload 文件的具体清单，加内部自描述清单后为 282 个 ZIP 成员；另列 93 个外部来源 | 文件清单存在不授予再分发权，也不证明第二设备复现 |

宿主 ZIP SHA256：`8a2fdd7cd9773c171461c9b4bd4fa38a5d9a08fbcba2f513d73b4f2664682b0b`。复现 ZIP SHA256：`15c5aec3b3835cc5605d9440fb22007cc217fb498b724ba17d306bbe7ef5f0d6`。复现清单 SHA256：`a2c2f7db299b5f0cfff543381ea0ef043ada9d60c37d5f8341b96a0bcfc791f6`。

这两个 ZIP 保留为冻结证据。当前构建脚本 `scripts/build_g3_workbench_addon.py` 只收集 `.py` 与 catalog 指定样例，因此以后在仓库根目录添加许可证，也不会自动进入现有打包逻辑。获得许可决定后，需要单独准备带明确许可材料的新交付物并重新绑定版本，不能覆写这两个旧 ZIP 后沿用原验证结论。

## 候选文件与 Git 闭包

发布候选从实际包的来源清单出发：复现 payload 中的仓库文件、`examples/acceptance/` 的 34 个源文件、25 个 0.4 宿主文件、当前说明/构建入口及本轮外部验收工具。最终直接候选共 **339 项**，逐项路径、Git 状态、大小、SHA 与纳入原因在[本地审计清单](../.runtime/work-logs/20261111-g3-delivery-release-inventory-002.json)；清单 SHA256 为 `1bb44599c04fcf5ef52162f4cfc428aa491e498c6fb1533884194b8231cf2821`。本报告自身最终 SHA 单独记入五键日志，避免清单自指。这是审阅清单，不是 `git add` 指令。

| 直接候选 Git 状态 | 数量 | 含义 |
| --- | ---: | --- |
| 已跟踪且未改动 | 182 | 当前工作树与已跟踪状态对应 |
| 已跟踪但本地修改 | 8 | 仍需逐项审阅并确定最终提交内容 |
| 未跟踪 | 138 | 包括 0.4 宿主及相关新增来源，尚未进入 HEAD |
| 被忽略、由附件提供 | 11 | 方法冻结记录、8 份照片输入/CAD/manifest/标记文件、2 份模型卡/配置；不自动入 Git |
| 本地缺失 | 0 | 只表示以上候选实际存在，不表示发布条件全部满足 |

同一快照的全仓库为 1,222 个 tracked 文件、605 个非忽略 untracked 文件、10 个已跟踪修改文件；暂存区和本地 tag 清单均为空。未跟踪总数远大于本轮直接候选，不能 `git add -A`。上述是固定审计时点，不推断远程仓库状态。

固定的 0.4 新增源码共有 30 个：`blender_addon_versions/0.4.0/creator_recon/` 下 25 个 Python 文件，以及以下 5 个文件。它们的逐项路径和 SHA 已在复现清单的 `source_increment` 与 `files` 中记录。

- `scripts/build_g3_workbench_addon.py`
- `scripts/prepare_photo_from_host.py`
- `scripts/verify_g3_workbench_blender.py`
- `scripts/verify_g3_workbench_ui_edges.py`
- `tests/test_g3_photo_prepare.py`

原 0.3 宿主和冻结 worker 仍是当前执行来源的一部分，不能在整理发布时因“已升级”而删除。副本目录已解决新旧宿主来源冲突，但当前 HEAD 尚未包含这些 0.4 新文件；从该 HEAD 克隆不能得到这轮实际本地状态。

还有三个独立闭包需要区分：

1. **运行附件闭包。** 复现包里的 5 个 `reproduction/` 路径是包内生成的说明与参考元数据，不应被报告为仓库缺失源码。真实输入、方法冻结记录和模型卡位于 Git 忽略目录，由明确附件提供；不因此取消 `.gitignore` 或上传整个数据/运行目录。
2. **仓库/CI 闭包。** 当前 CI 同时构建 0.3 与 0.4，并运行广泛历史测试。仅靠 0.4 复现包不能运行这个 CI：例如 `build_g3_photo_addon.py`、`check_scaffold.py`、`configure_ci_temp.py`、`run_ci_unittests.py` 不在该复现 payload 中，已在本次直接候选清单补列。CI 中显式测试模式匹配 174 个本地测试文件，其中 171 个不属于这份直接候选；路径清单保留在审计 JSON，没有执行测试或证明完整 Python 导入闭包。缺的是最终公开源树选择与对应提交验证，不能把“附件完整”解释为“完整 CI 源树”。
3. **文档导航闭包。** README/研究索引会链接历史报告。递归扫描 290 份 Markdown 的 1,453 个相对链接，未发现目标缺失；还识别到直接候选之外的 584 个公开路径依赖和 107 个本地证据/输入目标。后两组只作路径与存在性清单，不自动纳入公开候选；本轮最终清单不读取或散列历史 `.runtime` 链接目标。GitHub 页面不能把忽略路径当公开下载，选定公开的证据需另列附件或小摘要。本检查只覆盖 Markdown 链接语法，不代替 HTML、动态导入或全部历史数据依赖审计。

本轮附加的 `scripts/check_g3_delivery.py`、`tests/test_g3_delivery.py`、`scripts/Start-CreatorTrial.ps1`、`scripts/prepare_g3_trial.py` 与 `docs/USER-TRIAL-0.4.0.md` 已纳入直接清单；它们支持只读交付检查与显式本地试用，不改写冻结 0.4 包或计算来源。[交付预检记录](DELIVERY-PREFLIGHT-2026-11-11.md)与[本地试用说明](USER-TRIAL-0.4.0.md)分别保留其实际结果，不计为人工体验或真实第二设备通过。

## 外部安装依赖

复现清单明确要求 Python 3.11、所附各环境 `uv.lock`、固定 DA3 commit、Windows/NVIDIA 运行环境以及外置 Blender 5.2 宿主。本机主验证使用 Blender 5.2.3 LTS；这只是已验证版本，不声明所有 5.2 构建或其他操作系统兼容。

`backends/da3/pyproject.toml` 与 `configs/models.lock.json` 绑定 DA3 commit `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`、torch 2.10.0、torchvision 0.25.0、xformers 0.0.34、NumPy 1.26.4、OpenCV 4.11.0.86，以及 DA3-LARGE-1.1 revision `0e109ae307c5982f319a67cf6f9f99ccdc0ec97c`。锁定模型权重为 1,643,843,860 字节，SHA256 `739905c423cf0d6ccaf9e61a8401d82ba1ac32d7f4d3ee6dca8f92b377633f64`；本轮只读取既有锁记录，没有读取或重新散列权重。

93 个已安装 DA3 源/配置的逐项 SHA 可供验收环境匹配，权重与已安装环境均不在包内。依赖清单不是完整第三方许可清单；本轮未逐一审核全部传递依赖及各平台 wheel 的许可/NOTICE，不能写成“所有依赖可自由再分发”。当前交付没有把这些环境打包，后续若改变分发范围，需要对应更新许可清单。

## 许可事实：代码、模型与素材分别核对

以下外部事实在本轮通过官方来源查询，优先使用当前锁定的 commit/revision；没有根据上游 `main` 的新版本替换冻结记录。

| 对象 | 可核对的事实 | 当前处置 |
| --- | --- | --- |
| 项目自有代码 | 根目录没有 `LICENSE`、`LICENCE`、`COPYING`、`NOTICE` 或统一第三方声明；现有项目 `pyproject.toml` 没有自有许可声明 | 用户本轮明确选择先保持未授权并完成本地试用；不添加 MIT、Apache 或其他 LICENSE，未来发布时再决定 |
| Blender 宿主代码 | 0.4 宿主直接调用 `bpy`。Blender 官方 FAQ 将使用 Python API 的公开脚本与独立外部程序区分，并说明发布脚本的 GPL 要求 | 宿主与独立计算核心应分别核对；不能给整个项目任意套一个未经确认的统一许可证。[官方 FAQ](https://www.blender.org/support/faq/) |
| DA3 代码 | 锁定 commit 的根 `LICENSE` 为 Apache-2.0，其再分发条款包含许可副本、改动标识及适用声明的保留 | 该代码许可事实不自动决定模型权重许可。若以后附带上游代码，按实际分发内容整理声明。[锁定 LICENSE](https://raw.githubusercontent.com/ByteDance-Seed/Depth-Anything-3/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/LICENSE) |
| DA3-LARGE-1.1 模型卡 | 固定 HF revision 的 YAML 是 `license: apache-2.0`，正文表格也是 Apache 2.0；本地卡 SHA 与锁一致 | 保留该证据，不自行扩大为已解决的商业/权重分发许可。[锁定模型卡](https://huggingface.co/depth-anything/DA3-LARGE-1.1/blob/0e109ae307c5982f319a67cf6f9f99ccdc0ec97c/README.md) |
| 同一模型的上游表格 | 固定代码 commit 的 README 第 187 行将 `DA3-LARGE-1.1` 列为 CC BY-NC 4.0，与上述模型卡冲突 | 冲突仍存在，`models.lock.json` 保留双重声明合理；需要权利人澄清或明确适用授权，不能由代理任选较宽一项。[锁定 README](https://raw.githubusercontent.com/ByteDance-Seed/Depth-Anything-3/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/README.md) |

CC BY-NC 4.0 包含署名与非商业条件；它与 Apache-2.0 的差异会影响用途和分发判断。当前不分发权重减少了本次包的范围，但没有消除模型适用许可的冲突。[Creative Commons 官方说明](https://creativecommons.org/licenses/by-nc/4.0/)

合成 RGB、CAD 参考、六点标记、32 个冻结比较样例和展示图还需要明确公开意愿及其素材来源权利。工具生成不自动替所有者作公开决定。经过用户编辑的验证 `.blend` 不是原始算法样例，不在本轮发布候选里自动加入。Blender 官方对创作输出与 API 脚本分别说明，不能把脚本许可要求或模型卡许可直接套到全部项目素材。[Blender 官方 FAQ](https://www.blender.org/support/faq/)

当前安装包是直接安装的 legacy add-on ZIP，不含 `blender_manifest.toml`，本轮也没有上传 Blender Extensions。Blender 官方对公开 `bpy` 脚本的 GPL 要求，与 Extensions 平台特定的许可准入是两层：平台文档另要求 add-on 使用 GPL-3.0-or-later，平台 add-on 内资产使用 CC0。后者不应被当成本轮本地试用的额外门槛，但将来选择该渠道时必须核对。只给独立核心选择 MIT/Apache，不能自动证明宿主或全部素材分发合规。[Blender 官方脚本说明](https://www.blender.org/support/faq/)、[官方 Extensions 许可文档](https://projects.blender.org/blender/blender-manual/src/commit/19b9c1292c3b2795dc69c06ba93c9fd54301b675/manual/advanced/extensions/licenses.rst)

## 已确认决定与未来发布条件

| 决定 | 可审阅的范围 | 没有决定时的状态 |
| --- | --- | --- |
| 自有代码许可和权利归属 | **本轮已明确：先保持未授权，完成本地试用。** 将来要发布时再决定宿主、独立核心/脚本、文档的适用许可和可授权贡献范围 | 继续本地验收；不新增许可文件或徽章，不称开源发布已就绪 |
| 模型用途和授权边界 | 是否只保留当前研究试用路线；若需要商业使用或权重再分发，先取得能解释锁定模型冲突的明确授权 | 权重不打包；冲突保留，不声明已获宽松许可 |
| 材料公开范围 | 源码、5 张合成输入、CAD/标记、32 样例、展示图和精选审计摘要哪些可公开 | 本地附件与忽略路径保持本地；不以全仓库上传代替选择 |
| 发布目标与实际操作授权 | 最终源提交、GitHub Release 附件或其他具体渠道；若选择 Blender Extensions，再单独核对该渠道要求 | 不暂存/提交/推送/上传；不虚构目标 CI 或下载链接 |

这些决定之后仍要完成实际工程动作：整理明确的提交文件清单；保留冻结来源并生成带正确声明的新分发物；执行针对最终目标提交的构建/CI；上传后核对下载内容与 SHA。上述动作尚未发生，不能因为本报告完成就计为发布完成。

人工体验与真实第二设备全链复现也仍是 G3 的独立余项。既有 `UNASSESSED`、限定合成 G2、756 失败与 native/端点限制继续保留，发布审计不会提升算法结论。

[0.4 本地发布草稿](RELEASE-0.4.0-DRAFT.md) · [工作台验证](G3-WORKBENCH-2026-11-11.md) · [复现说明](REPRODUCE.md)
