# G3 验收样例查看版 0.2.0 · 2026-11-10

**已交付可安装的Blender ZIP，并在本机隔离配置下完成真实安装、比较、撤回和保存重开验证。** 本版将已签结G2的两个新合成对象接入查看流程，直接包含32个冻结比较样例，不需要配置核心Python或项目路径即可查看。没有新增模型推理、几何拟合或评分，不改G2算法与封存记录。

[下载插件ZIP](../.runtime/deliveries/g3-acceptance-viewer-20261110-001/creator_recon-0.2.0.zip)，59,422字节（约58KiB），52个成员，其中32个比较JSON和1个catalog。SHA256：`7dc70802a486c004f5a838a51e1dac13005aedd482b7fcd7f799c2668f251dd7`。这是查看器及样例，不含模型权重或完整照片重建运行时。

## 使用

1. 在Blender 5.2 LTS的Preferences → Add-ons → Install from Disk选择本ZIP，启用Creator。若正在使用旧版，先保存工作并禁用旧插件再安装新版；本轮验证使用全新隔离配置，未验证所有旧安装的原位升级情况。
2. 在3D Viewport按N打开 **Creator** 页，在 **G2 synthetic acceptance examples → Example** 选择样例，点击 **Import selected example**。首次推荐 `plantstand01 / 504 / fine / common / vs base`。
3. 使用 **Both / Candidate / Control** 切换两组结果。每份样例只导入候选和对照两个对象；可从Outliner选中它们并用Frame Selected聚焦。对象是中心线工作副本，不是完整场景表面模型。
4. 查看native来源升级可选 `plantstand01 / 504 / fine / native / vs parent`；再用 `native / vs ransac`查看更强对照。衣帽架native候选为空是原始未决结果，面板显示0段，不是导入错误。
5. 更换样例前点击 **Withdraw saved comparison**。未修改的导入对象会删除；用户修改的几何和用户自己添加的对象保留。保存BLEND后，来源与验收范围随集合元数据保存；重新打开不会自动计算。

旧 **Import saved research comparison** 与已准备保存输入任务入口仍保留。旧saved/live记录继续显示其历史研究或未评价状态，不因当前G2签结而追认。保存输入任务仍是11/05的限定旧入口，并非完整source-aware照片流水线。

## 样例与来源

固定两对象 `coatstand01/plantstand01` × 两分辨率504/756 × 两读取尺度0.0025/0.005 × 四种配对，共32项。候选始终为策略baseline，统一选预定repeat0，不挑选最好重复。四种配对为common对同批base、common对同臂parent、native对同臂parent、native对同批RANSAC。每一项保留完整相应段列表，包含空native；没有GT、人工补线或显示变换。

新 `creator-acceptance-review-1` 分别保存 `source_normal_sha256`、`source_decision_sha256` 与 `source_evaluation_sha256`。几何只从完整normal取得，评价只提供封存批次状态元数据；不把normal SHA伪称为evaluation SHA。导出核对签结决定绑定的plan/manifest/normal/evaluation、完整行身份和原批次状态，catalog再绑定每个显示文件的SHA。Blender导入前验证文件与catalog，来源三SHA、对象、尺度、representation和限定范围写入集合，随BLEND持久化。

正常来源run为 `g2-limited-synthetic-acceptance-20261110-001`，normal SHA `fcd4445442f5cd2c24cd597fd2ff324f896d02b9d0ae1dc5d26d27a457a7dcde`；决定SHA `724a11e0ed15ce0450cb09094ed9ccee67d6592b5006fa67e3946c1c1b7857a7`；catalog SHA `68f49aacfe63f1cd3d162a03bf4fd5980b17e1e8b4e6688ce6e7d6281fe58121`。

面板分别显示限定范围与当前批次状态。**仅默认504在已签合成范围内；756作为敏感性对照显示失败。** “批次通过”不是每个样例完整恢复。花架common约89mm端点残差、native分段/短缺、衣帽架native空结果及强基线胜出仍然存在；实拍、完整拓扑与稳定产品推广均未获证明。[G2最终报告](G2-LIMITED-SYNTHETIC-ACCEPTANCE-2026-11-10.md)仍是质量结论依据。校验和用于来源追踪与内容完整性，不是任意外部文件的真实性认证。

## 实际验证与成本

新增4项小合同一次通过，0.010秒：完整32配对与repeat0/父轨选择、来源错配/重复行/批次错误拒绝、坏几何及越界验收声明拒绝、评价元数据投影不把评分行当显示几何。相关AST/Ruff通过；没有跑旧全套或旧取消生命周期矩阵。

Blender **5.2.3 LTS** 两个全新后台进程首次通过，真实ZIP安装到D盘隔离addons目录，确认没有从工作区加载插件。实际导入两对象各一组504 common和native、两组756 common，共6个代表样例；32项全部装入ZIP且来源文件SHA核对，未将32项全部重复导入当作更多质量样本。另导入1份旧Aframe失败review，旧状态与来源保持。

实测覆盖比较可见性、未修改撤回、来源三SHA与范围元数据持久化、编辑后保存与另一进程重开，以及撤回只删除未改control、保留已改candidate和用户对象。全过程任务控制器idle，无自动任务、torch/Pydantic/研究核心加载或模型调用。测试用BLEND刻意包含用户几何编辑，仅作生命周期证据，不作为算法结果样例发布。

导出wall **2.4375秒**，构建 **0.5815秒**，真实Blender验证外层 **5.4684秒**（driver内部4.9974秒）；这些是本机本次交付操作耗时，不是算法性能或人工操作时间。两个后台进程验证不是人工鼠标面板检查，也不是另一台机器/新安装环境复现。

真实DeepSeek单次68.356秒审查三个允许的旧导出/打包/验证脚本快照，指出catalog打包、来源与旧格式兼容问题；0模型/测试/shell/网络调用。它未审阅新UI实现；主代理与协作代理完成集成和真实宿主验证。原桥接器不允许插件源路径，因此改用允许的脚本任务，没有扩权限或伪装路径。

## 后续与进度

G2限定工作包保持100%；**G3约30%，整体仍约75%**（按原1:1:2:2权重粗算约76.7%，用5个百分点粗档）。本轮闭合的是最新真实样例与来源状态的宿主交付，不把32个文件或4项测试换算为算法进度。

下一步优先把已保存source-aware输入接入新任务准备与宿主执行，恢复输入时绑定原pre-unified图、点/相机/marks，不能把最终显示几何作为新拟合输入。之后补照片/ROI准备、完整任务入口、历史恢复与版本接受、人工交互验收和新环境复现。现有导入/比较/撤回/保存重开/旧任务取消已经实现，不再从零重写。

[真实Blender回执](../.runtime/work-logs/20261110-g3-acceptance-blender-001.json) · [构建清单](../.runtime/deliveries/g3-acceptance-viewer-20261110-001/creator_recon-0.2.0.build.json) · [主日志](../.runtime/work-logs/20261110-g3-acceptance-viewer-main-001.json) · [本轮交接](HANDOFF-2026-11-10-08.md)
