# G2 统一种子轴入口与宿主接入 · 2026-11-05

**96/96 完整图和原生字段精确复现，统一入口已在真实 Blender 任务链运行。** 本轮把上一轮被拒原轴恢复接到已准入 live 路线，子算法和几何规则不变。没有新精度收益，也没有修复 chair504 剩余的四条历史损失。

[协议](2026-11-05-g2-unified-seed-axis-protocol.md) · [完整图比较](../../.runtime/experiments/g2-unified-seed-axis-dev-20261105-001/comparison.json) · [机器摘要](results/2026-11-05-g2-unified-seed-axis.json) · [安装和使用](../G3-UNIFIED-AXIS-2026-11-05.md)

## 先检验 chair，再决定边界

正常证据诊断发现候选 0/3 共有 820 条原始观测，但不满足子集关系，且几何端点差 13.161/16.010mm 超出原 6.432mm 采样步长。候选 3 在 view_04 额外选中 7 条有限输出之外的宽带观测；它们参与不同的图像线拟合。缺 selected-row 的 view_03 三个标记行中，有限投影均在原 band 内。因此新增投影检查不能直接排除该候选；不放松 subset，不把几何接近当重复，不改变标注。

未标记 view_04 的 y124–127 提供投影区别，却没有现有目标归属声明。它只能作为未来补充身份观测或有限有效拟合范围研究的线索。诊断 0.222s，无拟合/模型/GT/评分；[完整正常证据](../../.runtime/work-logs/20261105-g2-chair-identity-normal-001.md)及同名 JSON 保留。

## 统一入口及实际复现

`unified_seed_axis.refine_graph` 要求完整绑定的原 pregraph、quantized parent，以及拟合分支所需的原种子、实际点、局部上下文。透传不得携带未使用数组；原 pre/post 保留/清空字段、原 selected readout、几何摘要和状态必须配对。两条拟合分支独立复算原准入，错误继续向上传播；不跨分支回退。返回 child 完整图，不剥离回执、不添加包装字段。

9 项核心合同通过 0.125s。初版 8 项通过后，独立审查发现透传重绑定可隐藏拒绝/改变读数的问题，修复并补负例；初版记录保留。7 项新离线任务合同、1 项宿主固定白名单路由合同及范围内 Ruff 通过。

固定 `g2-unified-seed-axis-dev-20261105-001` 实测 96 次 dispatcher：29 admitted_seed、12 rejected_seed、55 passthrough；84 次 live、12 次 rejected、84 次 selection，41 次种子 TLS/裁剪/bridge，82 次准入（41 原父复核及 41 候选准入）。4 次基底/上下文恢复，20 个唯一保存输入、21 次局部缓存命中，0 原扩张重放。这里的 0 新模型指重建模型推理，TLS 的 41 次计算单列。

正常阶段只读原输入、原种子/实际点收据和上下文，不读取最终参考输出。全部正常记录落盘后，完整图及原生字段与 `g2-rejected-seed-axis-dev-20261105-001` 精确相同，0 行算法执行错误。96 条仍是已见 stage 开发输入，不是原 50 配置照片全流程或独立测试。

freeze 10.316s、normal 1427.500s、完整图比较 1.426s。normal 含完整输入摘要、恢复、Python call profiler 及三份宿主请求序列化；没有无插桩同批对照，不能分解开销或当作产品延时。测量成本较高，下一轮不应默认重复这种插桩批次。

比较已经写出 `passed=true / matches=96` 后，缓存评分读取被沿用的旧 `block_truth` 钩子阻止，compare 进程 exit1。保留冻结源码、正常记录、比较和失败，不重跑算法或比较；允许的评分缓存已由独立后置续作完成，3.052s，复制旧common/native各96。没有新增评分，没有读取 GT，也不把原 compare 命令写成成功。[续作产物](../../.runtime/experiments/g2-unified-seed-axis-dev-20261105-001/post-score-cache-001/evaluation-cache-continuation.json) · [来源及失败回执](../../.runtime/experiments/g2-unified-seed-axis-dev-20261105-001/post-score-cache-001/receipt.json)。原run根目录没有evaluation.json。

## 真实外部任务

新 `offline_axis_job.py` 与独立 prepare/run CLI 使用同一输入恢复 helper。宿主通过固定的旧/新 schema 白名单选择运行器，输入文件不能指定任意程序。旧 live job 和原生命周期机制保留。

Blender 5.2.3 LTS 8 项聚焦检查通过：两条拟合路线均完成、显式绑定导入、保存重开不恢复任务；真实取消结束 worker 且不可导入；宿主仅小文件轮询。另有真实 CLI 透传任务通过。三份完成结果与本批对应完整图精确相等，[结果绑定回执](../../.runtime/work-logs/20261105-g3-unified-axis-result-binding-001.json)。0 新重建模型与评分；未重复旧 13 项生命周期、全仓或双环境测试。

实际 worker 监督耗时被拒恢复 19.461s、已准入 19.659s、透传 1.212s；前两项与正式批并行，包含源码/输入校验及进程成本。透传准备 4.821s。后台显式调用定时器，不冒称鼠标 UI 验收。

## 决策与剩余项

保留统一计算与宿主接入。本轮证明相同算法可由同一正常输入接口调用并经外部任务执行，保持 Aframe504 的既有 12 条恢复收益。chair504 四条历史 clean 损失、Aframe 部分支撑、boundary 独有贡献、完整照片流程、RGB gap 挑战和独立实拍仍未解决。工程估计 G1 限定范围100%、G2约70%、G3约20%、总约63%，正式G2仍0/5签结。

DeepSeek 实际完成一次三源码审查文件交付，文件允许清单与完整性通过，但最终结构化回复无效，保留为协议失败、未验收。主代理独立校正“缺失总会导致最终 unresolved”及“所有独立反驳都必须满足旧覆盖门”等过宽陈述，没有集成助手代码。协作总览26项；不为日志再调模型。

core SHA `89c926c28cd7326081d4dafee633c971c5d6762609c1e87e37caa8e5c6d44173`；plan SHA `49c5bfaa94fa72cc26d0dde99cc24d71057141670ce56262db8f3f044905a1eb`；normal SHA `c954f04f4fe6386978b7f04db08091710fc16bb085ed02ecd9cf1480a5879efb`。未提交/推送。
