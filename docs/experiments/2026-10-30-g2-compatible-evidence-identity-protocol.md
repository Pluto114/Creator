# G2 兼容视图扩展身份选择：开发协议

日期：2026-10-30。方法版本：`compatible-view-extension-1`，实现位于`experiments/src/creator_eval/rod_compatible_evidence_identity.py`。本协议在新方法批次结果形成前记录。运行标识为`g2-compatible-evidence-identity-dev-20261030-001`，配置`configs/g2_compatible_evidence_identity_dev_v1.json`，入口`scripts/run_g2_compatible_evidence_identity.py`；源码与输入 SHA 以新冻结 plan 为准。历史`raw-evidence-dominance-1`源码、成功、失败及输入保持原样。

## 一个问题与停止条件

本轮只解决一个问题：限制原始证据包含关系的使用范围，防止相同 raw row/pair 索引掩盖不同拟合线、缺口桥接或端点延长，同时检验已见 basket cylinder 的条件性恢复能否保留。

先对已见八种接口反例执行新 selector；若新增误接受、相对原 strict 增加 guarded-gap 误填，或丢失相同轴的正控制，则停止本路线，不按成绩调阈值、不替换样例、不追加批次挽救。通过仅表示固定已见反例未检出该失败，随后再完成已见图像管线候选的固定开发矩阵。两阶段均不构成未见测试、独立实拍或 G2 验收。

## 冻结的单一改动

原逐 proposal finite、leave-one-out、cylinder 与全部 marks 的审计不变。新规则只改变既有候选的最终选择；输出仍为被选候选的原 segments，不拟合、拼接、截短或延伸几何，不把 marks 当作三维对应。

候选 B 只有同时满足以下条件，才可直接覆盖候选 A：

1. A 的原始 `(view, row, raw pair)` 集合是 B 的严格子集。
2. 扩展仅增加完整视图。A 中每个已拟合视图在 B 中具有完全相同的 candidate image-line 系数和全部所选 row/pair；同一视图内新增、删减或改选测量不属于可覆盖的扩展。选择还须绑定实际 candidate 输入。
3. 两者 finite 配置一致，原 `geometry.passed` 和 `geometric_gate` 保持通过，hypothesis、finite selection 与实际 candidate 绑定一致，且具有相同数量的有限线段分量。沿轴排序并匹配端点后，每个端点的三维位移不超过两者原 finite 网格步长的较小者；只加数值舍入容差，网格步长须与原 camera span 和原 step fraction 一致。
4. 最终胜出者本来就通过全部 marks，并且直接覆盖每个其他 possible 候选。兼容性不沿 A→B→C 链传递；equal evidence 保持竞争，unknown 竞争者须被胜出者直接覆盖，否则继续阻塞接受。保留所有原 unknown/marks 状态，不将其改成 supported。

网格尺度是本轮新研究规则采用的容忍选择，来源于原 finite 离散化，不由 25 mm 评价容差、30/60 mm 反例或 GT 分数选择，也不是原门控已有的 same-identity 保证。每个端点允许变化一个步长，意味着缺口宽度可能变化至两个步长；不声称绝不填补任何小缺口。它不是物理身份等价证明，也不保证亚网格缺口、细小延长或未知场景均安全。该规则有意限制为整视图扩展；本轮不研究任意逐行扩展，不升级稳定版本。

## 输入、库存与对照

第一阶段复用`g2-evidence-dominance-stress-20261029-003`的八个正常输入和十六个 family bundle，每个 bundle 只执行一次新 selector。原 strict 与 raw-dominance 两种 selector 的三十二行记录和评价作为缓存对照，不重算原方法或 finite。

| 条件 | 本轮沿用的已见问题 |
|---|---|
| stress01 | 相同轴、完整视图子集正控制 |
| stress02 | 共享 rows，拟合轴偏移 30 mm |
| stress03 | 共享 rows，拟合轴偏移 60 mm |
| stress04 | 宽 band 下的偏轴解释 |
| stress05 | partial 缺失 marked view 的偏轴解释 |
| stress06 | 相等 tokens 保持竞争 |
| stress07 | 额外共线 rows 桥接正缺口 |
| stress08 | 额外共线 rows 延长端点 |

这些输入是 analytic candidate-interface challenge：相机、候选 image lines、row/pair 与 marks 显式构造，无实际 RGB。原图像 pool 的约 1 px 去重可能删除其中 0.6 px 替代线；不能将本批称为完整 RGB 链路可达反例或真实错误率。两种 family 是同一条件的相关方法行，不计独立对象。这里的 search_complete 只指已声明的候选库存。

若第一阶段达到继续条件，第二阶段复用 all-assignment 运行保留的八包、186 个 finite proposals，以及 raw-dominance 开发运行的父轨。对象为既有 controlled-synthetic RGB 图像管线的 basket01/truss01，两种处理分辨率 504/756；这些是实际图像管线产生的候选，但不是实体实拍。每个快照 baseline/cylinder 两包共执行八次新 selector。

第二阶段库存是 2 对象 × 2 处理分辨率 × 6 分支 × 2 读出尺度，共 48 条新方法行，加完整 48 条缓存父轨。它不是快速研发文档中的原 50 配置矩阵，也不能替代旧对象完整回归。未改分支和几何完全相同的下游 graph 复用；输入上下文、native segments 或下游策略不满足完全相同条件时，才执行受影响的原 reader/准入。boundary 沿用原策略；完整性与实际调用数由正常记录报告。

## 执行与评价隔离

冻结新配置、方法源码、直接输入及缓存来源身份；不递归重验所有历史祖先。正式阶段使用新目录，既有产物不可覆盖。阶段顺序为`freeze → stress-normal → stress-evaluate → real-normal → real-evaluate`，第一阶段失败则不执行后两步；正常输出和评价分别保存为`stress-normal.json`、`stress-evaluation.json`、`stress-gate.json`、`real-normal.json`、`real-evaluation.json`。每阶段先形成其完整正常库存及显式失败记录，再打开对应 GT 评价。正常推理不读取 GT、旧分数或生成配置来选候选；第一阶段的通过/停止决定只能控制是否进入后续阶段，不能反向修改本轮方法。

评价沿用原固定世界坐标、25 mm 曲线容差、2 mm 采样、25 mm gap endpoint guard，无对齐或阈值扫描。报告召回、精度、容差外误长、guarded-gap 误填和端点，保留 null/边界数不匹配及执行失败。空输出的 P=null 不表述为精度提高；拒绝误接受不等于目标恢复。未变控制的评价直接引用并标注缓存，不能说成本为本轮新运行。

新增 RGB 渲染、DA3、标定、图像提取、association 搜索、cylinder 筛选、finite 拟合与标注计划均为 0；第一阶段也无共同 reader。真实发生的下游工作、耗时、检查失败及重试分别记账，不以预定数字替代实测。

主代理负责规则与判定，Codex 内部助手分别负责 runner/日志、独立规则检查和协议/报告。物理 DeepSeek 仅有`D:/deepseek/collaboration`一个，本轮不调用。无全仓库回归、参数扫描或重复整批。每轮保存“改了什么、实际跑了什么、对照来源、关键正负结果、下一步”五项日志。

G2 约 70%、总约 55%，尚未验收；不按本轮文档、检查或已见样例数量增加进度。
