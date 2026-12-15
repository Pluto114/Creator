# G2 限定合成验收签结 · 2026-11-10

**主代理决定：限定合成 G2 GO，实验冻结阶段完成。** 范围固定为 source-aware RGB/native 方法、默认 LARGE504、公开尺寸参考、显式 RGB 内部提示的局部直杆；不是整物体拓扑恢复、任意实拍泛化或稳定产品推广。用户本日明确“仍未准备，先完成限定合成验收”。本决定按预先冻结协议形成，没有降低质量门，也没有因新结果更换方法、对象、提示、分辨率或容差。

两次504各自通过原质量门，48对冻结输出字段精确相同。756作为预声明强配置/敏感性对照已完成，但本批同批质量门失败。新对象上的共同输出收益很小，有限端点、native拒绝与boundary负结果均保留；不能把阶段签结读成全面优胜。依据为[架构05 §11](architecture/05-evaluation-and-delivery.md)、[五项证据定义](G2-2026-10-18.md)和[本批预声明协议](experiments/2026-11-10-g2-limited-synthetic-acceptance-protocol.md)。

评分器的封存 `evaluation.json` 保留生成时的 `formal_G2_GO=false` 和 `final_limited_claim_decision=reserved_for_root_review`，不自动替主代理作决定。本报告与新的 `final-decision.json` 是其后的主代理范围签结：`formal_G2_GO=true`，`acceptance_scope=limited_synthetic_default_504`，`stable_promotion_allowed=false`。旧批的NO-GO、严格trace未通过和历史0/5状态不改写；本报告取代本日状态草稿作为当前限定范围的结论。

## 冻结与实际执行

实际工程 `D:/Creator-newage`，HEAD `ad511dcaf0b9dcc6c4038ce534c11deb19c6650d`。run：`g2-limited-synthetic-acceptance-20261110-001`。11/09已验证的294份方法源码先核对并预冻结，再由另一协作代理预声明并生成全新衣帽架 `coatstand01`、双层花架 `plantstand01`，无旧对象改名、缩放或重复视角冒充新对象。两对象共享既有renderer和标定环境，属于受控合成，不是独立真实采集。

每对象5张640×480 RGB，公开参考CAD和输入元数据；目标分别为衣帽架中央竖杆、花架前侧完整斜支腿。主代理只看允许RGB，在推理前作两视图各3点的内部标记，共12点；没有GT投影或看输出后改标记。真实相机、端点及生成参数留在生成/评价域，完整正常产物核验后评价器才读取GT。作者具备生成真值知识，不能据此宣称实验室或采集主体独立。

| 执行项 | 实测 |
| --- | --- |
| 504重复0 / 504重复1 / 756重复0 | 每批2 fresh worker、48行；共6 worker、144行 |
| 每对象每次 | 6臂×2读取尺度×父方法/策略=24行 |
| fresh RGB校准 / DA3 / base | 各6次；全部完成，无旧预测输入 |
| 失败 / 行错误 / 超时 / 自动重试 | 0 / 0 / 0 / 0 |
| 方法运行源码快照 / 直接输入 | 299份 / 18份；另有模型锁与权重绑定 |
| 父共同读取 / 策略新共同读取 | 72 / 18；另54行精确复用本案本次父结果 |
| 适用common/native评分槽 | 264；46次新几何评分、218次本评价精确几何复用 |
| base-native不适用槽 | 24；不算恢复或失败 |

读取尺度仍为camera_span×0.0025/0.005；曲线容差25mm、采样2mm、gap端点保护25mm、指标差epsilon=1e-12。方法、正常记录、评价和失败均不覆盖。11/10各joint候选因原开发门失败继续不升级，不在本批结果后混入正式候选。

## 质量、强对照与有限结构

表中是配置比较数，不是独立对象数。每批独立判门，不平均后隐藏退化。

| 比较 | 504重复0 | 504重复1 | 756重复0 |
| --- | --- | --- | --- |
| 原同批质量门 | 通过 | 通过 | **失败** |
| 相对同臂父方法，common/native：比较/clean召回损失/增益 | 44 / 0 / 9 | 44 / 0 / 9 | 44 / 0 / 6 |
| common相对base/TLS/RANSAC：比较/clean损失/增益 | 36 / 0 / 3 | 36 / 0 / 3 | 36 / 12 / 0 |
| baseline或boundary common相对base：比较/增益 | 8 / 2 | 8 / 2 | 8 / 0 |
| native相对TLS/RANSAC：比较/clean损失/增益 | 24 / 6 / 6 | 24 / 6 / 6 | 24 / 12 / 6 |
| boundary相对baseline：common独有召回收益 / native clean损失 | 0 / 2 | 0 / 2 | 0 / 2 |
| 两轨共同空输出 / 适用native空输出 | 0 / 18 | 0 / 18 | 0 / 18 |

上述比较的误长增加及guarded-gap增加均为0，评分错误0。这不表示所有绝对输出都正确；例如简单TLS native本身可包含大量容差外弧长。native简单控制和boundary差分是必须报告的诊断，不能混成原common保护门，也不能因不参与该门而删除负结果。

新504每轮9项父对照增益全来自 **plantstand01一个对象**。baseline/cylinder/boundary的细尺度common由97.0162749%升至97.1066908%，仅 **+0.090416个百分点**；同批TLS/RANSAC common已经达到97.1066908%。因此没有证明common普遍优于简单强控制。父native为空，策略baseline/cylinder恢复至R96.8354430%/P100%，但保留2段、少长125.956mm；RANSAC native为R97.2875226%/P100%、1段，优于该native结果。boundary native进一步降至R95.9312839%，少长144.697mm，不能宣称边界模块净收益。

| 新对象 | 504策略baseline common，细/粗 | 756策略baseline common，细/粗 | 必须保留的结构事实 |
| --- | --- | --- | --- |
| coatstand01 | R100%/100%，2/1段 | R95.4783%/97.2174%，3/2段 | 504粗尺度最大端点误差9.891mm；细尺度段数不符，端点一一配对不可评分；三个方法native均未决、为空 |
| plantstand01 | R97.1067%/97.1067%，1/1段 | R97.0163%/97.0163%，1/1段 | 504最大端点误差89.428/89.250mm，少长93.967/93.704mm；native为部分两段，不能称完整有限杆恢复 |

表中common P均100%，按25mm曲线容差解释，不代表端点零误差或连续结构完整。花架细尺度从base两段变为一段，但RANSAC也有一段结果，不能归为唯一方法贡献。衣帽架native是记录中的身份未决，非运行异常；对应baseline common保留base几何。所查两对象两分辨率细尺度baseline均是unified passthrough，pre-admission与final段相同，说明这些最终误差已存在于保存的共同读取结果，末端选择未修正；尚未分离DA3预测、点分布和reader各自的因果影响。

756的12项common clean损失全部为coatstand三个方法×两尺度相对TLS/RANSAC。跨504重复0→756的88项适用比较有39项clean召回下降、12项召回增益，误长/gap增加均0；类别不代表独立样本。756控制对504方法的60项恢复覆盖中24项满足覆盖条件，但9项原504受保护正收益被覆盖0项。此规则不检验完整端点/段数优势，不能由“未覆盖”反推方法全面优胜。**维持预定504默认，不按对象挑选分辨率；756不升级。**

既有[504全批](G2-ACCEPTANCE-2026-11-09.md)240行与[756全批](G2-ACCEPTANCE-756-2026-11-09.md)120行已经完成，原五案及全部boundary配置不再列为缺测。旧504父对照增益集中r01；旧756强base关闭chair相对base的收益；Aframe恢复不足、r02段数/缺口敏感性、chair native端点残差和boundary零独有收益继续保留。新批没有删除这些失败，也没有声称旧五案仍是盲测。

## 重复性与成本

504两个新对象、两轨、六臂、两尺度共48对冻结输出字段精确相同，不使用allclose或事后容差。两案的prediction arrays、RGB语义和native-flow语义/数值收据均匹配。`output_repeatability_pass=true`；完整行及case-normal/context/integration/worker追踪仍有差异，`repeatability_pass=false / state=not_verified`。不能说所有行数值、文件或完整trace都相同。本次没有为了追认严格门扩展白名单，也没有重复旧大规模追踪审计。相等空native只计重复性，不计恢复成功。

normal外层wall **1040.2398秒（17分20秒）**，内部normal-timing1036.8649秒。504重复0/1、756重复0批次wall分别292.6902/290.4700/437.4833秒。六worker进程wall依次为coat/plant：180.772/111.158、177.565/112.058、246.293/190.245秒。评价外层12.5718秒。新图生成29.285秒另计；视觉标记的后续像素检查与最终选择36.7429秒，初次7张图片查看未计时，故总标注劳动时间未知，且是助手操作，不是实测用户人工时间。

六worker的RGB校准累计63.982秒、fresh_da3阶段170.155秒、父/策略阶段691.777秒；模型加载30.225秒、推理46.144秒嵌套在上层，不重复相加。模型进程PyTorch allocator峰值504 allocated/reserved为4088.8/5504MiB，756为6538.6/9750MiB；756 reserved高于报告设备总量8187.5MiB，原值保留，不推断为物理驻留需求或普遍8GB保证。主机峰值、整卡峰值、利用率、能耗、总人工及安装下载成本未测。进程fresh不等于OS缓存冷启动。

## 五项证据签结与交付

| G2证据项 | 当前限定范围状态 | 依据 |
| --- | --- | --- |
| 冻结协议 | 完成 | 方法先于新资产冻结，输入/提示/144行批次和原门固定 |
| 合理配置强基线 | 完成 | 原五案及新两案504/756、base/TLS/RANSAC全量保留，明确强控制胜出与失败 |
| 单因素消融 | 完成 | 同输入父/策略对照及既有消融齐备；贡献局限明确，失败joint候选未混入 |
| 独立对象与固定测试 | 完成，仅合成 | 两个方法冻结后生成的新资产完整执行；同renderer，不是独立采集或实拍泛化 |
| 读取敏感性、失败与成本 | 完成，带限制 | 两尺度、756负结果、输出重复性、端点/段数/空输出及实测成本全部报告；未测项不补0 |

**限定证据5/5完成，G2限定工作包100%；整体约75%，G3仍20–30%。** 这是用户授权范围内的工作量与阶段决定，不是算法精度或成功概率。按原G0:G1:G2:G3=1:1:2:2工作权重，整体约73–77%，取5个百分点粗档75%。实拍/外部新环境验证与完整G3用户交付仍未完成，不能用本报告覆盖这些范围。

本轮只做新输入隔离、批次映射、评价/重复映射和包清单必要检查，以及相关AST/import/Ruff；没有重跑旧全套、上万条兜底审计或增加GPU重试。第一次prepare因新装配把10张图误写成6张而退出1（2.9565秒），未建正式run或推理；冻结前修正新装配常量，第二次prepare通过（38.1465秒）。生产者首次Ruff导入顺序错误在冻结前修正，未重渲染。原失败日志保留，未修改方法、对象或质量门挽救结果。

真实DeepSeek任务 `g2-limited-synthetic-acceptance-helper-20261110-001` 单次94.212秒，返回源码/库存与收口建议；0测试、0模型、0shell/网络调用，不替代主代理评分与签结。独立协作代理只对封存评价和范围作短审查，未重评分或读取GT。证据打包只检验成员完整性，不决定算法GO。

目录证据包：[g2-limited-synthetic-acceptance-20261110-001](../.runtime/deliveries/g2-limited-synthetic-acceptance-20261110-001/)，以其中`package-complete.json`及绑定清单为准。[包说明](experiments/2026-11-10-g2-limited-synthetic-package.md)明确模型权重、native大流、预测数组与点云只列外部SHA/大小，不复制；不是完整运行时或跨机器安装验收。新产物与缓存均在D盘；验收后C盘约7.3GiB可用，本轮未清理缓存、安装软件、提交或推送。

## 关键证据索引

- [预冻结方法](../.runtime/experiments/g2-limited-synthetic-method-20261110-001/method-freeze.json)：`56ba529335428533862cb674e35fa73d43c410f86f54582bd9c19b0c18a5bdc8`
- plan：`0fc47d3660c1f634fc3895d846a55aada4401c693fdbace72578e6fb5bd2cc2a`
- [normal](../.runtime/experiments/g2-limited-synthetic-acceptance-20261110-001/normal.json)：`fcd4445442f5cd2c24cd597fd2ff324f896d02b9d0ae1dc5d26d27a457a7dcde`
- [evaluation](../.runtime/experiments/g2-limited-synthetic-acceptance-20261110-001/evaluation.json)：`fee4515d0b17924941a4f42c18b34204acc571282e0294254c407cf152283c2c`
- [重复性](../.runtime/experiments/g2-limited-synthetic-acceptance-20261110-001/repeatability-504.json)：`f5996b4bb993754cff46eaa46fa0ff070f6069ce9a65e3911e0ae8b7af719d12`
- [质量摘要](../.runtime/diagnostics/g2-limited-synthetic-root-20261110-001/quality-summary.json) · [成本摘要](../.runtime/diagnostics/g2-limited-synthetic-root-20261110-001/cost-summary.json) · [主代理决定](../.runtime/diagnostics/g2-limited-synthetic-root-20261110-001/final-decision.json)
- [主日志](../.runtime/work-logs/20261110-g2-limited-synthetic-main-001.json) · [最终短审查](../.runtime/work-logs/20261110-g2-limited-synthetic-final-review-001.json) · [交接](HANDOFF-2026-11-10-07.md)
