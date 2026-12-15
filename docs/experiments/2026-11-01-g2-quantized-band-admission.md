# G2 原量化半宽准入：2026-11-01 结果

**本轮路线触发停止条件：半像素量化准入恢复4行chair正确输出，同时放行6行Aframe含误段的输出。停止这条直接放宽准入路线的稳定升级，不扫q或追加GPU实验。** 全192条新旧记录完成、0执行/评分错误，不等于算法通过。

run `g2-quantized-band-admission-dev-20261101-001`。[协议](2026-11-01-g2-quantized-band-admission-protocol.md)在运行前固定；[完整评价JSON](results/2026-11-01-g2-quantized-band-admission.json)精确复制原产物，保留正负结果。

## 1. 改了什么

新`quantized-band-admission-1`先选原最窄enclosing mark band，再回绑原raw pair的`quantization_half_width_px=0.5`，以左右各q检查原selected actual轴。原strict残差/状态和raw来源保留，非法/缺失q报错。实际轴、reader、native与输出坐标不变，只决定原图通过或置空。

0.5来自detector原声明，不是按这批分数选的阈值；calibration padding=0。它只表示detector量化相容性，不是总像素/标定置信界，也不证明有限曲线安全或物理目标身份；窄pair仍仅photometric evidence。原严格规则与历史产物不改。

## 2. 实际跑了什么与来源

两个family分别只改admission：legacy用10/30旧对象完整回归48个准入前图，对照其48个strict结果；guard用10/27历史basket/truss的48个cached-parent图，对照48个mark_admission结果。合计96新+96旧strict。**guard是历史safe-pruned旧native负例保护，不是最新basket/truss完整方法回归。** 本批已见、受控合成，非原50配置、实拍或独立确认。

freeze/normal/evaluate各一次exit0，全96新正常输出先形成才评价；实际8次projection/context恢复、96admission。只有10条共同几何改变，故新评分10次；共同86与native96分数缓存，native新评分0。正式批次新reader、搜索、finite、模型、标定、标注与物理DeepSeek均0，无正式重试。unit中的实际窄pair检测首次与补跑各1次、共2次小图提取，另计，不是新实拍/场景渲染数据。

| 阶段 | 外层秒 | 内部秒 |
|---|---:|---:|
| freeze | 19.0546537 | 13.8409808 |
| normal | 4.8671256 | 3.0136687 |
| evaluate | 2.2619237 | 0.3349221 |

8项合同首跑7通过、1测试辅助错误：NaN空槽被禁止NaN的canonical hash拒绝，发生在该项调用新准入前。仅修helper并补跑该1项通过，核心未改、其余7项未重跑。首跑内部0.066s/外层0.6874303s，补跑0.058s/1.0597106s；不能说8项首轮全过。core、test、runner各两次Ruff通过；core计时缺失保留null，AST/JSON/CLI检查通过，原错误日志保留。

## 3. 正负结果

10条新接受及召回增益全部来自legacy；guard48条共同几何全部保持，新增接受0。新状态为60 admitted、24 abstained、12 parent_empty。相对strict clean召回下降0，但新增容差外误长6、guarded-gap增量0，`quantization_route_failed=true`，`stable_promotion_blocked=true`。

| 实际变化（均756、粗尺度0.005） | 行数 | strict → 新R/P % | 每行新容差外误长 | 端点 |
|---|---:|---|---:|---|
| chair：base/baseline/boundary/RANSAC | 4 | 空 → 100/100 | 0 | 最大约17.716mm，RANSAC约17.490mm |
| aframe：全六臂 | 6 | 空 → 53.688/79.381 | 224.335986mm | 3段/6边界，边界数不匹配，null |

六条Aframe是同一保存图在六个相关分支中的放行，不是六个独立对象或六次独立几何发现，不能将误长相加当独立证据。该图最大band越界约0.233861834px，落在声明q内，却含224.336mm容差外几何；像素残差不是GT物理误差，也未进一步定位具体错误形态。新规则没有生成误段，而是把strict之前拒绝的原含误段输出恢复了；仍属相对strict的新增错误，四条chair收益不能抵消这一预声明失败。

另86条共同几何不变，全部native保持。相对10/18原legacy clean结果仍有12条召回退化：chair504 baseline/boundary四条native回空后的base回退，以及Aframe504原clean八条继续被拒绝。因此既有局部正确恢复，也没有解决完整系统退化。

## 4. 决策与下一步

保留本轮四条chair恢复及六条Aframe错误恢复的证据，停止量化容忍单独决定整条曲线准入的升级；detector q有来源不意味着输出有限范围安全。不缩q追这批成绩，不替换band/轴，不改历史失败，不开启准备中的新RGB/GPU实验。

下一轮优先研究实际选轴与有限支持之间的约束，使用已保存证据另冻结新路线后先跑对应反例；不按0.233861834px改阈值挽救。当前没有标定不确定度模型或未见RGB验证；10/30断杆RGB仍只有准备。G2约70%、总约55%，未验收；工作包75/75/75/50/75、证据0/5完成与5项进行中保持。

## 5. 产物与身份

原run位于`.runtime/experiments/g2-quantized-band-admission-dev-20261101-001/`。五项主日志`20261101-g2-main-001.md/json`；runner日志`20261101-g2-quantized-runner-001.md/json`；测试审查`20261101-g2-quantized-band-review-001.md`及unit001/002收据均在`.runtime/work-logs/`。[最新交接](../HANDOFF-2026-11-01.md)记录下一轮入口。

- plan SHA：`e54c77ed406988e84aed85fde205b413a0a99a980664773ce9d730e46032eeee`。
- config SHA：`139266774db27f21913e1a8006dfef33a75b456e9a4702493f0bfad6127a16ad`。
- 核心SHA：`42930cc751e77666db52877c45a18f2a954a7212a9a05fa41963252d4d365049`。
- 公共评价17,627,341字节，SHA：`87976f23eea7360dc16dde7ac6fd19dd12df29cb09e6c33ae33f76c068ae2776`，精确副本、无额外评分。
