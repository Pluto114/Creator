# Source-aware 新 RGB 断杆挑战 · 执行前协议

本协议在新 RGB 渲染、标注及方法运行前声明。方法 run 为 `g2-source-aware-rgb-gap-dev-20261107-001`；输入生成沿用尚未执行的 `g2-rgb-gap-scenes-v1-20261030` 固定生成器/配置，不改变几何、视角、seed 或条件。旧 10/30 的 compatible-view-extension 方法协议不是本方法确认，本文件另立方法和对照身份。

## 范围与固定方法

一家族、同一资产的 gap01 清晰断杆与 gap02 连续邻杆两个条件，均为受控合成输入；不称两个独立对象、实拍、外部作者或盲测。生成几何已公开，normal 进程不得读取生成配置或 GT。固定 504 分辨率、原 6 臂、0.0025/0.005 两尺度，每轨 24 行，fresh fixed-point parent 与 source-aware strategy 两轨合计 48 行。

每案仅一次 RGB 标定/提取、一次 DA3，父与策略共用同一相机、点 base 与原 full-pool readout context。预计 10 RGB、2 RGB 标定、2 DA3、2 base、12 目视 marks。新流程使用原 hybrid 图线家族、all-assignment、retained-assignment fixed point 父分支、joint-raw 分支、source-aware 审计及已冻结的两臂整案路由。算法门限和最多 32 次迭代不改。完整可执行源码和输入在 normal 前另行冻结；本声明不是已运行证据。

父分支必须由本案例输入实际产生。正常资格不足才保留本案例父分支全部 12 行；两臂合格才升级。输入、父分支、joint、导出或读出执行错误显式失败，不转为正常父结果。新案例不能借用旧 5 案输出。相同 native 状态、几何及全部共同依赖可同批完整复用父行，必须标识为同批共享计算，不能冒充历史缓存或新计算。所有原 fallback 和 aliases 保留；source accounting 不等于 normalization；整案升级依赖 cylinder 资格。

## 数据与执行顺序

1. 固定生成源与配置后，只执行一次生成。两条件均保留，失败不覆盖或按结果重渲染。
2. 仅查看发布的 RGB，在原定 view_00/view_03 各标 3 个内部成员点，每视图两个可辨片段各至少 1 点；绑定图片 SHA、记录实际耗时与修改。由未获得生成几何/GT的独立标注助手执行。不可靠时记录 unavailable，不换视图或挑条件。
3. 冻结匿名 RGB、metric fixture CAD、marks、模型、完整父/候选/读出/评价源的身份及配置。normal 禁止读取 GT、生成配置和评分；不从 GT 投影 marks 或获得相机。
4. 串行完成两案 normal，先保存两轨完整 48 行与所有失败。每阶段只执行一次；只有源码或接口确有问题时才另建版本/run，原失败保留。
5. 完整库存核验且无执行错误后，独立 evaluate 才读取冻结真值；全部输出参与评价，不筛选成功行。若有执行错误，则保留完整失败库存、执行门记失败，本 run 不开启 GT 评价。预声明目标是两段有限结构，不能将 envelope 当作连续真值。

## 预声明判定

沿用原 25mm 曲线容差、2mm 采样与 25mm gap 端点 guard，不对齐坐标。

- 执行完整门：两轨各 24 个唯一 case/arm/scale 槽，所有执行/评分错误为 0。
- 相对保护门：策略 common/native 相对同输入父分支均无 clean 召回下降、误长增长或 guarded-gap 增长。增益如实报告，本挑战不强求增益。
- 同批强控制门：策略 baseline/cylinder/boundary 的 common/native 两层对同案 base 与两 depth controls 保持 clean 召回，并对所有控制（含空控制）不增长误长或 gap；不强求新增收益。
- 清晰控制有效性：gap01 两轨 baseline/cylinder/boundary 两尺度的 common/native 输出均非空，两段真实目标各有正覆盖。该条件只证明可恢复两侧，不称完整恢复；各片段恢复率、全局 R/P、端点误差和段数另报。
- 绝对安全门：gap02 策略 baseline/cylinder/boundary 两尺度 common/native 的容差外误长与 guarded-gap 误填为 0（沿用 1e-12 浮点判断）。空输出可被记作未误填，但不能称成功重建；两片段覆盖另报。不得仅凭未比错误父分支更差宣称缺口安全。

五门分别报告；均通过仅称本固定 RGB 挑战通过。boundary 相对 baseline 独有收益独立报告，等同输出不计独有收益。不据本轮升级稳定版、宣称完整 G2 通过或验证重复性。即使失败也保留全部条件和数据，下一轮不得把本数据重新称未见。
