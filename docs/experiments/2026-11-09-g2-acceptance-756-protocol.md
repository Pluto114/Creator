# G2 当前方法 756 强对照：冻结协议

用户要求继续推进验收。前批当前版本五案504两次fresh计算已完成；本批在旧算法、原图、提示、读取尺度及评分口径不变条件下补合理756处理配置。实际工程D:/Creator-newage，新run `g2-acceptance-756-dev-20261109-001`。本文件、config、runner、evaluator及加载源码均在prepare冻结，旧文件/失败不可覆盖。

## 范围与正常计算

固定r01/r02/r03/chair01/aframe01、原25张640×480 RGB、既有30个内部标记、同一公开参考CAD与方法配置。LARGE756/seed0/PYTHONHASHSEED0，每案一次新RGB校准、新DA3推理、新完整点云和父/策略计算；单GPU顺序5个独立worker。每轨5案×6臂×2尺度=60行，父60+策略60=120槽。臂为base、baseline、cylinder_support、depth_tls_single_span、depth_ransac_single_span、baseline_boundary，尺度为camera_span×0.0025/0.005。原50配置+10boundary均完整，不按case/臂/尺度/分数删行。

每worker预算1800秒，无自动重试、降分辨率、减少视图或替换模型兜底。失败/超时/OOM保留全部计划槽及退出、进程树清理状态；执行失败不是空预测。已有OwnedProcess监督只结束本worker及其后代，清理未完成停止后续dispatch但填全失败库存。所有120槽和输入/产物绑定通过前，禁止GT/evaluation/目标生成数据读取。

原输入loader的504默认值只在新runner的prepare、冻结前显式设为756。实际DA3输入参数、报告、预测数组、base帧尺寸与行标签均核756；不能只改label。安装版upper_bound_resize先640×480→756×567，patch14 nearest_multiple平局取上产生756×574。期望depth/conf形状[5,574,756]；异常形状显式失败，不静默裁剪。导出相机按实际宽/高分别缩放回640×480，点云按真实预测shape/导出K/E生成。旧仅支持504的camera-lineage profile不用于756认证。

756超过原图640长边，是同信息的处理上采样，不是新增拍摄细节。处理分辨率变化也可能改变网络预测、相机导出浮点舍入及其native几何；本批是整个处理配置对照，不宣称只改变采样密度或证明真实相机精度。不存在新输入标注或GT相机替代。

父与策略共享本次fresh snapshot，精确相同native输入可依旧pipeline复用本次父整行，单列新算/复用数及不重复相加的计时。旧504点云/预测/patch/正常结果不能进入756重建。正常记录仍保存原生与共同输出、前级graph、路由、来源、空/拒绝和失败状态。

## 旧504比较与评价隔离

参考预先固定前批`g2-acceptance-replay-dev-20261109-002`的repeat0，normal SHA `e6b60146095239062c35ccad433b837fb24501b0b3aec79308fdda75c752fd9c`，evaluation SHA `c6d5a711b6c1122187a761146af50e6e13711dacb88468e0c42166625667407a`。repeat1已有精确输出一致证据，只作历史重复性背景，不择优、平均或当本批新计算。冻结config只存已知path/SHA，normal阶段不打开旧evaluation。

先验证当前756全部正常库存与5worker输出绑定，才读取预声明GT和旧504评价。旧评分去掉两个新增`*_evaluation`字段后须逐行精确回绑旧normal；真值SHA/物理口径一致。复用旧504评分明确记录，不能计作新评分；756所有适用几何重新评分，同一评价内部精确几何可以共享计算并单列计数。新报告仍完整保留两轨120行，不剔除负例。

参考plan SHA同时固定为`98702a7ea3dedf970ccb39672bfc935c8aa8f272ad4d4ebcd00f2a4874167a7a`。跨分辨率评价核cases/direct_hashes、method、CAD、anchors、local_model及环境一致；共享算法与安装上游源码SHA逐项匹配。新增装配/配置/协议自然不同，不要求两份完整source_hashes映射相同，不能借此放过共同算法漂移。实际导出相机允许随处理配置产生已披露的舍入差异。

固定原`fixture_physical_metrics.POLICY`：25mm曲线容差、2mm采样、25mm gap端点guard，既定米制坐标无评价再拟合；指标差epsilon=1e-12不改。base native是complete/base/空段且not applicable，不能当恢复成功或方法失败。

本批一次development gate沿前批同定义：零执行/评分错；策略共同输出相对同批base/TLS/RANSAC无clean召回损失、无false/gap增长；baseline或boundary相对base至少一项恢复增益；策略相对同臂父方法共同及适用native也满足保护。native与简单拟合、boundary独有贡献另列，无论正负都报告。不存在事后新阈值或为756降标准。

跨分辨率单列：504→756父与策略各自同臂比较；756 base/TLS/RANSAC与504三个策略方法的逐case/scale common/native比较。`control_covers_504_candidate_recovery`只表示既定epsilon下指标可用、召回不低且false/gap不增；段数、boundary匹配/端点误差、总长必须独立保留，不能由恢复覆盖推论有限结构全面优胜。若强base或简单拟合关闭局部恢复优势，就据实际结果收窄贡献，不能换成更弱对照。

## 完整性、成本与结论

冻结旧算法相关模块及新增装配/测试/协议的本轮精确源码清单、原输入、权重锁、安装上游提交、环境和随机状态。冻结现有TF32/线程/确定性设置，不改为新配置。原native-flow写入前仅对现有内存JSON生成增量收据，原写入后生产者SHA保留；不额外重扫新大native文件，不打开旧gap02大native或旧native归档。其他小产物/二进制数组按绑定校验。

逐worker记录wall及嵌套RGB/模型加载推理/integration/native/control/context/readout；进程冷启动不等于OS缓存冷启动。父/策略共享费用不重复相加；旧504成本引用其实际历史记录，复用不是零成本重建。GPU peak allocated/reserved只表模型进程PyTorch allocator范围；主机峰值、整卡其他进程及native计算与序列化分拆未测则null，不补0。756 OOM或超时也是本配置结果，禁止静默回退。

单次756不提供756同机重复性，`repeatability_verified`保持false或未评估原因，不调用两轮比较器制造通过。独立审查使用另写逻辑核完整库存/来源/公开指标门算术，不冒充新增GT评分或独立对象。DeepSeek仅在批准的源码快照范围审查比较口径，不读实际GT/评分。

这仍是已见合成开发强对照，不是独立实拍、未见对象或跨机器验证。r01/r02/r03同一程序对象族；原30标记是既有助手内部提示，不是新实测人工劳动或侧轮廓认证。本批不使用圆柱物理排除主张、不改旧输出192/来源213未决结论。formal_G2_GO与stable_promotion_allowed保持false。根据结果更新强对照和限制证据，不自动关闭完整G2五项状态。
