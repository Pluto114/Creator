# G2：全pair必要条件门控开发（2026-10-24）

状态：8项核心反例/契约检查一次全部通过，相关Ruff通过；freeze/normal/evaluate均exit0。96行完整保留：新48行complete、0失败、0评分错误，缓存48行中24complete/24failed。运行ID为`g2-safe-pruned-search-dev-20261024-001`，方法版本`stroke-safe-pruned-pair-1`。当前工作粗估**G2约70%、总进度约55%**，G2未验收。

## 固定边界

执行定义见[本轮协议](2026-10-24-g2-safe-pruned-search-protocol.md)。保留全部原pair seeds；3D proposal按原公式投影，先以每个marked view中支持全部原marks的候选作必要匹配门控，幸存后仍走原完整池匹配、至少4-view与原conditioning。模块为`creator_eval.rgb_safe_pruned_chain_support`。

预算明确变更为raw enumeration≤1,000,000、full-match survivors≤500,000、survivor unconditioned signatures≤100,000，batch512、worker900秒；几何/匹配阈值不改。不能称预算完全不变或与旧预算失败/audit等价。目标仅为搜索完成时最终正链等价充分预算旧穷举。本轮两分辨率truss原19条正链集合与24个共同输出均完全保留；basket完成搜索但仍错读或空输出。basket没有充分预算旧穷举的正式完成参考，不能以旧预算失败的空集合证明等价。

两对象已见，属于开发/诊断。实际缓存10/22原48行（原24失败保留）加新48行，共96；实际4context、4boundary精修、48readout，0新DA3/标定/原native重拟合/marks修改。执行完成不等于几何恢复成功或新独立确认。

## 已执行测试与冻结身份

检查收据`.runtime/work-logs/20261024-g2-safe-pruned-checks-001.json`：`tests/test_g2_safe_pruned_search.py`执行1次，8项通过，内部1.837秒、外层6.7015237秒；相关Ruff exit0、外层1.3716659秒。构造的五view反例中窄seed为0条最终链，原穷举与safe保留同一条最终正链，safe枚举10对。随后GT前正式保留性检查确认两分辨率原truss19条正链集合完全一致；测试与正式样本核验分别记录，不能互相替代。

必要条件是每个marked view的原匹配集合M_v与全部marks共同supported候选集合S_v的交集非空；为空者不可能通过原conditioning。只去重完全相同的候选index tuple，不把不同成员合并；交集与这种去重可交换。等价性范围仍限完成时最终正链，原audit/预算失败不等价，说明性论证见[协议](2026-10-24-g2-safe-pruned-search-protocol.md)。

| 身份 | SHA-256 |
|---|---|
| protocol | `146e786627fd28618faeac911e3116cdfad294e7104c9679a0e2e62522fd390a` |
| plan | `6844b956f81b8d320aa5afa5d6bdcc868463dd5b2969dc0b868576fcae3c8546` |
| cached-normal | `675b9be7522a7fd515d88b5822e8ef117a1502d47a26d073e5c83846ad4826f9` |
| 来源normal | `3aed5b214d9e27525477990c9d4edfa511e57b3147308ce1397ae4eeb9223536` |

来源run为`g2-independent-objects-20261022-001`，原4次DA3及normal内部922.7823713秒仍归其source cost owner；不计本轮新增，不把历史成本补成0。

freeze命令`python -B scripts/run_g2_safe_pruned_search.py freeze --run-id g2-safe-pruned-search-dev-20261024-001` exit0，内部19.6865848秒、外层33.8880468秒；外层时间为2026-10-24T10:29:55.4671532+08:00→10:30:29.3641731+08:00。直接来源验证1遍，无递归祖先审计，gt_read=false。

| freeze内部子项 | 秒 |
|---|---:|
| protocol_validation | 0.0219373 |
| source_direct_frozen_verification | 3.8910805 |
| cached_inventory_validation | 0.1652580 |
| snapshot_binding_basket01_504 | 1.6752586 |
| snapshot_binding_basket01_756 | 2.2040278 |
| snapshot_binding_truss01_504 | 2.8062101 |
| snapshot_binding_truss01_756 | 2.9766304 |
| source_inventory_and_hashes | 2.1287583 |
| direct_input_hashes | 1.6507171 |
| write_protocol_and_source_snapshot | 1.8703081 |
| write_inventory_and_plan | 0.2962913 |

子项是内部总计的一部分，不与总计重复相加。计时来自run `freeze-timing.json`的`time.perf_counter`；命令收据为`.runtime/work-logs/20261024-g2-safe-pruned-freeze-001-command.json`。本轮已有分项不解释昨日1101.4532582秒的未知原因，不据两次整体freeze墙钟宣称候选算法加速。

## 实际搜索库存与成本

GT前保留性收据为`.runtime/work-logs/20261024-g2-safe-pruned-retention-001.json`（`gt_read=false`）：truss504/756各自原19条最终正链集合完全相同，六臂×两尺度×两分辨率共24个共同`segments`数组与10/22缓存逐项完全一致。这解决10/23窄seed漏链造成的退化，不构成所有输入上的实验穷尽证明。

| 对象/分辨率 | 原pool数量 | raw/实际枚举/非退化 | 门控拒绝 | full-match | 幸存未cond签名 | 最终正链 | search_complete |
|---|---|---:|---:|---:|---:|---:|---|
| basket01-504 | 309/205/139/278/335 | 628210/628210/628210 | 628184 | 26 | 5 | 5 | true |
| basket01-756 | 309/205/139/278/335 | 628210/628210/628210 | 628184 | 26 | 5 | 5 | true |
| truss01-504 | 164/95/49/160/310 | 222631/222631/222631 | 222601 | 30 | 22 | 19 | true |
| truss01-756 | 164/95/49/160/310 | 222631/222631/222631 | 222601 | 30 | 22 | 19 | true |

这里`original_chain_count`指门控幸存后的未conditioning签名数，不是原完整穷举audit的总签名数。四个context均完成、无raw fallback；full-match数量减少不表示省去raw pair枚举。预算失败行为、未conditioning审计与旧实现不同。basket的旧24行因原raw预算拒绝失败而保留null，不能按R=0解释旧失败或计算修复增益。

| 对象/分辨率 | context SHA-256 |
|---|---|
| basket01-504 | `49e57990e8c851a22f8f75b72acd2f68f7abb1fd3af37641d1587714fc9cca49` |
| basket01-756 | `8af8fdced7c833b3b769e2d884b27ad6b0efaa74fdae7a9110f4d0751885fd74` |
| truss01-504 | `03a908ea4f533238016fb49e3fef3b7456ad720b07a52f23ad2576411915a0e6` |
| truss01-756 | `51e8503d39e1ebe35f133195152737ee841b168f373bfeb5908b6be851fd869b` |

| 阶段 | 内部秒 | 命令外层秒 | exit |
|---|---:|---:|---:|
| freeze | 19.6865848 | 33.8880468 | 0 |
| normal | 170.3143679 | 174.7224027 | 0 |
| evaluate | 0.3970236 | 4.2385839 | 0 |

| worker | 外层秒 | 载入缓存几何秒 | context秒 | boundary秒 | reader初始化秒 | 12次readout秒 | exit/超时 |
|---|---:|---:|---:|---:|---:|---:|---|
| basket01-504 | 33.2677152 | 5.2657459 | 15.5837190 | 0.0131060 | 6.2785083 | 2.1225673 | 0/false |
| basket01-756 | 44.4668545 | 10.0534332 | 15.6571499 | 0.0113175 | 14.0074363 | 0.5943758 | 0/false |
| truss01-504 | 32.5272984 | 4.5763134 | 9.1708594 | 0.0121787 | 4.7745355 | 9.4964500 | 0/false |
| truss01-756 | 57.9731834 | 9.2714184 | 9.0947737 | 0.0127882 | 11.4051761 | 23.6100616 | 0/false |

内部阶段嵌套于worker/normal墙钟，不重复求和。本轮实测新增4次context、4次boundary精修、48次共同readout；新增DA3、RGB标定、原native重新拟合、标注修改、物理DeepSeek调用均0。normal内部170.3143679秒、外层174.7224027秒；评价内部0.3970236秒、外层4.2385839秒。原始命令时间与worker PID/launcher PID见同run的`*-capture.json`和命令收据。

复用的4个DA3快照、原native候选和RGB标定成本仍归10/22来源run；历史normal内部922.7823713秒及各worker推理/显存见[来源报告](2026-10-22-g2-independent-objects.md)。本轮没有新模型forward，不能把历史推理成本写成0；本轮未提供新的GPU物理峰值，不以历史allocator峰值冒充新峰值。输入仍为原640×480 RGB，756处理尺度是上采样，非新增高分辨率拍摄。复用原12点标注的历史助手墙钟145.7167886秒，不新增人工计时或人机加速比。

## 全部96行

下表直接格式化完整evaluation，不重新评分。R/P为共同恢复率/精确率或原生对应指标；误长为容差外预测曲线长度，原生列为原生误新增，单位mm；端点为boundary最大误差，边界数不匹配时仍为null。百分比与毫米仅显示三位小数，精确值在公共JSON。fine/coarse分别是相机跨度比例0.0025/0.005。`error`不是空输出；`complete/0`可为空输出；原生`rejected`与`accepted_change`分别为复用/精修产物的来源状态。新base原生`not_applicable`保持null；缓存旧base原生R0/Pnull保留历史格式，不统一改写。

臂名简写：cylinder=`cylinder_support`，TLS=`depth_tls_single_span`，RANSAC=`depth_ransac_single_span`，boundary=`baseline_boundary`；base与baseline保持原名。每行末列为原生段数/状态/来源。共同失败行段数0仅表示记录中空数组，所有指标仍null。

### basket01 / 504 / cached_original（12行）

| 臂 | 尺度 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/状态/来源 |
|---|---|---|---:|---:|---:|---:|---|
| base | fine | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| base | coarse | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| baseline | fine | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| baseline | coarse | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| cylinder | fine | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| cylinder | coarse | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| TLS | fine | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| TLS | coarse | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| RANSAC | fine | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| RANSAC | coarse | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| boundary | fine | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| boundary | coarse | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |

### basket01 / 504 / safe_pruned_search（12行）

| 臂 | 尺度 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/状态/来源 |
|---|---|---|---:|---:|---:|---:|---|
| base | fine | complete/2 | 0.000/0.000 | 325.021/null | null/null | null/null | 0/not_applicable/base |
| base | coarse | complete/2 | 0.000/0.000 | 344.605/null | null/null | null/null | 0/not_applicable/base |
| baseline | fine | complete/2 | 0.000/0.000 | 325.021/null | 0.000/null | 0.000/null | 0/complete/rejected |
| baseline | coarse | complete/2 | 0.000/0.000 | 344.605/null | 0.000/null | 0.000/null | 0/complete/rejected |
| cylinder | fine | complete/2 | 0.000/0.000 | 325.021/null | 0.000/null | 0.000/null | 0/complete/rejected |
| cylinder | coarse | complete/2 | 0.000/0.000 | 344.605/null | 0.000/null | 0.000/null | 0/complete/rejected |
| TLS | fine | complete/2 | 0.000/0.000 | 325.021/null | 0.000/0.000 | 1501.150/678.882 | 1/complete/accepted_change |
| TLS | coarse | complete/2 | 0.000/0.000 | 344.605/null | 0.000/0.000 | 1501.150/678.882 | 1/complete/accepted_change |
| RANSAC | fine | complete/2 | 0.000/0.000 | 325.021/null | 0.000/0.000 | 709.320/784.046 | 1/complete/accepted_change |
| RANSAC | coarse | complete/2 | 0.000/0.000 | 344.605/null | 0.000/0.000 | 709.320/784.046 | 1/complete/accepted_change |
| boundary | fine | complete/2 | 0.000/0.000 | 325.021/null | 0.000/null | 0.000/null | 0/complete/rejected |
| boundary | coarse | complete/2 | 0.000/0.000 | 344.605/null | 0.000/null | 0.000/null | 0/complete/rejected |

### basket01 / 756 / cached_original（12行）

| 臂 | 尺度 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/状态/来源 |
|---|---|---|---:|---:|---:|---:|---|
| base | fine | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| base | coarse | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| baseline | fine | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| baseline | coarse | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| cylinder | fine | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| cylinder | coarse | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| TLS | fine | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| TLS | coarse | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| RANSAC | fine | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| RANSAC | coarse | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| boundary | fine | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |
| boundary | coarse | error/0 | null/null | null/null | null/null | null/null | 0/error/worker_or_input_failed |

### basket01 / 756 / safe_pruned_search（12行）

| 臂 | 尺度 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/状态/来源 |
|---|---|---|---:|---:|---:|---:|---|
| base | fine | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/not_applicable/base |
| base | coarse | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/not_applicable/base |
| baseline | fine | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| baseline | coarse | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| cylinder | fine | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| cylinder | coarse | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| TLS | fine | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1508.924/683.990 | 1/complete/accepted_change |
| TLS | coarse | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1508.924/683.990 | 1/complete/accepted_change |
| RANSAC | fine | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1374.735/1304.886 | 1/complete/accepted_change |
| RANSAC | coarse | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1374.735/1304.886 | 1/complete/accepted_change |
| boundary | fine | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| boundary | coarse | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |

### truss01 / 504 / cached_original（12行）

| 臂 | 尺度 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/状态/来源 |
|---|---|---|---:|---:|---:|---:|---|
| base | fine | complete/12 | 93.091/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/base |
| base | coarse | complete/6 | 96.121/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/base |
| baseline | fine | complete/12 | 93.091/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| baseline | coarse | complete/6 | 96.121/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| cylinder | fine | complete/12 | 93.091/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| cylinder | coarse | complete/6 | 96.121/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| TLS | fine | complete/12 | 93.091/100.000 | 0.000/null | 0.000/0.000 | 1634.204/288.901 | 1/complete/accepted_change |
| TLS | coarse | complete/6 | 96.121/100.000 | 0.000/null | 0.000/0.000 | 1634.204/288.901 | 1/complete/accepted_change |
| RANSAC | fine | complete/12 | 93.091/100.000 | 0.000/null | 1.939/2.184 | 804.529/1318.142 | 1/complete/accepted_change |
| RANSAC | coarse | complete/6 | 96.121/100.000 | 0.000/null | 1.939/2.184 | 804.529/1318.142 | 1/complete/accepted_change |
| boundary | fine | complete/12 | 93.091/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| boundary | coarse | complete/6 | 96.121/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |

### truss01 / 504 / safe_pruned_search（12行）

| 臂 | 尺度 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/状态/来源 |
|---|---|---|---:|---:|---:|---:|---|
| base | fine | complete/12 | 93.091/100.000 | 0.000/null | null/null | null/null | 0/not_applicable/base |
| base | coarse | complete/6 | 96.121/100.000 | 0.000/null | null/null | null/null | 0/not_applicable/base |
| baseline | fine | complete/12 | 93.091/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| baseline | coarse | complete/6 | 96.121/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| cylinder | fine | complete/12 | 93.091/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| cylinder | coarse | complete/6 | 96.121/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| TLS | fine | complete/12 | 93.091/100.000 | 0.000/null | 0.000/0.000 | 1634.204/288.901 | 1/complete/accepted_change |
| TLS | coarse | complete/6 | 96.121/100.000 | 0.000/null | 0.000/0.000 | 1634.204/288.901 | 1/complete/accepted_change |
| RANSAC | fine | complete/12 | 93.091/100.000 | 0.000/null | 1.939/2.184 | 804.529/1318.142 | 1/complete/accepted_change |
| RANSAC | coarse | complete/6 | 96.121/100.000 | 0.000/null | 1.939/2.184 | 804.529/1318.142 | 1/complete/accepted_change |
| boundary | fine | complete/12 | 93.091/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| boundary | coarse | complete/6 | 96.121/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |

### truss01 / 756 / cached_original（12行）

| 臂 | 尺度 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/状态/来源 |
|---|---|---|---:|---:|---:|---:|---|
| base | fine | complete/2 | 100.000/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/base |
| base | coarse | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/null | 0.000/null | 0/complete/base |
| baseline | fine | complete/2 | 100.000/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| baseline | coarse | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/null | 0.000/null | 0/complete/rejected |
| cylinder | fine | complete/2 | 100.000/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| cylinder | coarse | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/null | 0.000/null | 0/complete/rejected |
| TLS | fine | complete/2 | 100.000/100.000 | 0.000/null | 0.000/0.000 | 1632.303/256.000 | 1/complete/accepted_change |
| TLS | coarse | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/0.000 | 1632.303/256.000 | 1/complete/accepted_change |
| RANSAC | fine | complete/2 | 100.000/100.000 | 0.000/null | 100.000/100.000 | 0.000/19.885 | 1/complete/accepted_change |
| RANSAC | coarse | complete/1 | 100.000/100.000 | 0.000/14.920 | 100.000/100.000 | 0.000/19.885 | 1/complete/accepted_change |
| boundary | fine | complete/2 | 100.000/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| boundary | coarse | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/null | 0.000/null | 0/complete/rejected |

### truss01 / 756 / safe_pruned_search（12行）

| 臂 | 尺度 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/状态/来源 |
|---|---|---|---:|---:|---:|---:|---|
| base | fine | complete/2 | 100.000/100.000 | 0.000/null | null/null | null/null | 0/not_applicable/base |
| base | coarse | complete/1 | 100.000/100.000 | 0.000/14.958 | null/null | null/null | 0/not_applicable/base |
| baseline | fine | complete/2 | 100.000/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| baseline | coarse | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/null | 0.000/null | 0/complete/rejected |
| cylinder | fine | complete/2 | 100.000/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| cylinder | coarse | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/null | 0.000/null | 0/complete/rejected |
| TLS | fine | complete/2 | 100.000/100.000 | 0.000/null | 0.000/0.000 | 1632.303/256.000 | 1/complete/accepted_change |
| TLS | coarse | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/0.000 | 1632.303/256.000 | 1/complete/accepted_change |
| RANSAC | fine | complete/2 | 100.000/100.000 | 0.000/null | 100.000/100.000 | 0.000/19.885 | 1/complete/accepted_change |
| RANSAC | coarse | complete/1 | 100.000/100.000 | 0.000/14.920 | 100.000/100.000 | 0.000/19.885 | 1/complete/accepted_change |
| boundary | fine | complete/2 | 100.000/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/complete/rejected |
| boundary | coarse | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/null | 0.000/null | 0/complete/rejected |

本轮新48行中，失败0、评分错误0；共同complete但空输出12行（basket756）。原生rejected空段24行，accepted_change16行，新base N/A8行。原native几何来自旧快照，只有boundary精修执行4次；这些原生结果不构成新拟合或新的独立测试。缓存48行保留24个worker失败，不能用本轮完成覆盖历史失败。

## 主代理判定与下一轮

保留`stroke-safe-pruned-pair-1`作为后续开发的搜索执行候选：它完成全部原pair枚举，并在两分辨率truss中保留原19条正链集合和全部24个共同输出，消除了10/23窄seed路线的相应退化。此判定不升级稳定补丁，不宣称完整G2、独立泛化或旧预算/audit行为等价。

basket504六臂共同R/P均0/0，fine/coarse误长分别325.021/344.605mm；basket756的12行共同输出全部为空，R0/Pnull。truss与10/22共同输出相同，base/boundary在504的fine/coarse为R93.091/96.121、P100；756两尺度R/P100/100，但fine两段端点null、coarse一段端点14.958mm，不能省略端点/分段条件。TLS与RANSAC原生正负结果已完整列入各表，不用原生分数代替共同结果。

主代理最终只读数组核验（`.runtime/work-logs/20261024-g2-main-001.json`）确认，两对象×两分辨率×两尺度的8组新boundary共同`segments`与新base严格相同，补丁无净收益。basket全部24个新共同`segments`也与10/23窄seed结果严格相同，新增到5条正链没有改变其几何结果；这仅是跨轮结果比较，本轮实际缓存/快照来源仍为10/22。搜索可执行性提高没有解决basket几何恢复失败。下一轮优先利用现有快照，检查basket正链/投影支持、3D base占用与原native拒绝之间的几何失败关系，不继续扫配对预算。basket/truss均为已见开发对象，未新增独立测试，不重开G1。

工作包粗档仍为协议75/强基线75/消融75/独立对象50/读取失败成本75；**G2约70%、总进度约55%，未验收**。本轮增加执行与保留性证据，但没有独立范围闭合，进度不涨。

## 公开产物与记录

[公共JSON](results/2026-10-24-g2-safe-pruned-search.json)逐字节复制本run `evaluation.json`，3,550,698字节，SHA-256：`127382f8aa0ac3f80aa390ad39616759451793e1ce9db8e13181b0bd16394ab5`。normal SHA为`361d51782513ca2e97fbc40532013f25d762d8bf813189977c66f0bea818e2a8`；评价核验的truth manifest SHA为`2c2253e3904b356d1824b9ae238e53b15992cbe7e56079ab530215891b490832`。此报告助手只读已完成评价/normal/context/收据并格式化，不重新读取原始GT、不重新评分、不运行模型，不改冻结输入、源码或原run。

动作日志：`.runtime/work-logs/20261024-g2-safe-pruned-report-{prep,freeze,results}-001.md/json`。主代理负责最终研究判定、journal、[最新交接](../HANDOFF-2026-10-24.md)及主线日志；三个Codex内部子代理与物理DeepSeek分开记账，本轮DeepSeek调用0。
