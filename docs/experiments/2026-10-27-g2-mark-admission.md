# G2：原标记输出准入开发结果（2026-10-27）

状态：7项核心反例一次通过、Ruff通过；freeze/normal/evaluate各一次、全部exit0。run `g2-mark-admission-dev-20261027-001`完整96行，两轨各48complete/0failed、评分错误0。新轨12abstained、12parent_empty、24admitted，准入errors0。执行完成和空输出不等于目标恢复；G2约70%、总进度约55%，未验收。

## 固定边界与正常来源

执行定义见[协议](2026-10-27-g2-mark-admission-protocol.md)。模块`creator_eval.rgb_mark_admissibility_readout`，版本`measured-band-admission-1`。检查的是无限selected actual TLS轴在各mark行的投影是否落入原band；不要求也不证明有限输出段实际覆盖所有mark行，不证明目标身份。支持旧full/compact graph，不重选另轴。

每band原图像素数值容差精确为`64 * np.finfo(float).eps * max(1, abs(left), abs(right), abs(projected_x))`，几何px容差为0。原segments与记录轴的共线契约用`64 * eps * max(1, max(abs(segments)), max(abs(center)))`米；这是数值一致性检查。投影退化/无法确定时abstain；非空输出缺合法model、非法元数据或与轴不共线时抛ValueError并记失败。原empty/error/unmeasurable父状态原样保留，不借准入改写成成功。

本轮预先固定采用10/24 run `g2-safe-pruned-search-dev-20261024-001`的`normal.json`中完整`safe_pruned_search`48行，复制为cached_parent，并对同样48行执行mark_admission。选择的是预定来源轨道，不按行状态/分数筛选。10/24的cached_original48（其中24历史失败）没有重复拼入本96行；历史失败继续保存在10/22和10/24原run及报告中。本轮不复制旧evaluation分数作正常输入。

原RGB、RGB参考标记导出相机、原marks、保存context、原base/graph身份不变。新增4次projection-view恢复和48次graph准入；新DA3、RGB标定、context搜索、boundary精修、full-point reader、原native拟合、marks修改及物理DeepSeek均0。basket/truss为已见开发对象，非新独立测试。

## 检查、冻结身份与成本

测试收据`.runtime/work-logs/20261027-g2-mark-admission-checks-001.json`：7项核心反例一次通过，内部0.059秒/外层1.6661586秒；Ruff外层0.4824973秒、exit0。覆盖full/compact格式、所有marks/views约束、原band而非中心吸附、边界数值容差、非法model/不共线失败、原empty/error/unmeasurable保持及有限碎段/空隙保持。测试前静态发现的缺model字段异常类型已由主代理修正；实际测试调用只有一次，无失败调用。

| 身份 | SHA-256 |
|---|---|
| 新protocol | `d8b41985e664da59b72632334b230b6d1f82f068c02b4f9ce5554a6a5eed2744` |
| 新plan | `d2edde10506c3ad6872c6e8508fd4f7e1e667de98d793c3f3e14a90038538fc0` |
| cached-normal | `a2e4206a4f2d162f9940084578cd03014c9e230579e2e80ac64df49560b434be` |
| 新normal | `d804a590cf850d792de92a48cbfd735037d126e5abeff8e9cfebd7c40e76de3a` |
| 10/24来源normal | `361d51782513ca2e97fbc40532013f25d762d8bf813189977c66f0bea818e2a8` |

| 阶段 | 内部总秒 | 内部操作分项秒 | 命令外层秒 | exit |
|---|---:|---:|---:|---:|
| freeze | 8.7486793 | 未提供分项 | 14.2136277 | 0 |
| normal | 1.6008973 | execution 1.1950640 | 3.1617586 | 0 |
| evaluate | 0.3896900 | scoring 0.2273062 | 1.8050341 | 0 |

| 快照 | 恢复view调用 | 准入调用 | view恢复秒 | 快照总秒 | 准入状态 |
|---|---:|---:|---:|---:|---|
| basket01-504 | 1 | 12 | 0.2830415 | 0.2969419 | abstained=12 |
| basket01-756 | 1 | 12 | 0.3364358 | 0.3394154 | parent_empty=12 |
| truss01-504 | 1 | 12 | 0.2417233 | 0.2895715 | admitted=12 |
| truss01-756 | 1 | 12 | 0.2191240 | 0.2534027 | admitted=12 |

内部操作包含于阶段总计，view恢复包含于快照总计，不重复相加。freeze无递归祖先审计、无未使用base数组哈希、GT读取false；normal不重新加载全点云运行reader。命令起止与实测墙钟见`.runtime/work-logs/20261027-g2-mark-admission-{freeze,normal,evaluate}-001-command.json`，各快照见本run `*-capture.json`。

历史成本另归来源：10/24 parent内部170.3143679秒，4context/4boundary/48reader；更早10/22有4次DA3及标注成本，见[来源模型报告](2026-10-22-g2-independent-objects.md)和[直接parent报告](2026-10-24-g2-safe-pruned-search.md)。本轮0新模型不表示历史模型免费；未记录新的GPU峰值，不能以旧allocator峰值填充。原640×480 RGB不变，756是处理上采样；不将不同工作量的本轮墙钟与旧含模型或全reader批次比较为加速比。

## 准入结果与解释

basket504的12行全部因所选无限轴违背原bands而abstain。base fine的6个band均contradicted，最大excess18.914986px，远大于约4.55e-12px的浮点容差；coarse同样拒绝。原共同两段输出变为空：fine/coarse误长325.021/344.605mm降为0，但R始终0，P从0变null。这是保守拒绝造成的错误输出减少，不是精度提高或目标恢复。

主代理最终只读审计见`.runtime/work-logs/20261027-g2-main-001.json`：全部48对`native_*`字段（含评分）逐字段相同，truss24行共同`segments`数组完全相同；basket756的12行parent_empty保持原空输出，12行abstained均由原非空转空，因此新轨总空输出24行。本轮不重新拟合或寻找另轴，原生拒绝与原生TLS/RANSAC正负结果均未因共同准入改变。有限段覆盖所有mark行、跨视图同一杆身份及basket真实几何恢复仍未由这个准入证明。

## 全部96行

直接格式化本轮评价，不重算评分。fine/coarse为相机跨度比例0.0025/0.005；R/P为百分比，误长与端点为mm，显示三位小数；精确值/null在公共JSON。共同误长是容差外预测长度，原生列为原生误新增；端点边界数不匹配保持null。complete/0为空，不等于失败；abstained、parent_empty、admitted分别记录，新base原生N/A保持null。cached_parent的“parent”表示未施加本轮准入。

cylinder=`cylinder_support`，TLS=`depth_tls_single_span`，RANSAC=`depth_ransac_single_span`，boundary=`baseline_boundary`。每行原生末列为段数/来源状态；base N/A为无原生指标，rejected为原生拒绝，accepted_change为既有拟合产物。

### basket01 / 504 / cached_parent（12行）

| 臂 | 尺度 | 准入 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | parent | complete/2 | 0.000/0.000 | 325.021/null | null/null | null/null | 0/N/A |
| base | coarse | parent | complete/2 | 0.000/0.000 | 344.605/null | null/null | null/null | 0/N/A |
| baseline | fine | parent | complete/2 | 0.000/0.000 | 325.021/null | 0.000/null | 0.000/null | 0/rejected |
| baseline | coarse | parent | complete/2 | 0.000/0.000 | 344.605/null | 0.000/null | 0.000/null | 0/rejected |
| cylinder | fine | parent | complete/2 | 0.000/0.000 | 325.021/null | 0.000/null | 0.000/null | 0/rejected |
| cylinder | coarse | parent | complete/2 | 0.000/0.000 | 344.605/null | 0.000/null | 0.000/null | 0/rejected |
| TLS | fine | parent | complete/2 | 0.000/0.000 | 325.021/null | 0.000/0.000 | 1501.150/678.882 | 1/accepted_change |
| TLS | coarse | parent | complete/2 | 0.000/0.000 | 344.605/null | 0.000/0.000 | 1501.150/678.882 | 1/accepted_change |
| RANSAC | fine | parent | complete/2 | 0.000/0.000 | 325.021/null | 0.000/0.000 | 709.320/784.046 | 1/accepted_change |
| RANSAC | coarse | parent | complete/2 | 0.000/0.000 | 344.605/null | 0.000/0.000 | 709.320/784.046 | 1/accepted_change |
| boundary | fine | parent | complete/2 | 0.000/0.000 | 325.021/null | 0.000/null | 0.000/null | 0/rejected |
| boundary | coarse | parent | complete/2 | 0.000/0.000 | 344.605/null | 0.000/null | 0.000/null | 0/rejected |

### basket01 / 504 / mark_admission（12行）

| 臂 | 尺度 | 准入 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | abstained | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/N/A |
| base | coarse | abstained | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/N/A |
| baseline | fine | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| baseline | coarse | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| cylinder | fine | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| cylinder | coarse | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| TLS | fine | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1501.150/678.882 | 1/accepted_change |
| TLS | coarse | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1501.150/678.882 | 1/accepted_change |
| RANSAC | fine | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 709.320/784.046 | 1/accepted_change |
| RANSAC | coarse | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 709.320/784.046 | 1/accepted_change |
| boundary | fine | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| boundary | coarse | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/rejected |

### basket01 / 756 / cached_parent（12行）

| 臂 | 尺度 | 准入 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | parent | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/N/A |
| base | coarse | parent | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/N/A |
| baseline | fine | parent | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| baseline | coarse | parent | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| cylinder | fine | parent | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| cylinder | coarse | parent | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| TLS | fine | parent | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1508.924/683.990 | 1/accepted_change |
| TLS | coarse | parent | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1508.924/683.990 | 1/accepted_change |
| RANSAC | fine | parent | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1374.735/1304.886 | 1/accepted_change |
| RANSAC | coarse | parent | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1374.735/1304.886 | 1/accepted_change |
| boundary | fine | parent | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| boundary | coarse | parent | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/rejected |

### basket01 / 756 / mark_admission（12行）

| 臂 | 尺度 | 准入 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/N/A |
| base | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/N/A |
| baseline | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| baseline | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| cylinder | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| cylinder | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| TLS | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1508.924/683.990 | 1/accepted_change |
| TLS | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1508.924/683.990 | 1/accepted_change |
| RANSAC | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1374.735/1304.886 | 1/accepted_change |
| RANSAC | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1374.735/1304.886 | 1/accepted_change |
| boundary | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| boundary | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/null | 0.000/null | 0/rejected |

### truss01 / 504 / cached_parent（12行）

| 臂 | 尺度 | 准入 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | parent | complete/12 | 93.091/100.000 | 0.000/null | null/null | null/null | 0/N/A |
| base | coarse | parent | complete/6 | 96.121/100.000 | 0.000/null | null/null | null/null | 0/N/A |
| baseline | fine | parent | complete/12 | 93.091/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| baseline | coarse | parent | complete/6 | 96.121/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| cylinder | fine | parent | complete/12 | 93.091/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| cylinder | coarse | parent | complete/6 | 96.121/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| TLS | fine | parent | complete/12 | 93.091/100.000 | 0.000/null | 0.000/0.000 | 1634.204/288.901 | 1/accepted_change |
| TLS | coarse | parent | complete/6 | 96.121/100.000 | 0.000/null | 0.000/0.000 | 1634.204/288.901 | 1/accepted_change |
| RANSAC | fine | parent | complete/12 | 93.091/100.000 | 0.000/null | 1.939/2.184 | 804.529/1318.142 | 1/accepted_change |
| RANSAC | coarse | parent | complete/6 | 96.121/100.000 | 0.000/null | 1.939/2.184 | 804.529/1318.142 | 1/accepted_change |
| boundary | fine | parent | complete/12 | 93.091/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| boundary | coarse | parent | complete/6 | 96.121/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/rejected |

### truss01 / 504 / mark_admission（12行）

| 臂 | 尺度 | 准入 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | admitted | complete/12 | 93.091/100.000 | 0.000/null | null/null | null/null | 0/N/A |
| base | coarse | admitted | complete/6 | 96.121/100.000 | 0.000/null | null/null | null/null | 0/N/A |
| baseline | fine | admitted | complete/12 | 93.091/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| baseline | coarse | admitted | complete/6 | 96.121/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| cylinder | fine | admitted | complete/12 | 93.091/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| cylinder | coarse | admitted | complete/6 | 96.121/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| TLS | fine | admitted | complete/12 | 93.091/100.000 | 0.000/null | 0.000/0.000 | 1634.204/288.901 | 1/accepted_change |
| TLS | coarse | admitted | complete/6 | 96.121/100.000 | 0.000/null | 0.000/0.000 | 1634.204/288.901 | 1/accepted_change |
| RANSAC | fine | admitted | complete/12 | 93.091/100.000 | 0.000/null | 1.939/2.184 | 804.529/1318.142 | 1/accepted_change |
| RANSAC | coarse | admitted | complete/6 | 96.121/100.000 | 0.000/null | 1.939/2.184 | 804.529/1318.142 | 1/accepted_change |
| boundary | fine | admitted | complete/12 | 93.091/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| boundary | coarse | admitted | complete/6 | 96.121/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/rejected |

### truss01 / 756 / cached_parent（12行）

| 臂 | 尺度 | 准入 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | parent | complete/2 | 100.000/100.000 | 0.000/null | null/null | null/null | 0/N/A |
| base | coarse | parent | complete/1 | 100.000/100.000 | 0.000/14.958 | null/null | null/null | 0/N/A |
| baseline | fine | parent | complete/2 | 100.000/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| baseline | coarse | parent | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/null | 0.000/null | 0/rejected |
| cylinder | fine | parent | complete/2 | 100.000/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| cylinder | coarse | parent | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/null | 0.000/null | 0/rejected |
| TLS | fine | parent | complete/2 | 100.000/100.000 | 0.000/null | 0.000/0.000 | 1632.303/256.000 | 1/accepted_change |
| TLS | coarse | parent | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/0.000 | 1632.303/256.000 | 1/accepted_change |
| RANSAC | fine | parent | complete/2 | 100.000/100.000 | 0.000/null | 100.000/100.000 | 0.000/19.885 | 1/accepted_change |
| RANSAC | coarse | parent | complete/1 | 100.000/100.000 | 0.000/14.920 | 100.000/100.000 | 0.000/19.885 | 1/accepted_change |
| boundary | fine | parent | complete/2 | 100.000/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| boundary | coarse | parent | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/null | 0.000/null | 0/rejected |

### truss01 / 756 / mark_admission（12行）

| 臂 | 尺度 | 准入 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | admitted | complete/2 | 100.000/100.000 | 0.000/null | null/null | null/null | 0/N/A |
| base | coarse | admitted | complete/1 | 100.000/100.000 | 0.000/14.958 | null/null | null/null | 0/N/A |
| baseline | fine | admitted | complete/2 | 100.000/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| baseline | coarse | admitted | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/null | 0.000/null | 0/rejected |
| cylinder | fine | admitted | complete/2 | 100.000/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| cylinder | coarse | admitted | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/null | 0.000/null | 0/rejected |
| TLS | fine | admitted | complete/2 | 100.000/100.000 | 0.000/null | 0.000/0.000 | 1632.303/256.000 | 1/accepted_change |
| TLS | coarse | admitted | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/0.000 | 1632.303/256.000 | 1/accepted_change |
| RANSAC | fine | admitted | complete/2 | 100.000/100.000 | 0.000/null | 100.000/100.000 | 0.000/19.885 | 1/accepted_change |
| RANSAC | coarse | admitted | complete/1 | 100.000/100.000 | 0.000/14.920 | 100.000/100.000 | 0.000/19.885 | 1/accepted_change |
| boundary | fine | admitted | complete/2 | 100.000/100.000 | 0.000/null | 0.000/null | 0.000/null | 0/rejected |
| boundary | coarse | admitted | complete/1 | 100.000/100.000 | 0.000/14.958 | 0.000/null | 0.000/null | 0/rejected |

## 主代理判定与阶段状态

保留`measured-band-admission-1`作为保守输出准入开发候选：拒绝违背已有标记的旧selected actual轴，减少basket504的错误输出，同时保持truss原共同结果。它不新增正确几何、不改变原native、不替代目标身份消解；不升级稳定补丁、不宣称G2或独立泛化通过。

下一轮优先检验将原marks用于native association歧义消解：先形成证据与反例再冻结，不放松唯一性或留一重投影约束。原marks只提供正前景成员信息，不能直接当三维对应或借GT选中候选。此次没有目标恢复/独立验证闭合，五工作包仍75/75/75/50/75；**G2约70%、总进度约55%，未验收**。

## 公开产物与记录

[公共JSON](results/2026-10-27-g2-mark-admission.json)逐字节复制本run `evaluation.json`，4,260,574字节；SHA-256 `88549608ba3183f909d5e62fcaa7f7871d526f2e444c2c53a40f38c9d8033e7c`。评价核验truth manifest SHA `2c2253e3904b356d1824b9ae238e53b15992cbe7e56079ab530215891b490832`，报告助手未读取原始GT。完整输入检查、反例及冻结/执行收据分别保留，不用报告覆盖原始失败或null。

动作日志`.runtime/work-logs/20261027-g2-mark-admission-report-{prep,results}-001.md/json`；输入检查日志`20261027-g2-input-inspection-001.md/json`。本助手只格式化已完成产物，未运行模型、搜索、reader或评分，未修改冻结输入/源码/原run。主代理负责最终研究判定、主日志、journal与[最新交接](../HANDOFF-2026-10-27.md)；物理DeepSeek0，Codex内部子代理另计。
