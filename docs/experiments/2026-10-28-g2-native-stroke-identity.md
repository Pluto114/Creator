# G2：原标记约束native身份关联开发结果（2026-10-28）

状态：8项核心反例一次通过，相关Ruff及runner配置JSON检查通过；freeze/normal/evaluate各一次、全部exit0。完整96行，两轨各48complete/0failed、评分错误0。run `g2-native-stroke-identity-dev-20261028-001`；实际parent48+新轨48=96。G2约70%、总进度约55%，未验收。

## 固定范围

见[执行协议](2026-10-28-g2-native-stroke-identity-protocol.md)。`rod_stroke_identity.select_stroke_identity`仅在预先固定的保存候选域之间（baseline原selected+alternatives：basket5/truss1；cylinder原`methods[cylinder_support].proposal`经one-pass drop/筛选后：basket2/truss0），用全部原marks进行身份选择；候选先过原finite/LOO/cylinder门控。只有一个完全supported且没有其他possible候选才接受，unknown竞争者阻塞。保持原唯一性/留一约束，不把marks当对应点或拟合。

native支持继承`_anchor_support`：检查finite投影y区间覆盖和固定selected measured band包含mark不确定区间，不是actual axis在每个mark处的精确x认证。共同轨仍后接10/27轴准入，不把这两种检查混为一谈。

唯一性仅限上述两臂保存候选域，不代表全部43条unique线或full pool唯一性；marks不能找回此前cap8、投影去重、support竞争者/轮廓筛选丢弃的候选。对象已见，非新独立验证。selector不改所选有限几何，并不保证相对父输出native不变。

## 配对来源、库存与冻结身份

直接来源10/27正常`mark_admission`完整48行，按预先指定轨道取全部行，不从旧评价复制分数或按状态筛选。新轨base/TLS/RANSAC24行缓存，baseline/cylinder/native boundary24行受影响；native变化时才重算共同graph，保持10/27共同输出准入。旧10/22/10/24的失败历史保留，不重复拼入本96行。

8核心反例仅执行一次、exit0：内部0.338秒、外层3.7831692秒；测试/selector Ruff外层1.3840970秒、exit0。runner Ruff一次通过、配置JSON解析通过，未单列该项时长。反例涵盖真实build_anchor_proposals少于4 fit view的原几何拒绝；不代表正式数据恢复或全pool身份证明。收据为`20261028-g2-native-stroke-checks-001.json`及`20261028-g2-native-stroke-runner-001.json`。

| 冻结身份 | SHA-256 |
|---|---|
| protocol/config | `b96d04d9890c250ee6ecd20ebb0907cbbb98175c955ab1950e6c23234cd87b31` |
| plan | `e3db34fb35bc70c9e15e876892ee5253c11014f42520614367b3d1cff69c55d8` |
| cached-normal | `e0947b588296b434ea39ee4562c79b2b6e6b643c066c2321ad6a4abf6877514a` |

freeze内部20.1919119秒、外层34.8473672秒，exit0；无递归祖先审计、GT读取false。计时与命令见run `freeze-timing.json`及`.runtime/work-logs/20261028-g2-native-stroke-identity-freeze-001-command.json`。新normal SHA `cf3636bb934a96d88df883c3a4e08d3e943e3bb58f1a2f227a85f6fa008a3a28`；完整库存与实测调用见下文。

## 实际候选与身份选择

各快照的identity收据为run内`<case>-<res>/<family>-identity.json`，完整proposal与原有限/留一/cylinder拒绝另存同目录。下表为保存集合内的结果，不能推为全部43条unique线或完整图像pool的唯一性。

| 快照/臂 | 保存proposal数 | 原ordinal状态 | supported/possible | 所选ordinal | identity结果 |
|---|---:|---|---:|---:|---|
| basket01-504/baseline | 5 | 0:supported; 1:contradicted; 2:geometric_rejection; 3:geometric_rejection; 4:geometric_rejection | 1/1 | 0 | accepted |
| basket01-504/cylinder_support | 2 | 0:supported; 1:contradicted | 1/1 | 0 | accepted |
| basket01-756/baseline | 5 | 0:supported; 1:contradicted; 2:geometric_rejection; 3:geometric_rejection; 4:geometric_rejection | 1/1 | 0 | accepted |
| basket01-756/cylinder_support | 2 | 0:supported; 1:contradicted | 1/1 | 0 | accepted |
| truss01-504/baseline | 1 | 0:geometric_rejection | 0/0 | null | rejected |
| truss01-504/cylinder_support | 0 | 空集合 | 0/0 | null | rejected |
| truss01-756/baseline | 1 | 0:geometric_rejection | 0/0 | null | rejected |
| truss01-756/cylinder_support | 0 | 空集合 | 0/0 | null | rejected |

basket两分辨率baseline均为ordinal0 supported、1 contradicted、2/3/4 geometric_rejection；cylinder均为0 supported、1 contradicted。因此在保存的合法候选域中选择ordinal0，原marks没有重新拟合或移动其几何。truss baseline的既有有限/留一门控拒绝继续保留，cylinder原保存集合为空；没有通过放宽原几何门控获得输出。

主代理最终只读审计`.runtime/work-logs/20261028-g2-main-001.json`确认：只有basket的baseline/cylinder/boundary×两分辨率×两尺度共12条共同geometry改变，其余36条完整graph与父缓存完全一致；truss24条共同和native几何逐项相同。全部8个对象/分辨率/尺度条件中，baseline、cylinder、boundary的native及common几何两两相同，不能把恢复归为boundary独有收益。

## 实际调用与成本

| 工作项 | 本轮实际次数/行数 |
|---|---:|
| context/观测恢复 | 4 |
| bundle build | 8 |
| finite proposal build | 16 |
| identity选择 | 8 |
| boundary精修 | 4 |
| 完整共同reader | 12 |
| 新axis admission调用 | 12 |
| 新轨缓存graph | 36 |
| 新DA3/RGB标定/图像证据提取/association搜索/context搜索/depth控制重拟合/marks修改/DeepSeek | 均0 |

新轨admission状态计数为36admitted/6abstained/6parent_empty，其中包含缓存graph携带的状态，不是执行了48次新准入；实际新reader和准入都只有basket改变几何的12条。4次native boundary是真实调用，但没有产生相对baseline/cylinder额外几何变化。有限候选处理属于本轮新增工作，不沿用10/27“native重算0”的旧成本口径。

| 阶段 | 内部总秒 | 内部操作分项秒 | 命令外层秒 | exit |
|---|---:|---:|---:|---:|
| freeze | 20.1919119 | 未提供分项 | 34.8473672 | 0 |
| normal | 54.1761673 | execution 51.3892803 | 58.1743083 | 0 |
| evaluate | 1.9389829 | scoring 1.1613594 | 5.4641802 | 0 |

| 快照 | 快照总秒 | 恢复秒 | baseline/cylinder finite秒 | baseline/cylinder identity秒 | boundary秒 | base/reader初始化秒 | 新reader秒之和 | 新准入秒之和 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| basket01-504 | 16.4135299 | 5.9188481 | 1.5241082/0.8033037 | 0.0870281/0.0683875 | 0.0555096 | 6.3682876 | 1.4277330 | 0.0179167 |
| basket01-756 | 25.4680437 | 6.0346488 | 1.7155239/0.7037580 | 0.0709158/0.0726167 | 0.0577564 | 14.7228562 | 1.9611849 | 0.0180089 |
| truss01-504 | 4.6822298 | 3.9347968 | 0.3618234/0.0054523 | 0.0158484/0.0146828 | 0.0052382 | —（缓存） | 0.0000000 | 0.0000000 |
| truss01-756 | 4.5821406 | 3.9251302 | 0.3535822/0.0067430 | 0.0152058/0.0143537 | 0.0053876 | —（缓存） | 0.0000000 | 0.0000000 |

reader与准入秒数仅求和原行内已记录的新调用时间，未重跑；各分项包含于快照/阶段总计，不重复相加。truss每快照恢复1/bundle2/finite1/identity2/boundary1，reader/admission0、缓存12；basket每快照恢复1/bundle2/finite7/identity2/boundary1，reader/admission各6、缓存6。原始阶段命令见`.runtime/work-logs/20261028-g2-native-stroke-identity-{freeze,normal,evaluate}-001-command.json`，快照收据见本run `<case>-<res>/capture.json`。

父成本仍归10/27：normal内部1.6008973秒、48次准入；更早10/24为170.3143679秒和4context/4boundary/48reader，10/22含4次DA3及原标注成本。旧成本不抹零，不与本轮不同工作量计算整体速度比；本轮没有新GPU峰值测量。原640×480 RGB不变，756是处理上采样，不是新高分辨率拍摄。所有失败/超时/重试按原收据保存，本轮行失败0，不据此删除历史失败。

## 配对收益与剩余误差

basket的baseline/cylinder/boundary在两分辨率、两尺度共12条从父空输出变为1段；共同与原生均R99.8571429%、P100%、误长0，按原25mm曲线容差与2mm评分间距。native长度1.353386739m，相对truth 1.4m短46.6133mm，最大端点误差27.8285mm；共同504 coarse最大端点误差27.9094mm，其余约27.8285mm。曲线容差下高覆盖率不能写为100%恢复或精确端点。

basket base/TLS/RANSAC的共同输出仍为空；其原native TLS/RANSAC正负结果继续保留，不能用新候选收益替它们改分数。truss24共同输出全部复用，baseline/cylinder/boundary native仍拒绝；504共同fine/coarse R93.091/96.121%、P100%且端点null，756两尺度R/P100/100、fine两段端点null、coarse一段端点14.958mm（RANSAC共同coarse为14.920mm）。

## 全部96行

下表直接格式化已完成evaluation，不重新评分。fine/coarse为相机跨度比例0.0025/0.005；R/P为百分比，误长与最大端点误差为mm。显示三位小数，公共JSON保留精确值及null。共同误长与原生误新增分列，端点数不匹配保持null。complete/0是空输出，native rejected与执行失败分开；base原生N/A保持null。

cylinder=`cylinder_support`，TLS=`depth_tls_single_span`，RANSAC=`depth_ransac_single_span`，boundary=`baseline_boundary`。准入状态是graph的保存状态，可能来自缓存，不代表本轮新调用。原生末列为段数/来源状态。

### basket01 / 504 / cached_parent（12行）

| 臂 | 尺度 | 准入状态 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源 |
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

### basket01 / 504 / native_stroke_identity（12行）

| 臂 | 尺度 | 准入状态 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | abstained | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/N/A |
| base | coarse | abstained | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/N/A |
| baseline | fine | admitted | complete/1 | 99.857/100.000 | 0.000/27.829 | 99.857/100.000 | 0.000/27.829 | 1/accepted |
| baseline | coarse | admitted | complete/1 | 99.857/100.000 | 0.000/27.909 | 99.857/100.000 | 0.000/27.829 | 1/accepted |
| cylinder | fine | admitted | complete/1 | 99.857/100.000 | 0.000/27.829 | 99.857/100.000 | 0.000/27.829 | 1/accepted |
| cylinder | coarse | admitted | complete/1 | 99.857/100.000 | 0.000/27.909 | 99.857/100.000 | 0.000/27.829 | 1/accepted |
| TLS | fine | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1501.150/678.882 | 1/accepted_change |
| TLS | coarse | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1501.150/678.882 | 1/accepted_change |
| RANSAC | fine | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 709.320/784.046 | 1/accepted_change |
| RANSAC | coarse | abstained | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 709.320/784.046 | 1/accepted_change |
| boundary | fine | admitted | complete/1 | 99.857/100.000 | 0.000/27.829 | 99.857/100.000 | 0.000/27.829 | 1/accepted |
| boundary | coarse | admitted | complete/1 | 99.857/100.000 | 0.000/27.909 | 99.857/100.000 | 0.000/27.829 | 1/accepted |

### basket01 / 756 / cached_parent（12行）

| 臂 | 尺度 | 准入状态 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源 |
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

### basket01 / 756 / native_stroke_identity（12行）

| 臂 | 尺度 | 准入状态 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源 |
|---|---|---|---|---:|---:|---:|---:|---|
| base | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/N/A |
| base | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | null/null | null/null | 0/N/A |
| baseline | fine | admitted | complete/1 | 99.857/100.000 | 0.000/27.829 | 99.857/100.000 | 0.000/27.829 | 1/accepted |
| baseline | coarse | admitted | complete/1 | 99.857/100.000 | 0.000/27.829 | 99.857/100.000 | 0.000/27.829 | 1/accepted |
| cylinder | fine | admitted | complete/1 | 99.857/100.000 | 0.000/27.829 | 99.857/100.000 | 0.000/27.829 | 1/accepted |
| cylinder | coarse | admitted | complete/1 | 99.857/100.000 | 0.000/27.829 | 99.857/100.000 | 0.000/27.829 | 1/accepted |
| TLS | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1508.924/683.990 | 1/accepted_change |
| TLS | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1508.924/683.990 | 1/accepted_change |
| RANSAC | fine | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1374.735/1304.886 | 1/accepted_change |
| RANSAC | coarse | parent_empty | complete/0 | 0.000/null | 0.000/null | 0.000/0.000 | 1374.735/1304.886 | 1/accepted_change |
| boundary | fine | admitted | complete/1 | 99.857/100.000 | 0.000/27.829 | 99.857/100.000 | 0.000/27.829 | 1/accepted |
| boundary | coarse | admitted | complete/1 | 99.857/100.000 | 0.000/27.829 | 99.857/100.000 | 0.000/27.829 | 1/accepted |

### truss01 / 504 / cached_parent（12行）

| 臂 | 尺度 | 准入状态 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源 |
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

### truss01 / 504 / native_stroke_identity（12行）

| 臂 | 尺度 | 准入状态 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源 |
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

| 臂 | 尺度 | 准入状态 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源 |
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

### truss01 / 756 / native_stroke_identity（12行）

| 臂 | 尺度 | 准入状态 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源 |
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

保留`retained-native-stroke-identity-1`作为native身份接入开发候选：本轮在已有marks及保存有限候选范围内，恢复basket此前拒绝的12条共同/原生输出，并保持truss结果。稳定补丁未升级，baseline/cylinder/boundary相同的结果不能算boundary新增收益；唯一性不扩张到此前筛除的候选或全pool。

下一轮优先明确候选保留范围，并为冻结方法准备未见数据确认；不为端点残差扫阈值，不放松唯一性、原有限段或留一重投影约束。两个对象已见，当前收益是开发证据，独立范围仍未闭合。工作包仍75/75/75/50/75，**G2约70%、总进度约55%，未验收**；0/5证据项完成、5项进行中。

## 公开产物与记录

[公共JSON](results/2026-10-28-g2-native-stroke-identity.json)逐字节复制本run `evaluation.json`，4,816,379字节；SHA-256 `5f7a24452b908ad5c8b16f5f455489540e5c260ba10abe2eacb387106ff11df6`。评价核验truth manifest SHA `2c2253e3904b356d1824b9ae238e53b15992cbe7e56079ab530215891b490832`。报告助手只读完成产物并格式化，没有读取原始GT、重评分、重跑模型或修改旧来源。

动作日志`.runtime/work-logs/20261028-g2-native-stroke-identity-report-{prep,freeze,results}-001.md/json`。主代理负责最终研究审计、journal和[最新交接](../HANDOFF-2026-10-28.md)；物理DeepSeek调用0，Codex内部子代理另计。
