# G2：候选搜索预算单因素开发（2026-10-23）

状态：`g2-seeded-search-dev-20261023-001`已完成freeze、normal与evaluate，三个命令均exit0。96行完整库存包括原48行（24complete、24failed）及新48行（48complete、0failed），两组评分错误均0。**主代理淘汰stroke-seeded-pair-1作为稳定替换：预算超限解除，但共同读出退化，执行完成不等于修复成功。G2工作粗估约70%、总进度约55%，G2未验收。**

## 固定问题与实验边界

basket01/truss01昨日已见结果，本轮是单因素开发/诊断，不新增独立测试或盲测。唯一开发因素为context proposal family：只从同一候选线支持该view全部标记的标注view候选线进行跨view配对产生seed，匹配仍用原完整pool。此路线改变了候选提出方式，`equivalent_to_all_pair_search=false`，不能称原穷举等价加速。

沿用原RGB、相机、标注、四份prediction与原native几何，reader、boundary实现与物理评分固定；实际新增context4次、boundary精修4次、共同readout48次，DA3/RGB标定/原native重拟合/标注修订均0。boundary精修属于本轮实际工作，不混写成全部拟合调用为0。旧稳定源码保持不变，全部缓存失败保留。

两处理分辨率504/756，原图640×480，756是上采样而非新拍摄信息；reader尺度0.0025/0.005为相机跨度比例。六臂及两尺度全部保留，物理评分沿用25mm容差、2mm采样、尺寸参考世界坐标且不另对齐。normal的`gt_read=false`，完整正常/失败库存形成后evaluate才读GT；本报告仅格式化完成产物。

## 冻结身份与候选规模

| 身份 | SHA-256 |
|---|---|
| protocol | `d0b466647b56a057a3ca3c07fcf6432be1bed79f15c86aebf53c741f96e5c500` |
| plan | `242608f0e6c4a572d7db684264333647b791e8b15a7f5ef33e23f31bb68458fa` |
| cached-normal | `675b9be7522a7fd515d88b5822e8ef117a1502d47a26d073e5c83846ad4826f9` |
| 来源normal | `3aed5b214d9e27525477990c9d4edfa511e57b3147308ce1397ae4eeb9223536` |
| 本轮normal | `b290e0976639eb57b19679fe741884615533c658bb8fb2cab587fa8ae2ee9d89` |
| evaluation / 公共JSON | `441b3c625630a2017f4f8fcdc1d9a153ff83bfb21212960ddd5d6526719770a4` |

原库存来自`g2-independent-objects-20261022-001/normal.json`，本轮统一评价，未复制旧scores作方法输入。原4次DA3及normal内部922.7823713秒归昨日source cost owner；不计本轮新增，也不补写成历史成本为0。

| snapshot | 全pool | 原配对数 | 各view seed数 | 实际seed配对 | feasible/chain | search_complete（仅新family） | context SHA |
|---|---|---:|---|---:|---:|---|---|
| basket01-504 | 309/205/139/278/335 | 628210 | 4/0/0/2/0 | 8 | 3/3 | true | `015b671b7ac95dc46330ce0348e0c55b77e787514e5adbfb6669357b1820505b` |
| basket01-756 | 309/205/139/278/335 | 628210 | 4/0/0/2/0 | 8 | 3/3 | true | `b26a835c61d8f199941cf1ec0bbded1a73a682c2283a01d6a53f05f1ae87bb9f` |
| truss01-504 | 164/95/49/160/310 | 222631 | 1/0/0/2/0 | 2 | 2/2 | true | `3079b596aa65de7bc46de50705fae72761bb0078339b687dddeac7543e7ed72f` |
| truss01-756 | 164/95/49/160/310 | 222631 | 1/0/0/2/0 | 2 | 2/2 | true | `95454cf6e5f26acc61ea7f25c36cf23e111ec0378c3ae6ec49b3dde7a83ba069` |

四个新context均无raw-union fallback，但`search_complete=true`只表示新受限family已跑完；不说明保留全部原条件解、确认目标身份或保证几何正确。basket为4×2=8个seed pairs，truss为1×2=2个；原maximum_pairs仍为500000，匹配仍用各自原pool。

## 全部96行

R/P单位%，误长/端点单位mm。共同误长是容差外共同预测长度，原生误新增是容差外原生patch长度；两者分开。`—`严格保留null：缓存失败不可评分、空结果P不可定义、边界数不匹配端点不可测均不填0。新base的native_state=not_applicable，因此原生指标保持null；旧base沿用原记录的空原生R0/Pnull，不能为排版统一而改写。

表中boundary=baseline_boundary，TLS=depth_tls_single_span，RANSAC=depth_ransac_single_span；原生末列为段数/来源（error及not_applicable直接列状态）。缓存共同失败24行、新共同空输出12行（basket756全部臂），不得把新48complete称作48个有效修复。

### basket01 / 504 / 缓存原normal

| # | arm | 尺度 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源状态 |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 1 | base | 0.0025 | error/— | — / — | — / — | — / — | — / — | —/error |
| 2 | base | 0.005 | error/— | — / — | — / — | — / — | — / — | —/error |
| 3 | baseline | 0.0025 | error/— | — / — | — / — | — / — | — / — | —/error |
| 4 | baseline | 0.005 | error/— | — / — | — / — | — / — | — / — | —/error |
| 5 | cylinder_support | 0.0025 | error/— | — / — | — / — | — / — | — / — | —/error |
| 6 | cylinder_support | 0.005 | error/— | — / — | — / — | — / — | — / — | —/error |
| 7 | TLS | 0.0025 | error/— | — / — | — / — | — / — | — / — | —/error |
| 8 | TLS | 0.005 | error/— | — / — | — / — | — / — | — / — | —/error |
| 9 | RANSAC | 0.0025 | error/— | — / — | — / — | — / — | — / — | —/error |
| 10 | RANSAC | 0.005 | error/— | — / — | — / — | — / — | — / — | —/error |
| 11 | boundary | 0.0025 | error/— | — / — | — / — | — / — | — / — | —/error |
| 12 | boundary | 0.005 | error/— | — / — | — / — | — / — | — / — | —/error |

### basket01 / 504 / 新seeded-search

| # | arm | 尺度 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源状态 |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 49 | base | 0.0025 | complete/2 | 0.000 / 0.000 | 325.021 / — | — / — | — / — | —/not_applicable |
| 50 | base | 0.005 | complete/2 | 0.000 / 0.000 | 344.605 / — | — / — | — / — | —/not_applicable |
| 51 | baseline | 0.0025 | complete/2 | 0.000 / 0.000 | 325.021 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 52 | baseline | 0.005 | complete/2 | 0.000 / 0.000 | 344.605 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 53 | cylinder_support | 0.0025 | complete/2 | 0.000 / 0.000 | 325.021 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 54 | cylinder_support | 0.005 | complete/2 | 0.000 / 0.000 | 344.605 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 55 | TLS | 0.0025 | complete/2 | 0.000 / 0.000 | 325.021 / — | 0.000 / 0.000 | 1501.150 / 678.882 | 1/accepted_change |
| 56 | TLS | 0.005 | complete/2 | 0.000 / 0.000 | 344.605 / — | 0.000 / 0.000 | 1501.150 / 678.882 | 1/accepted_change |
| 57 | RANSAC | 0.0025 | complete/2 | 0.000 / 0.000 | 325.021 / — | 0.000 / 0.000 | 709.320 / 784.046 | 1/accepted_change |
| 58 | RANSAC | 0.005 | complete/2 | 0.000 / 0.000 | 344.605 / — | 0.000 / 0.000 | 709.320 / 784.046 | 1/accepted_change |
| 59 | boundary | 0.0025 | complete/2 | 0.000 / 0.000 | 325.021 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 60 | boundary | 0.005 | complete/2 | 0.000 / 0.000 | 344.605 / — | 0.000 / — | 0.000 / — | 0/rejected |

### basket01 / 756 / 缓存原normal

| # | arm | 尺度 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源状态 |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 13 | base | 0.0025 | error/— | — / — | — / — | — / — | — / — | —/error |
| 14 | base | 0.005 | error/— | — / — | — / — | — / — | — / — | —/error |
| 15 | baseline | 0.0025 | error/— | — / — | — / — | — / — | — / — | —/error |
| 16 | baseline | 0.005 | error/— | — / — | — / — | — / — | — / — | —/error |
| 17 | cylinder_support | 0.0025 | error/— | — / — | — / — | — / — | — / — | —/error |
| 18 | cylinder_support | 0.005 | error/— | — / — | — / — | — / — | — / — | —/error |
| 19 | TLS | 0.0025 | error/— | — / — | — / — | — / — | — / — | —/error |
| 20 | TLS | 0.005 | error/— | — / — | — / — | — / — | — / — | —/error |
| 21 | RANSAC | 0.0025 | error/— | — / — | — / — | — / — | — / — | —/error |
| 22 | RANSAC | 0.005 | error/— | — / — | — / — | — / — | — / — | —/error |
| 23 | boundary | 0.0025 | error/— | — / — | — / — | — / — | — / — | —/error |
| 24 | boundary | 0.005 | error/— | — / — | — / — | — / — | — / — | —/error |

### basket01 / 756 / 新seeded-search

| # | arm | 尺度 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源状态 |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 61 | base | 0.0025 | complete/0 | 0.000 / — | 0.000 / — | — / — | — / — | —/not_applicable |
| 62 | base | 0.005 | complete/0 | 0.000 / — | 0.000 / — | — / — | — / — | —/not_applicable |
| 63 | baseline | 0.0025 | complete/0 | 0.000 / — | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 64 | baseline | 0.005 | complete/0 | 0.000 / — | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 65 | cylinder_support | 0.0025 | complete/0 | 0.000 / — | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 66 | cylinder_support | 0.005 | complete/0 | 0.000 / — | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 67 | TLS | 0.0025 | complete/0 | 0.000 / — | 0.000 / — | 0.000 / 0.000 | 1508.924 / 683.990 | 1/accepted_change |
| 68 | TLS | 0.005 | complete/0 | 0.000 / — | 0.000 / — | 0.000 / 0.000 | 1508.924 / 683.990 | 1/accepted_change |
| 69 | RANSAC | 0.0025 | complete/0 | 0.000 / — | 0.000 / — | 0.000 / 0.000 | 1374.735 / 1304.886 | 1/accepted_change |
| 70 | RANSAC | 0.005 | complete/0 | 0.000 / — | 0.000 / — | 0.000 / 0.000 | 1374.735 / 1304.886 | 1/accepted_change |
| 71 | boundary | 0.0025 | complete/0 | 0.000 / — | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 72 | boundary | 0.005 | complete/0 | 0.000 / — | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |

### truss01 / 504 / 缓存原normal

| # | arm | 尺度 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源状态 |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 25 | base | 0.0025 | complete/12 | 93.091 / 100.000 | 0.000 / — | 0.000 / — | 0.000 / — | 0/base |
| 26 | base | 0.005 | complete/6 | 96.121 / 100.000 | 0.000 / — | 0.000 / — | 0.000 / — | 0/base |
| 27 | baseline | 0.0025 | complete/12 | 93.091 / 100.000 | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 28 | baseline | 0.005 | complete/6 | 96.121 / 100.000 | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 29 | cylinder_support | 0.0025 | complete/12 | 93.091 / 100.000 | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 30 | cylinder_support | 0.005 | complete/6 | 96.121 / 100.000 | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 31 | TLS | 0.0025 | complete/12 | 93.091 / 100.000 | 0.000 / — | 0.000 / 0.000 | 1634.204 / 288.901 | 1/accepted_change |
| 32 | TLS | 0.005 | complete/6 | 96.121 / 100.000 | 0.000 / — | 0.000 / 0.000 | 1634.204 / 288.901 | 1/accepted_change |
| 33 | RANSAC | 0.0025 | complete/12 | 93.091 / 100.000 | 0.000 / — | 1.939 / 2.184 | 804.529 / 1318.142 | 1/accepted_change |
| 34 | RANSAC | 0.005 | complete/6 | 96.121 / 100.000 | 0.000 / — | 1.939 / 2.184 | 804.529 / 1318.142 | 1/accepted_change |
| 35 | boundary | 0.0025 | complete/12 | 93.091 / 100.000 | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 36 | boundary | 0.005 | complete/6 | 96.121 / 100.000 | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |

### truss01 / 504 / 新seeded-search

| # | arm | 尺度 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源状态 |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 73 | base | 0.0025 | complete/9 | 80.606 / 87.116 | 168.713 / — | — / — | — / — | —/not_applicable |
| 74 | base | 0.005 | complete/4 | 95.879 / 100.000 | 0.000 / — | — / — | — / — | —/not_applicable |
| 75 | baseline | 0.0025 | complete/9 | 80.606 / 87.116 | 168.713 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 76 | baseline | 0.005 | complete/4 | 95.879 / 100.000 | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 77 | cylinder_support | 0.0025 | complete/9 | 80.606 / 87.116 | 168.713 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 78 | cylinder_support | 0.005 | complete/4 | 95.879 / 100.000 | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 79 | TLS | 0.0025 | complete/9 | 80.606 / 87.116 | 168.713 / — | 0.000 / 0.000 | 1634.204 / 288.901 | 1/accepted_change |
| 80 | TLS | 0.005 | complete/4 | 95.879 / 100.000 | 0.000 / — | 0.000 / 0.000 | 1634.204 / 288.901 | 1/accepted_change |
| 81 | RANSAC | 0.0025 | complete/9 | 79.515 / 85.892 | 184.756 / — | 1.939 / 2.184 | 804.529 / 1318.142 | 1/accepted_change |
| 82 | RANSAC | 0.005 | complete/4 | 95.879 / 100.000 | 0.000 / — | 1.939 / 2.184 | 804.529 / 1318.142 | 1/accepted_change |
| 83 | boundary | 0.0025 | complete/9 | 80.606 / 87.116 | 168.713 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 84 | boundary | 0.005 | complete/4 | 95.879 / 100.000 | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |

### truss01 / 756 / 缓存原normal

| # | arm | 尺度 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源状态 |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 37 | base | 0.0025 | complete/2 | 100.000 / 100.000 | 0.000 / — | 0.000 / — | 0.000 / — | 0/base |
| 38 | base | 0.005 | complete/1 | 100.000 / 100.000 | 0.000 / 14.958 | 0.000 / — | 0.000 / — | 0/base |
| 39 | baseline | 0.0025 | complete/2 | 100.000 / 100.000 | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 40 | baseline | 0.005 | complete/1 | 100.000 / 100.000 | 0.000 / 14.958 | 0.000 / — | 0.000 / — | 0/rejected |
| 41 | cylinder_support | 0.0025 | complete/2 | 100.000 / 100.000 | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 42 | cylinder_support | 0.005 | complete/1 | 100.000 / 100.000 | 0.000 / 14.958 | 0.000 / — | 0.000 / — | 0/rejected |
| 43 | TLS | 0.0025 | complete/2 | 100.000 / 100.000 | 0.000 / — | 0.000 / 0.000 | 1632.303 / 256.000 | 1/accepted_change |
| 44 | TLS | 0.005 | complete/1 | 100.000 / 100.000 | 0.000 / 14.958 | 0.000 / 0.000 | 1632.303 / 256.000 | 1/accepted_change |
| 45 | RANSAC | 0.0025 | complete/2 | 100.000 / 100.000 | 0.000 / — | 100.000 / 100.000 | 0.000 / 19.885 | 1/accepted_change |
| 46 | RANSAC | 0.005 | complete/1 | 100.000 / 100.000 | 0.000 / 14.920 | 100.000 / 100.000 | 0.000 / 19.885 | 1/accepted_change |
| 47 | boundary | 0.0025 | complete/2 | 100.000 / 100.000 | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 48 | boundary | 0.005 | complete/1 | 100.000 / 100.000 | 0.000 / 14.958 | 0.000 / — | 0.000 / — | 0/rejected |

### truss01 / 756 / 新seeded-search

| # | arm | 尺度 | 共同状态/段数 | 共同R/P % | 共同误长/端点 mm | 原生R/P % | 原生误新增/端点 mm | 原生段数/来源状态 |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 85 | base | 0.0025 | complete/2 | 100.000 / 100.000 | 0.000 / — | — / — | — / — | —/not_applicable |
| 86 | base | 0.005 | complete/2 | 100.000 / 100.000 | 0.000 / — | — / — | — / — | —/not_applicable |
| 87 | baseline | 0.0025 | complete/2 | 100.000 / 100.000 | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 88 | baseline | 0.005 | complete/2 | 100.000 / 100.000 | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 89 | cylinder_support | 0.0025 | complete/2 | 100.000 / 100.000 | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 90 | cylinder_support | 0.005 | complete/2 | 100.000 / 100.000 | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 91 | TLS | 0.0025 | complete/2 | 100.000 / 100.000 | 0.000 / — | 0.000 / 0.000 | 1632.303 / 256.000 | 1/accepted_change |
| 92 | TLS | 0.005 | complete/2 | 100.000 / 100.000 | 0.000 / — | 0.000 / 0.000 | 1632.303 / 256.000 | 1/accepted_change |
| 93 | RANSAC | 0.0025 | complete/2 | 100.000 / 100.000 | 0.000 / — | 100.000 / 100.000 | 0.000 / 19.885 | 1/accepted_change |
| 94 | RANSAC | 0.005 | complete/1 | 100.000 / 100.000 | 0.000 / 12.768 | 100.000 / 100.000 | 0.000 / 19.885 | 1/accepted_change |
| 95 | boundary | 0.0025 | complete/2 | 100.000 / 100.000 | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |
| 96 | boundary | 0.005 | complete/2 | 100.000 / 100.000 | 0.000 / — | 0.000 / — | 0.000 / — | 0/rejected |

## 成对结果与主代理判定

- 主代理另对已保存的链成员做只读核验：truss原完整搜索的19条条件后正链，新方法两分辨率均仅保留其中2条，且新assignments是原集合子集。此处证实proposal family收窄会丢失已有正链，不能称等价加速。basket旧搜索不完整，其0条不能当成完整旧解集。全部8组对象×分辨率×尺度中，新boundary与新base共同segments数组逐项完全相同。
- basket预算失败解除，但504所有臂共同R/P均0/0，细/粗误长325.021/344.605mm；756所有臂共同输出为空，R0/Pnull。原缓存24失败不可评分，不能把缺失分数当0后声称提升。
- truss504的base/boundary细轨由旧R93.091/P100退至R80.606/P87.116，误长168.713mm；粗轨R95.879/P100，旧粗恢复率为96.121%。本轮boundary仍未带来相对base的净收益。
- truss756 base/boundary虽仍R/P100/100，粗轨由旧1段/端点14.958mm变成2段/端点null；不能用覆盖率遮掉连通与端点退化。两尺度都保留。
- 原生TLS/RANSAC继续沿用既有几何，其各自正负结果完整列在表中；baseline/cylinder/boundary的新原生来源均为rejected，不能把基底读出或既有对照当成新补丁恢复。

主代理结论：**不采用stroke-seeded-pair-1作为稳定替换，停止这条窄seed路线，不继续扫参数。**减少候选数没有证明原条件解不遗漏，且本轮实际发生共同读出退化。稳定实现、旧失败、强基底下零补丁收益结论全部保留。下一轮需要提出具有“不漏原条件解”依据的筛除/预算方案，不能再次仅缩seed并声称等价；这两个对象仍已见，后续开发不冒称新独立确认。

## 实际成本与失败口径

| 阶段 | exit | 外层墙钟s | 内部s |
|---|---:|---:|---:|
| freeze | 0 | 1101.4532582 | — |
| normal | 0 | 139.0154357 | 134.0191384 |
| evaluate | 0 | 5.0305585 | 0.9405594 |

freeze外层异常耗时**1101.4532582秒**照录；收据起止为2026-10-23T12:07:50.7036076+08:00→12:26:11.9804283+08:00，未提供内部子步骤计时，原因未确定。原时间戳和elapsed字段均保留，不把整段耗时归因候选算法，也不隐去。normal内部134.0191384秒/外层139.0154357秒；本轮包含缓存复用与不同proposal family，不能拿整体与昨日模型批次计算加速比。

| worker | exit | 外层墙钟s | 缓存几何加载s | 新context s | boundary精修s | reader初始化s | 12次共同readout s |
|---|---:|---:|---:|---:|---:|---:|---:|
| basket01-504 | 0 | 29.426 | 4.713 | 12.770 | 0.011 | 5.461 | 2.035 |
| basket01-756 | 0 | 41.485 | 9.929 | 12.679 | 0.012 | 13.963 | 0.626 |
| truss01-504 | 0 | 25.651 | 4.759 | 8.074 | 0.010 | 5.109 | 3.470 |
| truss01-756 | 0 | 35.411 | 9.287 | 7.877 | 0.010 | 10.645 | 3.080 |

各阶段子项位于worker墙钟之内，不重复累加为新总时长。四worker均exit0，实际context4、boundary精修4、readout48；新DA3/标定/原native重拟合/标注修订/物理DeepSeek均0。无新模型GPU峰值测量，不能把昨日allocator显存改成今天0MiB。昨日4次模型及标注成本见[10/22完整报告](2026-10-22-g2-independent-objects.md)。

缓存48行仍24complete/24failed、新48行48complete/0failed，两个track评分错误均0；合计72complete/24failed，但不将该库存计数解释为成功率。新basket756的12行空输出属于执行完成的空结果，区别于原24行错误。新原生base8行not_applicable、24行rejected空patch、16行accepted_change既有TLS/RANSAC；所有原始状态保留。

## 公共结果与阶段进度

[公共结果JSON](results/2026-10-23-g2-seeded-search.json)精确复制本run evaluation，2,442,610字节，SHA-256 `441b3c625630a2017f4f8fcdc1d9a153ff83bfb21212960ddd5d6526719770a4`。未删改任意行、null或数字；上表仅显示百分比与mm，不重新评分。原run含plan/frozen-manifest、cached-normal、normal/evaluation、四worker capture及各自context.json；命令收据为`.runtime/work-logs/20261023-g2-seeded-{freeze,normal,evaluate}-001-command.json`。

G2工作包粗档更新为协议75、强基线75、单因素消融75、独立对象50、读取/失败/成本75，平均约70%；按既定Gate工作权重总进度粗估约55%。负结果增加已完成开发证据，不表示方法成功、验收通过或时间保证。五项证据仍全部进行中、完成0/5；本轮没有新增独立对象测试。

结果助手仅读完成normal/evaluation/context与收据进行机械格式化和原字节复制，未读取原始GT、运行模型或重算评分。主代理负责本节研究判定与进度；Codex内部子代理与物理DeepSeek分开记录。动作日志：`.runtime/work-logs/20261023-g2-seeded-search-report-results-001.md/json`。
