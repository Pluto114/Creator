# 第七轮：保存候选池固定支持规范化

`g2-self-consistent-pool-dev-20261105-001` 已完整结束，结论为**正常结构负结果，停止后级**。20 个唯一输入映射到全部 40 个槽位，仅 10 槽规范化完整，未组成任何完整五视角快照。8 个快照、16 个 native 分支均为 blocked，不能解释成有效空输出或质量通过。

## 实际结果

freeze/normal 各执行一次、exit 0，耗时 44.555208 s / 105.575217 s。pool 阶段 105.205606 s；native 阶段 0.085621 s 仅做阻断检查，未重建几何。入口无执行异常，但完整性门未通过。

3028 个来源中 2936 个收敛、92 个保留 fallback：66 个达到 32 次上限，7 个支持数量不足，19 个 Y 跨度不足；无 cycle/degenerate。核心声明新 TLS 调用 23605 次，输出 2830 个候选。正式执行为 20 次 refine + 20 次完整输入复用；旧 RNG/OLS 不重放，未决来源未删除。

| 对象 | 来源候选 | 输出候选 | 收敛来源 | 未决来源 | 完整唯一视角 | TLS 次数 |
|---|---:|---:|---:|---:|---:|---:|
| chair01 | 154 | 147 | 151 | 3 | 4/5 | 1055 |
| aframe01 | 830 | 759 | 801 | 29 | 0/5 | 7268 |
| basket01 | 1266 | 1254 | 1245 | 21 | 0/5 | 8183 |
| truss01 | 778 | 670 | 739 | 39 | 1/5 | 7099 |

完整 candidate 序列精确不变 0/40 槽；cap8 完整记录变化 40/40。完整性门针对整个已提供 pool，并未事后放宽到 cap8。

## Chair view04 的只读轨迹

| 原来源索引 | 状态 | 迭代次数 | 新候选索引 | 最终原始 pair 数 |
|---:|---|---:|---:|---:|
| 0 | converged | 1 | 0 | 226 |
| 4 | converged | 3 | 0 | 226 |

来源 0 与 4 均进入新 candidate 0，同组来源 `[0, 2, 4]`，最终均为 226 个原始 pair。精确支持集合收敛不能证明物理同杆或身份唯一。未决来源 76、101 均达到 32 次上限；来源 140 在 2 次后支持不足。三者均不在原 cap8 内，仍按冻结全池规则阻断快照，未另试 native。

轨迹：`.runtime/experiments/g2-self-consistent-pool-dev-20261105-001/unique-inputs/bca128de8f42e08784b00224566b48d9d8cf90277be39422349f79f3b7fffa17/pool.json`；SHA256 `9a3a6f2d5dfa723cb709fa574b77d752782753ae17fd31d4ea3274972ace1356`。

## 验证与边界

未重建 association、cylinder、finite、identity、context、boundary/common，也未运行下游 96 条、读取 GT/评分、调用模型或启用 profiler。最新 rejected-seed/live/unified 结果未覆盖。核心由主代理验证 10 项合同（0.190 s）及 Ruff；runner 只做 AST/config/scoped Ruff。DeepSeek 为 accepted_with_corrections，未集成代码；其空来源池不应 complete 的判断已由主代理纠正。

范围仅为旧保存 retained inventory。旧 RANSAC 已被去重丢弃的 trial 没有重放；source_sampling 只是历史记录。TLS 次数来自声明计数，时间含输入核验与 I/O，不作速度改善结论。报告首次导出被原 normal_guard 对 results 目录的写保护阻断，未创建文件；后处理仅允许三份新文档路径，正式 run/source 未改动、无算法重跑。

## 产物

- normal SHA256：`46c5bfaa275d7a3e54c10dcada8a4266fdb83dbb277cd774216e814fe0e4e663`
- plan SHA256：`9d48fc56554e18b5972a5c5c93eeeb214b830f09fc48544e9f8f9a3a8abb9287`
- manifest SHA256：`4bb85110c9d02948879945e4dc2bedfd9d2c52fe64bf250a2b780498ffd5bfc4`
- 机器摘要：[2026-11-05-g2-self-consistent-pool.json](results/2026-11-05-g2-self-consistent-pool.json)
- 协议：[2026-11-05-g2-self-consistent-pool-protocol.md](2026-11-05-g2-self-consistent-pool-protocol.md)
- 五项日志：`.runtime/work-logs/20261105-g2-self-consistent-runner-001.json`

本路线停止于完整负结果，不增加预算、不改规则、不再试 native 或进入质量批。
