# 图像候选池真实拟合输入溯源复现

运行 `g2-pool-fit-provenance-dev-20261105-001` 完成：40 个原始 frame 槽位的完整 pool 全部与保存对照精确相等，0 失败。新 sidecar 区分真正参与 OLS 的 initial fit rows 与随后重新匹配得到的 final support；原 pool 和候选结构没有增加字段或改变值。

这轮是正常输入复现，不是原 50 配置照片流程，也不是 96 行质量实验。GT、evaluation 和分数未读取；没有裁行、修改 selector、有限几何重建或后级 96 行重跑，不能据此宣称质量提升。

| 实际工作 | 数量 |
| --- | ---: |
| 原 raw 快照 / frame 槽位 | 8 / 40 |
| 唯一 observation/config/flag 输入 | 20 |
| 新 provenance 枚举 / 完整输入复用 | 20 / 20 |
| 完整旧 pool 精确比较 | 40 / 40 通过 |
| 新枚举抽样尝试 | 20480 |
| 新 pool 枚举 OLS | 9984 |
| 保留候选 lineage 验证 OLS | 3028 |
| 唯一保留候选 / 两档槽位候选 | 3028 / 6056 |
| initial/final 支持 token 集不同的唯一候选 | 2729 |
| 新模型推理 / 新评分 / 原 pool 枚举器重跑 | 0 / 0 / 0 |

9984 次 OLS 从 sampling 回执的 `hypotheses_before_deduplication + insufficient_refit_support + insufficient_refit_y_span` 推导；3028 次来自逐保留候选验证。因此“0 新模型”不等于“0 新拟合”。正式批的计数不包含主代理记录的核心合同与独立探索诊断。

全部 frame 显式使用 `require_refit_support=True`。两份冻结 method plan 的完整 method 哈希均为 `b33ce471de3fbe6b7387d78494c7675108a68793fa9d68711a5eb6a1f4c3072e`。比较涵盖全部未截 cap8 的 pool，包括候选顺序、系数、row_matches、sampling 与 deduplication；不使用容差或删除字段。

冻结耗时 26.521 秒，normal 总耗时 151.195 秒，未开 profiler。仅绑定 8 个直接源/测试文件及 12 个直接输入文件，没有整仓扫描。20 份完整 `{pool, provenance}` 产物共 53,849,185 字节，路径见 normal 的 `result_path`。

主代理的只读 Chair view04 诊断显示：proposal0（image candidate0，trial954）实际 fit212 / final226，新增 final14；proposal3（image candidate4，trial2）实际 fit82 / final144，新增 final62。两个候选都没有从 initial fit 丢弃的 token。proposal3 相对 proposal0 多出的 y383–389 七条边对，7/7 确实属于其实际82条 fit 输入；它们的 row center 位于原有限输出投影区间外。proposal0 的实际 fit 外部 row center 为 y122。这些事实没有证明七条行独自造成几何偏差，也没有授权删除它们。该独立诊断不再拟合，耗时0.288844秒。

这些 sidecar 是完整旧 pool 匹配后，在当前数值运行时通过确定性重放重建的历史拟合溯源，不是原历史运行直接保存的回执。算术/随机抽样验证不证明物理身份或全部可能图像解释；finite-support consistency 仍是独立研究问题。

产物：

- 协议：`docs/experiments/2026-11-05-g2-pool-fit-provenance-protocol.md`
- 机器摘要：`docs/experiments/results/2026-11-05-g2-pool-fit-provenance.json`
- Normal：`.runtime/experiments/g2-pool-fit-provenance-dev-20261105-001/normal.json`
- Chair 诊断：`.runtime/work-logs/20261105-g2-chair-fit-lineage-001.json`

身份：normal SHA `5fb243c7c9a878e308911279dee06af8ef5c8670771b03d20d739b7eb9b521a1`；manifest SHA `78c8ec86e5963f5b7ae4d40b97a1cc0855f8d2c34dc572a8421d126e783ccd9a`；Chair 诊断 SHA `178d5d4ea5f1e32f7c7199a6159ded548a6b5edd645820cfd307bf99c3f26e7e`。冻结与 normal 各执行一次、均 exit0；没有失败覆盖、重试或评分后调整。
