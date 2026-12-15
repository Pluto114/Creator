# 种子轴拟合与两种固定有限映射：冻结方案

新 run `g2-joint-band-seed-dev-20261110-001`。原始 504/756 repeat0、两轨各120条，共240个原始输入槽；一次共享拟合生成两组各240条输出，总480条。主方法在评分前固定为 `seed_rigid`；`seed_projected` 仅作消融，不根据结果二选一。对照原始240条与上一轮 `joint_band_actual` 的240条封存结果，历史评分不重算。

## 两项核心改动及因果边界

原 band+actual 方法在代表退化中让扩展点误差收益抵消图像带误差，最大轴端点移动24.665mm。本轮仅改变拟合点来源与有限映射，不调整旧权重、残差归一化、优化预算、band选取、admission或一voxel位移限额，不按case/已见得分做回退。

拟合使用原始保存 seed 点的固定世界voxel代表。扩展 actual 只用于原来源与seed子集验证，不进入优化残差；当前父段保留其已经决定的有限占据组件。图像残差仍来自候选无关的原始标注量化带中心，各view等权、同view唯一band等权。seed垂距除以原voxel_size，两信息块平方均值各1/2。带中点轴假设、原seed可能存在误差的限制不变。

四自由度局部拟合仅用原父轴一个初值，继承既有 scipy least_squares 的 trf/2-point/linear、max_nfev=100、ftol=xtol=gtol=1e-8。收敛、有限、rank4且目标严格下降后，两个预定映射独立运行原band admission与一voxel对应端点位移保护；不在两种映射之间回退。

- `seed_projected`：沿用旧正交投影，因此轴倾转会按余弦缩短段长与gap。与历史actual+projection的比较主要检验点来源替换。
- `seed_rigid`：以原父段所有端点的均值为原锚点，保留各端点原纵向参数，将其放在新锚点/方向上。理论上保留各段及gap长度，仍检查数值塌缩、顺序、逐父段身份和位移。与同次seed_projected对照检验映射的影响。

长度守恒不保证物理召回或真实间隙保护。原始父段的端点误差也会被继承。任何优化失败、保护拒绝或不适用均明确记录并保留原坐标，不算新拟合成功。

## 输入绑定和阶段隔离

复用原小型源记录/相机/RGB/assignment；加载receipt已声明的 seed、actual NPY和packed seed mask，核文件SHA、dtype/shape、语义SHA。seed允许重复及不同顺序，但其坐标必须属于actual。mask payload SHA须等于原support_set_sha256。缺保存seed/actual时不伪造输入。全部用过的文件及内存坐标在case封存前复核，禁止巨大native-flow JSON/gzip、新RGB读取器、模型调用或native重新推断。

每个原输入只执行一次核心变换，精确重复输入复用。共享receipt绑定原图、上下文内容指纹、seed/actual/native/策略及两组输出hash；每variant的逐行receipt再绑定该共享SHA。完整480条、全部case、原行外部字段/native、两映射成对共享fit和真实fit计数全部核验后才允许GT/历史评价读取。任何正常意外异常保留两组槽并阻止评价。

prepare冻结所有新源、必要测试、本协议与旧依赖；旧源、旧run、GT和失败记录不改。不按完整矩阵结果修改本轮参数或重跑同一run。

## 必要验证与评价

六项核心机制测试：扩展点污染不改变seed拟合；两映射共享一次优化；刚性段长/gap守恒与投影缩短差异；seed来源/子集/绑定；保护和数值失败；缺输入/种子不足/父段退化。仅做必要静态与接口检查，不重跑旧通用套件或另建大型独立审计。

sampled政策和epsilon=1e-12保持，主保留门只取seed_rigid对原始输出的旧门；seed_projected、对joint_actual的比较和continuous全部另列诊断。每variant对原始240对、对旧actual240对、同批360对、全部native与端点/段数/空输出；sampled/continuous各440适用输出，总各880，可跨variant精确几何复用。保留全部不适用、数值失败和physical退化，不把480条称为独立样本数或盲测。

DeepSeek仅承担四份旧源的seed/actual/receipt角色与映射不变量重复整理、最多六类边界例；不读取新算法/真实normal/GT/评分，不执行测试，其建议不构成验证证据。

所有临时文件、缓存、实验输出留D盘。开轮C盘约7.37GiB可用，本轮无需扩大清理，旧D盘缓存归档保持。正式G2、稳定升级、独立实拍验收不因本轮开发门自动通过。
