# 同链多视图共识直接拟合：冻结方案

新 run `g2-joint-multiview-seed-dev-20261110-001`，主方法预先固定为 `consensus_seed_rigid`。504/756 repeat0、两轨各120行，共240个原始槽，每槽仅生成一个输出。比较原始240行和上一轮封存的 `seed_rigid` 240行；不再重复投影映射消融，不根据评分选择方法。

## 本轮算法改动

上一轮 seed+marked-band+rigid 在756/aframe01细尺度仍有物理召回下降，即使图像与seed两个信息块的误差都改善。本轮仅扩大候选无关的图像拟合观测，不调权重、优化预算、seed来源或有限映射。增加旧 `consensus_bands(context)` 从原五视图的raw rows、同链assignment和row membership中提取的唯一带身份，直接进入四自由度轴拟合；不复用旧候选选择器的全view Pareto事后门。

固定融合在求解前进行。原marked全部保留；以(view,row,left,right,q)精确去重。相同view-row若新增共识与任一marked身份冲突，只排除该新增带并记冲突，不择优挑marked、不平均冲突区间。没有marked的行只接收各保存assignment都唯一支持同一身份的原raw band。raw ambiguous行若经同链身份约束变成唯一可使用；仍有身份歧义、unknown、absent或缺assignment支持的行不加入残差，也不算负证据。必须至少有一个非marked原视图实际提供新增带，否则not_applicable、精确保留原段。

五view结构、相机、像素约定、量化半宽、row容量和membership预算沿用冻结提取函数。所有带/新增身份集留SHA及紧凑库存，观测选择不依赖候选轴。若原父轴在任何已选带行的x(row)不可定义，则明确不适用；新增带与父轴矛盾不阻止优化，否则无法纠正父轴。额外视图均为复用开发观测，不是held-out证据。

信息块仍各1/2：图像按有观测view等权，再按该view唯一band等权；seed固定世界voxel代表的垂轴误差除原voxel。扩展actual只作来源和seed子集检查，不参与拟合。仍用原父轴单初值，scipy least_squares trf/2-point/linear、max_nfev=100、ftol=xtol=gtol=1e-8。成功、有限、rank4及联合目标严格下降后，只检原marked量化admission和原rigid一voxel位移保护，不添加新view事后筛选。

刚性有限映射保留原端点相对原端点均值的纵向参数，以新轴锚点和方向重建；保留逐父段身份、顺序、段长和gap长度，并检查数值塌缩。长度守恒不证明物理召回或真实间隙保护。数值失败、保护拒绝和不适用均记录原因，保留原坐标，不计作新拟合成功。

## 执行与验收边界

复用封存SeedInputs读取原小型case输入和seed/actual/mask NPY，核文件SHA、dtype/shape、语义SHA及原support receipt。每个精确相同输入只变换一次；图、上下文、seed/actual/native、策略、输出及receipt逐行绑定。完整240行、10case、原非图字段/native、原support和真实调用计数全部核验后才读GT与历史评价。意外异常保留全部槽并阻止评分。禁止巨大native-flow JSON/gzip、新模型调用或native重推断。

prepare冻结新核心、runner、evaluator、六机制测试、本协议和前轮完整依赖清单。旧源、旧run、GT、评分和失败不改。本轮只跑一次prepare/normal/evaluate，不依据矩阵结果改参数重跑。本轮必要验证限于六核心机制测试、接口/AST/Ruff；不重复旧套件或另造大型审计。

sampled政策及epsilon=1e-12不变，主保留门只用新方法对原始输出的旧门。对seed_rigid与continuous均为诊断。报告原始240对、seed_rigid240对、同批360对、全部native、端点/段数/空输出，以及连续召回/false/gap。新sampled和continuous各440适用几何槽，历史两组评分直接引用，不重算。240行含重复arm/轨，不称独立样本或盲测。正式G2、稳定升级、独立实拍验收不自动通过。

DeepSeek单次处理四份旧源码的共识身份、缺观测、去重和权重接口索引及最多六边界例；不读新核心/真实normal/GT/评价、不执行测试。其文本须核对后才作参考，不是算法验证。

所有新输出和缓存留D盘。开轮C约7.31GiB可用，暂不新增清理；先前D盘缓存归档保留。
