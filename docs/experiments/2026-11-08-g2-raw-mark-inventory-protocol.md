# 原始测量带反证与完整身份库存 · 2026-11-08

本轮只验证原选测量带与显式标记的关系，并解释完整baseline身份覆盖失败。冻结旧源、配置、标注和结果；不新建渲染/DA3、几何拟合、重新匹配或GT评分。两种旧合成条件已经见过，不构成独立数据或质量提升。

## 完整库存与读取

固定正常来源为 `g2-source-aware-rgb-gap-dev-20261107-001`。gap02仅从已验归档 `g2-native-archive-20261107-001/gap02-native-flow.json.gz` 做一次有界流式扫描，独立核验解压SHA `186888d4841c9df1ae7f95ab7282a8f0a121defad50212d16df329cc672e855c`、1544294026字节及EOF/CRC；单片段32MiB、总128MiB，超限保留失败，不事后扩预算重扫。gap01小native文件可按其既有SHA读取。

提取candidate两臂原identity（完整proposal/compatibility审计）、candidate与原views、baseline/cylinder逐proposal必要摘要、原family source审计与output_sources、origin maps及资格。完整库存不只选择190/230。提取器不重算模型；不读取GT、评价或生成配置。

## 原测量带证据规则

新纯函数输入原hypothesis、views、含view_id/RGB SHA的原observation frames及marks。只访问原supporting_views中的原candidate.row_matches与原像素行测量带，不依赖finite接受状态、shadow、三维线或端点，不移动标记、不重选候选。

每个标记表示位于闭uncertainty矩形内的点。新反证规则列出与闭纵向区间相交的全部整数像素行单元，**仅接触边界的行也包括**；1e-9数值余量只扩大待核验行集合，不扩大反证。例：y=160、uncertainty_y=0.5需检查159/160/161三行。只有这些行全部有唯一、合法的原选row/pair，且每一行测量带都与标记横向不确定区间严格不交，才形成该mark的完整反证。横向边界接触、局部交叠、部分行矛盾、缺行或非拟合视图均不构成反证；保留unknown。全包含仅表示与当前选带相容，不表示几何成立或身份唯一。

预冻结审查已将初稿沿用的旧“纵向边界只接触不计行”改为上述保守规则：旧规则服务于原标记检查，不能未经说明直接作为闭区间单点的排除证明。旧算法/标注/物理阈值完全不改；本次新证据算法仅收紧反证。DeepSeek并行审查的是初稿合同，返回意见须对照这一公开修订裁决，不声称它审过最终实现。

输入必须绑定原RGB/视图顺序，索引/行坐标唯一合法；返回完整证据和输入SHA。一个完整mark反证只说明**当前已选测量带假设**与显式标记不相容，不反证将来重新归一化的假设、不判定真实物体身份。`publication_allowed=false`、`source_exclusion_allowed=false`。

## 固定诊断运行

run `g2-raw-mark-inventory-dev-20261108-001`：逐个检查两条件完整candidate baseline输出，按原lineage映射覆盖每个原fallback来源；同时报告原finite/identity possible、supported、unresolved和contradicted库存。

另做明确标记的集合反事实：仅使用旧完整direct-compatibility矩阵，报告去掉有严格raw反证的possible后，原supported是否有直接覆盖所有剩余possible的候选。不拟合新几何、不改旧identity/gate，不把集合诊断输出当新accepted结果。旧已接受清晰控制必须无新增反证；若完整库存/矩阵缺失则停止相应结论，不补造数据。

算法合同和像素边界/缺行等反例测试通过后冻结源与输入，单次运行，保留所有错误与unknown。独立审计检查完整库存、证据绑定与条件范围。DeepSeek只读批准的旧像素/标记代码和本轮新证据合同作反例审查，不宣称审过未提供的新实现，不运行测试或读取数据。

本轮无发布或G2晋级；G2正式0/5保持。若raw证据只解决fallback而baseline竞争集合未变，就如实保留第二个问题，不能将来源排除和候选接受混为一件事。
