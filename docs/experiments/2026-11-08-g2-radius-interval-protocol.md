# 固定轴条件圆柱半径外区间 · 2026-11-08 第四轮

本轮构造可执行的必要条件区间算法，检查已存候选的原选边缘是否仍允许同一固定轴无限圆柱半径。只读原正常数据，不改候选/相机/标记/旧门，不拟合、重匹配或读取GT/评分。几何形状假设与量化模型明确作为研究条件，不冒充真实轮廓、标定误差或物理身份认证。

## 模型与输入

API `audit_radius_intervals(proposal, views, observation_frames)`，新源 `rod_radius_intervals.py`。只对原finite accepted者计算，固定轴明确取原 `finite.line.anchor/direction`，与上一轮有限投影诊断的已接受几何同源；rejected保持unknown。保留原hypothesis及其supporting_views、candidate.row_matches的完整原row/pair集合，逐对左右边都检查，不选分位数、不删异常边、不引入marks选边。完整绑定传入proposal摘要、独立的axis_source/axis SHA、views与原frames的view_id/RGB/observations字段及policy SHA。

冻结前全库存字段预检发现：初稿“hypothesis.model必须与finite.line相等”的假定不成立；gap02的45 accepted中32个完整model散列不同，其中31个轴坐标不同，另1个仅模型诊断字段不同。重点160/192和清晰控制相等。首次preflight失败、初稿协议/模块/tests/runner快照均保留，尚未计算任何半径区间。最终合同显式选择已存finite轴，不把两个轴近似等同，不修改原轴或重新拟合；逐候选记录上游/finite完整model及anchor/direction的精确相等状态。该修订在测试/冻结/正常计算之前完成，不因半径结果调整。

实验条件：原选左右边都是同一恒定半径无限圆柱的独立前向切线，轴和相机固定。每边像素位置位于闭框 `x ± 原pair.quantization_half_width_px`、`原整数y ± 0.5`。原half_width字段是检测器量化声明；纵向半像素单元是本轮显式附加假设，二者均不包含未知检测偏差或相机误差。未解析窄pair/明确physical_width_resolved=false、无量化界、越出原图的框等保持unknown，不将其当已认证轮廓。

相机K最后行严格[0,0,1]，给定R/K用精确有理数逆矩阵反投影：o=−R⁻¹t，r(x,y)=R⁻¹K⁻¹[x,y,1]。不以Rᵀ冒充浮点R的精确逆。校验有限性、可逆性、原相机旋转/尺寸/RGB和原索引；结构损坏显式错误。

## 精确必要条件外界

令轴anchor为a、非零方向u、w=a−o，N=w·(u×r)，D=||u×r||²。给定边的真实切线若满足模型，则半径平方为q=N²/D。前向最近射线参数s=T/D，其中T=(u·u)(w·r)−(u·r)(w·u)。N、T及u×r的各分量均为x/y的仿射函数。

对像素闭框的四角精确取上述仿射范围。区间平方若跨0则下界0；D以各cross分量平方区间相加取得保守界。仅当D_lower>0且T_lower>0时，该边获得全框有效的必要外区间 `[N²_lower/D_upper, N²_upper/D_lower]`，否则unknown。平行或部分向后可能性不被忽略。半径平方包含0作为必要条件松弛；不会从一个零端点宣称物理存在。

内算使用读入有限二进制数的Fraction精确值。为限制完整70,778边记录的体积，每边结果再向外取整到固定 `2^-96` 的输入world-unit²网格：下端floor(q_lower·2^96)，上端ceil(q_upper·2^96)，以整数字符串存储，共享scale96。量化仅扩大外界；它是证书存储精度，不是物理门限。极端尺度可以削弱诊断，不会造成错误的空交集。

全部必要边均bounded时，外区间交集为 `[max lower,min upper]`。下端严格大于上端才为 `empty_outer_intersection`；等号仍非空。非空状态只称 `not_excluded_by_outer_bounds`，不称真实可行、最优半径或已接受模型。只要有unknown，整体unknown，可保存known-only交集与其限制。保存完整逐边紧凑记录和确定性max-lower/min-upper来源见证；不输出巨大中间Fraction树，不早停省略后面的原边。

即使外交集为空，也只否定上述固定轴、固定相机、给定量化框和全边切线假设的条件模型。它不自动排除旧线来源、真实物体或未来重新归一化解释。`publication_allowed=false`、`source_exclusion_allowed=false`、`identity_decision_allowed=false`；原possible与两臂资格完全保留。本轮不生成有限实体包络，轴向/端帽和标记关系仍是后续任务。

## 固定运行与验证

run `g2-radius-interval-inventory-dev-20261108-001`，使用上轮小正常产物与已验raw/projected收据。445个baseline输出全审核，原46 accepted覆盖201次支持视图、35,389次选行、70,778条左右边；399 rejected保持unknown。保留474原来源/424fallback完整映射。禁止重扫旧1.544GB JSON/gzip，无新RGB、DA3、GT或评分。

源/输入在合同测试后冻结，normal只执行一次并保留错误。测试至少覆盖已知圆柱半径被包含、跨零平方、严格空交集/边界接触、未知退化与正向性、量化向外舍入及非空不能证明真实共同可行、精确逆相机/输入绑定。非作者独立审计完整原边库存及外界保守性，不能把几个示例点或蒙特卡洛覆盖当区间证明。

DeepSeek单次审查本合同数学与一个旧radius源码快照，不提供新实现或真实数据，不宣称外部代码验收。上轮超时失败保留；本轮不同任务单单独记实际成功/失败，不覆盖旧回执。
