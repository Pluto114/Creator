# 固定有限线段的标记投影距离 · 2026-11-08 第三轮

本轮回答已收敛来源213所对应baseline输出192与显式标记之间的固定几何关系。只用正常来源中已存有限线段、固定相机及原RGB绑定的marks；不拟合、重新匹配、重建线、连接断口、改门限或读取GT/评分。原来源、finite、identity及source gate完全保留。

## 度量合同

新模块 `rod_projected_mark_distance.py`，API `audit_projected_marks(proposal, views, marks)`。接受原accepted finite.segments作几何输入，rejected原样unknown，不改用shadow。记录是否原拟合支持视图，但所有标记视图均可作固定几何投影诊断。

每个标记是闭uncertainty矩形内的未知点，不是轴线上已知点。对于每条原有限3D段，两个端点相机Z均须严格大于原1e-10正深度守卫；任何段不满足，则该视图的并集距离unknown，不能删掉该段后宣称全体已检查。有效正深度透视段投影为两投影端点间的完整闭2D段；投影为一点也有效。所有原段分别保留，不把断口或无限延长线加入。

度量为L∞像素距离：矩形在x/y方向各膨胀同一radius后，首次与有限投影段并集相交所需的最小radius。不是Euclidean距离，不是物理半径。每段p(t)=a+t(b-a)，0≤t≤1，最小化五个仿射项的最大值：0、lowX−x(t)、x(t)−highX、lowY−y(t)、y(t)−highY。候选参数为0、1及这五项两两交点中落入[0,1]者。取各段最小值；所有标记均有效时再取各标记距离的最大值，表示同一图像像素膨胀量可分别触及每个标记框所需的临界值，不建立跨视图点对应关系。

对读入的有限IEEE二进制数以精确有理数完成投影与上述分段线性优化，保留有理数结果/见证参数及浮点展示值。精确性仅针对给定数值输入，不提供相机校准或真实几何误差保证。相机、尺寸、RGB、标记边界、输入索引、有限性及segment形状须验证；K最后一行严格为[0,0,1]，正深度按外参相机Z判定，不能仅检查任意投影分母。输入损坏显式报错，runner保留错误。

任一mark未知时，全mark临界radius为null，不将已知项冒充全部完成；可另列已知项最大值但明确为partial。finite非accepted或无合法非空有限段保持unknown。几何相交的有效零距离须保存0，不能误写成null。

完整绑定传入proposal/views/marks及policy SHA，明确proposal可能是从原冻结结果提取的finite摘要，不能声称重算了原完整proposal或bundle的SHA。runner以原归档提取收据和逐文件SHA绑定来源。

## 身份与包络限制

原2px门只检查拟合支持视图的中心线重投影/LOO；`match_base_px + min(width_px/2, maximum_half_width_px)`是测量匹配容差，4px是其中的截断项；都不是未拟合视图上实体宽度/相机误差的有证据上界。cylinder median nuisance半径也不是上界。本轮不把上述值转成投影实体包络，不传任意radius开关来产生接受/剔除。

距离为0仅表示固定中心线与框几何相交；距离为正仅说明中心线需要相应像素膨胀。物体成员关系始终unknown，`source_exclusion_allowed=false`、`publication_allowed=false`，不修改原possible集合、不产生新的accepted。两臂筛选差异不能绕过完整原来源。

## 固定运行与验收

run `g2-projected-mark-inventory-dev-20261108-001`：覆盖已存gap02全部444个baseline输出与gap01单输出；原finite接受者计算投影，拒绝者保留unknown。保留474原来源/424fallback的既有绑定及上一轮raw结果，明确复用与本轮计算次数。仅允许已提取小正常文件及gap01小native，不加载/扫描旧1.544GB JSON或gzip。源/输入冻结后正常运行一次，失败不覆盖；不新建渲染、DA3或评价。

至少覆盖：厚物体可包含偏离中心线的标记而不得排除；线穿框/边界接触；多有限段真实断口；任一段跨近面使并集未知；投影退化点及不同深度端点；非法/RGB解绑/输入突变散列。独立复核可重算精确投影/几何证据，但不得调用拟合或质量评分。DeepSeek只审两个批准旧源码快照与本合同，不宣称审过未提供的新实现。

本轮仅已见合成正常证据诊断，G2正式0/5及既有工程粗估不因距离指标而升级。
