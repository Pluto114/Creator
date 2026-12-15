# G2 相机导出数值谱系 · 2026-11-09

本轮仅检查已见合成 gap01/gap02 的各5条相机。新模块、新run，不改旧源、冻结输入或既有来源决定。已做一次未冻结只读预诊断，10条均精确相等；它不是正常运行，须独立记录。冻结后normal唯一执行，无参数搜索、容差调节或模型推理。

## 固定计算合同

仅支持 `fixture640x480_upper_bound504_patch14_no_crop_float32_after_resize_v1`：640×480原图，process_res=504、upper_bound_resize，首轮504×378、patch14第二轮尺寸不变，batch同尺寸无crop。原K_index为binary64；主点+.5，前两行分别乘新旧宽高比，第二轮仍执行×1，然后cast binary32。E直接cast binary32；API以输入E替换返回pose，不能当作模型姿态精度。将导出K提升binary64，左乘diag(1/scale)，再将主点−.5；native E是导出binary32的binary64表示。不重新正交化旋转。

四项关系：导出K、导出E、lift后native K、native E，均要求数值相等且相应IEEE754表示相等；符号零差异保留，1ULP不能通过。尺寸、profile、dtype、ID错误显式失败，不寻找另一计算顺序来拟合存储数据。JSON对象哈希使用sort_keys、紧凑分隔、UTF-8、allow_nan=false，数组绑定dtype/shape/C-order bytes。

## 来源与运行边界

冻结新模块/测试/runner/本协议，以及fixture_depth_contract、实际producer/observer/smoke源码、安装的input_processor/api和direct_url版本收据。源码规定步骤，不能由数值相等倒推唯一历史执行。producer report及安装版本一致性提供来源记录，当前源码快照不是历史执行的独立签名。

normal先核全部冻结SHA；逐case核旧plan、RGB readout、原图SHA和PNG尺寸、depth report处理配置/相机输入SHA/预测SHA/上游版本、bundle frame顺序及预测SHA；核原calibration.cameras与顶层cameras完整一致。每view绑定ID、原图SHA、尺寸及native camera。gap02只用11-08已提取的5份candidate view及提取收据；不打开旧1.544GB native JSON/gzip。gap01用现有小native-flow JSON。NPZ仅读K/E数组和depth NPY header，文件SHA可流式读取压缩文件；不解码depth、conf、图像或点云。

新run `.runtime/experiments/g2-camera-export-lineage-dev-20261109-001` 包含plan、源快照、normal和独立审计。独立审计不调用新生产API，采用Fraction与手写binary32 round-to-nearest-ties-even核导出bit，再复核lift后binary64；覆盖10条及所有四关系。

## 结论权限

通过只表示给定profile的数值重放与存储导出一致。原标定state/training/validation分数仅按历史字段保存，不认证物理误差；不证明唯一因果链、真实相机硬界、learned pose、侧轮廓真实性、总定位误差、轴包络、圆截面或全部来源解释覆盖。physical_accuracy_certified/source_exclusion_allowed/identity_decision_allowed/publication_allowed全部false。

本轮新detector、model、fit、匹配、半径/投影几何调用为0，GT/eval/generator输入读取为0；旧possible仍gap02[160,192]、gap01[0]，未决输出192对应来源213。G2正式0/5，工程粗估约65%不因转换验证上调。
