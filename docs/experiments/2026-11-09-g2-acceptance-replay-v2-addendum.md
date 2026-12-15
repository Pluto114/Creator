# G2 验收入口v2：修复运行时伪模块枚举

本补充合同继承[原验收协议](2026-11-09-g2-acceptance-replay-protocol.md)的全部算法、240槽、两次fresh计算、时间预算、质量门、GT隔离和范围。新增run `g2-acceptance-replay-dev-20261109-002`。原runner/config/protocol及首次失败记录保持原样。

首次prepare在source_paths源清单校验失败，wall54.5513s；未创建run目录、未调用模型、未生成正常结果。原因已由只读实际模块库存确认：290个候选中仅torch.classes和torch.ops给出`_classes.py`、`_ops.py`相对伪文件名，二者module spec origin均None；清单代码把它们误当成本工程文件。runtime_environment提前import torch使此问题显现。

v2仅修复源枚举，精确匹配上述两个module名称、伪文件名和origin后记录并排除；其他丢失文件仍报错且列明路径。真实算法和运行时源码、版本/权重锁仍冻结；不能扩大为忽略任意缺失源。新runner和枚举回归测试另存文件，旧8项装配合同、12项比较器合同和3项质量合同继续绑定；新增真实torch模块库存回归，无模型/校准/几何运行。

v2评价与重复性CLI是薄入口：复用原已测试函数，仅把runner/RUN绑定到新版本。所有旧实现、薄入口和本补充合同一起冻结。原50+额外10 boundary配置在每轨每次完整保留；本次不补做756分辨率或未见对象，不将504完整批称全部G2强基线范围闭合。

首次失败没有改变方法或质量判断。进入验收从候选/协议冻结和实测开始，不等同已通过开发门或G2 GO；独立测试证据仍待补。
