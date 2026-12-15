# G2 修正实验 · 原始种子轴与原有短孔处理

96 条完整输出，执行与评分错误为 0，固定开发保护门仍未通过。恢复原有 RGB 短孔步骤后，Aframe756 细尺度六条召回为 58.525%，量化父方法为 58.646%；truss504 粗尺度六条为 95.879%，父方法为 96.121%。两组各六条轻微退化仍在，因此无法只靠补回遗漏步骤解决。

正向结果保持。Aframe756 粗尺度六条召回由 53.688% 提升到 72.672%，精度 100%，容差外误长从 224.336 mm 降为 0；truss504 细尺度六条召回为 93.212%，高于量化父方法的 93.091%。相对两组对照均无误长或受保护缺口误长增加。两代表条件、chair 粗四条与 Aframe 粗六条条件通过，完整批次仍有 12 条 clean 损失。[协议](2026-11-04-g2-seed-anchored-bracketed-axis-protocol.md)

本轮复用第二轮新轴和 RGB 裁剪结果，恢复原 `bridge_internal_holes`，并修正继承的轴与短孔计数元数据。6 项相关合同首次通过。正常处理 96 次，其中 29 次调用原短孔函数，没有新增拟合、上下文恢复或模型调用。共同新评分 12 次，缓存共同 84 条、原生 96 条。freeze、normal、evaluate 各一次，外层约 7.930、9.340、8.793 秒，均 exit 0。第二轮遗漏与原失败不覆盖。

run `g2-seed-anchored-bracketed-axis-dev-20261104-003`，核心 SHA `6169941343fee5b53c705c90dbc4de141e3a790b94295da1fb67b5c4375f1f28`。评价 28,535,944 字节，SHA `2e919e4255ffc7d3de53ff2c0a8fbfac4ee244e39d3fbd336d05886dad5b25ec`。[完整评价](results/2026-11-04-g2-seed-anchored-bracketed-axis.json) · [执行日志](../../.runtime/work-logs/20261104-g2-seed-anchored-bracketed-axis-runner-003.json)

下一轮将种子轴作为附加候选，沿原读取器排序选择完整输出，检验是否能保留原轴更适合的结果。[候选选择协议](2026-11-04-g2-seed-axis-selection-protocol.md)
