# 已有实现与复用边界

## 仿真基础

[Isaac扩展](../source/robotarm_magnetic_lab) 已有机械臂、三轴外磁体、动态胶囊、胃部场景和相机接线，包含新胃基础任务与磁控任务。运行依赖外部Isaac、vendor和资产，本次没有重跑场景或独立复现历史GPU结果，更不能据此声称新硬件已接入。

## 磁控与执行

[轨迹模块](../source/robotarm_magnetic_lab/robotarm_magnetic_lab/tasks/manager_based/robotarm_magnetic_lab/controllers/actuator_vector.py) 和 [磁场桥](../source/robotarm_magnetic_lab/robotarm_magnetic_lab/tasks/manager_based/robotarm_magnetic_lab/mdp/legacy_bridge.py) 提供已有相对指令编译、伺服、磁力矩和安全检查。[新胃磁控演示](../scripts/stomach_migration/validate_new_stomach_magnetic.py) 可供后续技能适配复用；旧四秒预览等执行语义不变，不代表新技能接口已完成。

## 感知与记录

包内 [runtime](../source/robotarm_magnetic_lab/robotarm_magnetic_lab/runtime)、[coverage](../source/robotarm_magnetic_lab/robotarm_magnetic_lab/coverage)、[geometry](../source/robotarm_magnetic_lab/robotarm_magnetic_lab/geometry) 和 [ui](../source/robotarm_magnetic_lab/robotarm_magnetic_lab/ui) 已有相机同步、覆盖、坐标与记录逻辑。仿真接触和安全遥测不等于标定后的实物压阻触觉，也不能直接作为新模型的异步观测合同。

## 历史可行性验证

[learning](../source/robotarm_magnetic_lab/robotarm_magnetic_lab/learning)、[new_stomach_rl脚本](../scripts/new_stomach_rl) 和对应tests保留Actor、PPO、collector、恢复及监督实现。四组、N8和旧预算只是历史设置，不约束新模型或实验矩阵；代码存在不等于当前效果成立，历史证据见 [历史入口](archive/README.md)。

## 胃部视觉试验

[已完成的 DINOv3 冻结特征试验](../experiments/dinov3-gastric-20261120/README.md)提供病灶分类和胃壁距离回归的固定划分、线性头、留出结果及数据审计。分类按既有来源内的局部视角留出，距离按仿真采集组留出。独立病灶采集、场景首交点回放和仿真之外的泛化仍待验证。

## 新方向尚缺内容

实物触觉编码、异步多模态历史、分模式效果预测、统一技能选择和执行接管仍需设计与验证，具体任务见 [下一阶段](NEXT.md)。

## 胶囊视觉时序预测

已完成 800 条胃内磁控轨迹的一秒离线预测实验。比较范围包括冻结 DINOv3 的局部特征预测、转向后的病灶参考点运动与光学边界事件。按参考起姿留出 85 条测试轨迹，文中区分特征误差、连续跟踪和真实事件计数。[实验报告与可复现图表](../experiments/temporal-lesion-forecast-20261201/README.md)
