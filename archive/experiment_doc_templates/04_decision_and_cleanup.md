# [实验名称]：决策与收尾

- 实验编号／决策状态：[待决策／已决策／执行中／已收尾]
- 决策人、日期及所用结果版本：[填写]
- 关联：[方案](01_experiment_plan.md)、[运行记录](02_implementation_and_rollout.md)、[分析结果](03_experiment_results.md)

## 1. 决策及理由

- 决定：[上线某策略／不采用／继续迭代或重做；当前尚无结果则保持待决策]
- 适用人群、策略版本及范围：[填写]
- 证据：[引用结果中的效果、不确定性、护栏、成本和偏差]
- 与预设成功标准的对应：[填写；任何例外说明理由]

## 2. 决策执行与权益处理

| 任务 | 具体动作 | 负责人／期限 | 状态／证据 |
|---|---|---|---|
| 正式采用或恢复对照 | [产品配置、范围、部署任务] | [填写] | [待执行] |
| 存量用户与权益 | [已发权益、有效期、后续观察] | [填写] | [待执行] |
| 后续监测 | [指标、窗口及再次回滚条件] | [填写] | [待执行] |

## 3. 实验清理

| 项目 | 保留、整合或停用的安排 | 状态／完成证据 |
|---|---|---|
| 实验开关和分支 | [成功策略整合或恢复原路径] | [待执行] |
| 临时触达、任务和配置 | [避免实验结束后继续干预] | [待执行] |
| 数据和分析记录 | [按既有保存规则归档，保留可复现证据] | [待执行] |

清理任务记录实际变更及完成证据；保留复现实验所需的历史分配、结果和配置记录。

## 4. 学习与关闭记录

- 可复用的结论、适用边界及下一步假设：[填写]
- 是否需要独立复现或策略线上验证：[填写]
- 关闭条件：[观察完成、决策执行、清理验证和归档链接齐全]
- 实际关闭日期及未完成事项：[填写]

## 来源

- [GitLab：Growth Experimentation](https://handbook.gitlab.com/handbook/engineering/development/growth/experimentation/)：采用或回退后的 cleanup 和关闭流程。
- [GitLab：Experiment Rollouts](https://docs.gitlab.com/development/experiment_guide/experiment_rollout/)：结论和决定理由的跟踪。
- [Microsoft：Post-Experiment Stage](https://www.microsoft.com/en-us/research/articles/patterns-of-trustworthy-experimentation-post-experiment-stage/)：结果权衡、复现和归档。
