# 实验文档模板与来源

**模板版本：v1.0；来源核对日期：2026-10-27。** 本目录将微软和 GitLab 的公开实践改编为本项目的四份 Markdown 文档。

## 使用方式

将以下四个文件复制到业务实验目录，填写方括号内容。不适用项写明原因；没有实际证据的检查、结果和决策保持“待完成”，不要填写为已通过。

| 文件 | 负责的内容 | 何时维护 |
|---|---|---|
| [01_experiment_plan.md](01_experiment_plan.md) | 假设、业务定义、干预、指标、设计及预先分析计划 | 实验前确定；后续变更保留记录 |
| [02_implementation_and_rollout.md](02_implementation_and_rollout.md) | 工程实现、事件验证、上线步骤、监控、回滚及运行日志 | 实施和运行期间 |
| [03_experiment_results.md](03_experiment_results.md) | 实际样本、执行偏差、可信度检查、效果、成本收益及限制 | 结果数据成熟后 |
| [04_decision_and_cleanup.md](04_decision_and_cleanup.md) | 决策理由、正式上线或恢复对照、清理与后续跟踪 | 决策及收尾期间 |

各模板使用同目录相对链接，复制四份文件后仍然有效。公共分析框架链接按 `experiments/<experiment_id>/` 的目录深度填写。实验方案的定义为准，其他文件引用它，并记录实际执行偏差，避免重复修改指标定义。

## 微软与 GitLab 的重合和区别

| 方面 | 微软 Experimentation Platform 系列 | GitLab 公开流程 |
|---|---|---|
| 重合部分 | 清晰假设、可测指标、可靠实施、运行检查及结果决策 | 同样包含这些实验生命周期职责 |
| 侧重点 | 实验与指标的可信度：随机化、数据质量、分群、结果解释 | 跨角色执行：定义和实施任务、负责人、事件验证、rollout 跟踪及 cleanup |
| 提供的载体 | 实验前、实验中、实验后的方法和案例 | Experiment Definition、Epic、Rollout 和 Cleanup 等 Issue／流程 |
| 对本项目的用途 | 约束怎样获得、检查和解释证据 | 明确谁实施、怎样跟踪进度、如何执行和完成决策 |


## 参考来源与章节映射

| 来源 | 本项目采用的内容 |
|---|---|
| [Microsoft：Pre-Experiment Stage](https://www.microsoft.com/en-us/research/articles/patterns-of-trustworthy-experimentation-pre-experiment-stage/) | 假设与指标、随机化单位、实验前工程检查、渐进上线 |
| [Microsoft：During-Experiment Stage](https://www.microsoft.com/en-us/research/articles/patterns-of-trustworthy-experimentation-during-experiment-stage/) | 数据质量及护栏监控、稳定分群、中途观察的解释 |
| [Microsoft：Post-Experiment Stage](https://www.microsoft.com/en-us/research/articles/patterns-of-trustworthy-experimentation-post-experiment-stage/) | 结果与实施核对、指标可信度、收益与护栏权衡、复现及归档 |
| [GitLab：Growth Experimentation](https://handbook.gitlab.com/handbook/engineering/development/growth/experimentation/) | 实验定义和主记录、实施任务、rollout 状态、结论及 cleanup |
| [GitLab：Experimentation Design & Analysis](https://handbook.gitlab.com/handbook/product/groups/product-analysis/experimentation/) | 业务假设、指标与事件定义、产品／工程／分析的协作职责 |
| [GitLab：Experiment Rollouts](https://docs.gitlab.com/development/experiment_guide/experiment_rollout/) | 开发、测试和生产阶段的验证证据，运行跟踪及结束后的处置 |

## 项目定制与适用边界

- 具体干预、金额、观察窗口、分配比例、检验阈值和预算由各业务确定；资料中的数字不是本项目默认值。
- CUPED、多重比较、成本分摊及多臂 uplift 的具体分析配置写在实验方案中，方法细节引用[公共分析框架](../../analysis_framework/randomized_experiments_and_multi_arm_uplift.md)。
- 模型训练和个性化策略评估是 Uplift 项目的可选扩展；普通平均效果实验可以不使用。
- 不照搬 GitLab 的 Snowplow、Snowflake、Issue 标签或发布工具；文档记录本项目实际采用的系统与证据。
- 模板中的运行条件需要在真实实验前补齐。创建文档不代表已部署、已验证或已批准花费预算。
