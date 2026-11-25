# Causal Uplift Agent — 代码讲解手册

> **代码已归档（2026 年 11 月 25 日）。** 本文介绍的投放智能体图（路由、SQL、RAG、规划、护栏、对话和记忆节点，标准用例评估，以及 `/agents`、`/agent/run`、`/campaigns/*` 接口）已移到 `archive/agents_archive/`。相关命令（`python -m scripts.ask_agent`、`python -m pipelines.agent_eval` 和流水线的 `agent` 步骤）不再可用。`app/agents` 文件夹现在存放原来 `app/rounds` 的轮次系统，见 README。

*客户留存 · 版本 0.1 · 2026*

## 怎么用这本手册

本手册讲代码。《操作手册》讲怎么安装和运行。如果还没跑过项目，先看操作手册。

每个 Python 模块开头都有一行，例如 `Code guide: section "Metrics" (sec:metrics)`，指向本手册里讲它的那一节（英文节名，中文版节标题后面括号里同样标出）。反过来，本手册里的每段代码都是在编译手册时从源文件直接读出来的，标题里写着文件名和行号。编译脚本 `docs/tools/build_manuals.py` 发现手册引用的函数已经不存在时会直接报错，所以手册和代码不会对不上。

| 想了解 | 看哪里 |
| --- | --- |
| 20 分钟看懂整体思路 | 第一部分 |
| 增量（uplift）数字是怎么算出来的 | 第二部分 |
| 智能体怎么决定给谁发优惠 | 第三部分 |
| 怎么测试、部署、回滚 | 第四部分 |
| 一个客户从数据到优惠的全过程，以及局限 | 第五部分 |

# 整体思路

## 业务问题

一家订阅制公司每 30 天流失约 12% 的客户。留存团队可以给一部分客户发优惠（一条关怀消息加一个月月费 8 折）。优惠要花钱，预算只够覆盖一部分客户。

常见做法是按流失风险排序，联系风险最高的人。这回答错了问题。风险告诉我们谁会走，团队需要知道的是谁*因为收到优惠而留下*。这是两拨不同的人：

| 类型 | 行为 | 该不该联系 |
| --- | --- | --- |
| 可说服者（persuadable） | 不发优惠会走，发了会留 | 该。只有这群人能回本。 |
| 铁定留下（sure thing） | 发不发都留 | 不该。折扣白给。 |
| 铁定流失（lost cause） | 发不发都走 | 不该。什么都改变不了。 |
| 沉睡的狗（sleeping dog） | 不联系会留，一提醒反而走 | 绝对不要。联系会导致流失。 |

按风险排序会把铁定流失的人排在最前面，也看不见沉睡的狗。增量建模为每个客户估计优惠能把他的流失概率改变多少，然后按这个数排序。

## 增量建模的五个要点

1. **我们要的效应是两个世界的差。**客户 $i$ 的增量 $τ_i = P(流失 \mid 不发) - P(流失 \mid 发)$，为正说明优惠有用。同一个人只能看到一个世界。
2. **随机试验让两组可比。**用抛硬币决定谁收到优惠，实验组和对照组平均来说一样，所以两组流失率之差就是平均效应的估计。相信它之前要检查分组是否正常（SRM）以及两组是否相似（平衡性）。
3. **增量模型按客户特征估计个人效应**，同时利用两组数据：T-learner、X-learner、因果森林、IPW（变换结果）学习器，第 [增量学习器（Uplift learners）](#uplift-learners) 节逐个讲。
4. **评估难，因为每个人的真实效应看不到。**在模拟数据上知道真值，可以直接算误差（PEHE）。在真实数据上只能检查排在前面的人是不是反应更大（Qini），以及一条投放规则多留住了多少人（策略价值）。
5. **决策看钱，不看概率。**净价值 $= \hatτ × 客户价值 - 优惠成本$，只有净价值为正才联系。

## 系统地图

项目分两半。批处理流水线产出可信的数字和模型；智能体用它们回答问题、生成优惠名单，再交给审核人。

```text
Batch pipeline (weekly; Airflow or one command)
  generate -> validate -> analyze -> benchmark -> train -> gates -> register -> score -> agent
     |           |           |            |          |        |         |          |
  simulate    data       SRM, SMD,    30 draws:    fit     pass?    MLflow     score current
  50K A/B     contract   ATE (Lin),   PEHE, Qini,  primary  promote  champion  subscribers
  test                   AIPW check   policy value model    or not   alias

Agent (LangGraph, on request: CLI, API, or UI)
  router -> memory(load) -> sql -> ml -> rag -> policy -> reviewer -> save_offers -> report -> memory(save)
                                                   ^          |
                                                   +-- retry -+  (fixable issues, at most 2)
  Questions about methods skip ml; questions about the test or one customer skip policy.
```

## 仓库地图

| 目录 | 内容 |
| --- | --- |
| `app/core` | 从 YAML 和环境变量读取配置 |
| `app/data` | 模拟数据、SQLite 存储、公开数据集读取 |
| `app/causal` | 实验检查、学习器、评估指标、bootstrap、基准测试、方法选择器、投放策略、打分器 |
| `app/services` | SQL 访问、知识检索、记忆、MLflow 注册表 |
| `archive/agents_archive` | LangGraph 图和各个子智能体 |
| `app/api`、`app/ui` | FastAPI 服务和 Streamlit 看板 |
| `pipelines` | 流水线各步骤、质量闸门、智能体评测 |
| `scripts` | 命令行工具：问智能体、回滚、真实数据基准、Criteo 抽样 |
| `configs` | `base.yaml`（运行参数）、`sim.yaml`（模拟参数） |
| `docs/knowledge` | RAG 智能体检索的方法卡片 |
| `docs/manual` | 本手册（LaTeX 源文件和 PDF） |
| `infra` | Dockerfile 和 Airflow DAG |
| `evals` | 智能体评测用的标准用例 |
| `artifacts` | 流水线写出的所有文件（除一个汇总文件外都不进 git） |

## 结果一览

下面的数字都来自一次完整运行（`python -m pipelines.run_pipeline`，随机种子 0，50,000 个订阅用户，30 次模拟）。编译手册时直接从 `artifacts/reports/benchmark_summary.json` 读取，所以总是和最近一次运行一致。

| 问题 | 答案 |
| --- | --- |
| A/B 试验有效吗？ | 有效。SRM $p = 0.567$（25,064 对 24,936）；最大 $\lvert SMD\rvert = 0.022$。 |
| 外呼降低流失了吗？ | Lin 调整估计 0.58 个百分点（pp），95% 置信区间 0.05 到 1.11（5% 水平下显著）。未调整的均值差是 0.76 pp（0.20 到 1.32）。模拟中的真实效应是 0.62 pp。 |
| 增量投放比风险排序好吗？ | 30 次模拟试验中，按因果森林增量取前 20% 联系，比按流失风险多留住的真实增量客户中位数为 19.1%（bootstrap 95% CI 9.2% 到 33.0%；总和之比 19.3%；每 3,000 次联系 48.5 对 40.6 人；30 次中 26 次胜出）。 |
| 一次 A/B 读数能看出来吗？ | 不能。在 1.5 万行的留出集上，观测差是 −2 人（95% CI −100 到 +87）。 |
| 模型把个人效应估准了吗？ | 只是大致准。给所有人同一个效应的 PEHE 是 1.64 pp；只有因果森林略好（1.61），X-learner（1.78）和其他方法都更差。收益主要来自排序，而不是个人效应估得准。 |
| 哪个学习器排序最好？ | X-learner（真实 Qini 达到最优排序的 0.55），其次是因果森林（0.47）和 T-learner（0.46）。因果森林仍是主模型，因为它在基准测试运行前就写进了配置。 |
| 真实的优惠名单赚钱吗？ | 在一批新的模拟客户上，智能体给出的 1,239 个优惠真实净价值 +1,638 美元（预测 +797）。在基准测试中，模型只用一半数据训练，所有学习器的净价值策略平均都亏钱。所以这批客户的结果只是一个例子，不代表一般情况。 |
| 非随机分配 | 直接相减 −11.81 pp；IPW −0.60；AIPW +0.12 pp（标准误 0.35），置信区间覆盖真实的 0.62。 |

> **这些结果说明什么**
> 模拟中外呼的效应很小（在 12% 的基线上只有 0.62 pp），客户之间差别也小（标准差 1.63 pp）。在这种情况下，每组 2.5 万人的试验对平均效应的统计功效只是中等；模型可以把客户排得有用，同时每个人的效应仍然估得不够精确。这两点在真实的留存项目里都很常见。

# 因果核心

## 配置（Configuration）

所有设置放在两个 YAML 文件里。`configs/base.yaml` 放运行参数：样本量、模拟次数、覆盖率、路径、MLflow 名称。`configs/sim.yaml` 放模拟参数（数据生成过程）。少数环境变量可以覆盖 YAML，CI 和测试借此跑小规模任务，不用改文件。

**app/core/config.py, lines 24–52**

```python
24: def _env_overrides(cfg: dict[str, Any]) -> dict[str, Any]:
25:     """Apply UPLIFT_* environment variables on top of the YAML values.
26: 
27:     Only a few keys are overridable; CI uses them to run a smaller job.
28:     """
29:     env = os.environ
30:     if "UPLIFT_N" in env:
31:         cfg["n_subscribers"] = int(env["UPLIFT_N"])
32:     if "UPLIFT_SEED" in env:
33:         cfg["seed"] = int(env["UPLIFT_SEED"])
34:     if "UPLIFT_BOOTSTRAP" in env:
35:         cfg["benchmark"]["bootstrap_reps"] = int(env["UPLIFT_BOOTSTRAP"])
36:     if "UPLIFT_TREES" in env:
37:         cfg["benchmark"]["forest_trees"] = int(env["UPLIFT_TREES"])
38:     if "UPLIFT_DRAWS" in env:
39:         cfg["benchmark"]["n_draws"] = int(env["UPLIFT_DRAWS"])
40:     if "UPLIFT_ARTIFACTS" in env:
41:         # Point every artifact path at another folder (used by tests).
42:         base = Path(env["UPLIFT_ARTIFACTS"])
43:         cfg["paths"]["artifacts"] = str(base)
44:         cfg["paths"]["database"] = str(base / "uplift.db")
45:         cfg["paths"]["report"] = str(base / "reports" / "latest_run.json")
46:         cfg["paths"]["model"] = str(base / "models" / "uplift_scorer.joblib")
47:         cfg["mlflow"]["tracking_uri"] = f"sqlite:///{(base / 'mlflow.db').as_posix()}"
48:     if "AGENT_PROVIDER" in env:
49:         cfg["agent"]["provider"] = env["AGENT_PROVIDER"]
50:     if "MLFLOW_TRACKING_URI" in env:
51:         cfg["mlflow"]["tracking_uri"] = env["MLFLOW_TRACKING_URI"]
52:     return cfg
```

`get_settings` 有缓存，同一进程里所有模块看到同一份配置。测试改了环境变量后调用 `reset_settings`。相对路径会转成项目根目录下的绝对路径，所以在哪个目录运行命令都行。

## 模拟数据（Simulation）

真实数据永远不会告诉我们每个客户的真实效应，所以我们模拟一批知道真值的订阅用户，用来衡量每种方法能把真值还原到什么程度。

### 客户

每个用户有：在网时长、套餐类型（年付或月付）、近 30 天登录次数、距上次登录天数（和登录次数相关）、价格敏感度、支付失败次数、客服工单数、月费、地区。分布是对消费类订阅产品的朴素假设。

### 不发优惠时的流失

流失风险是一个风险指数（登录少、很久没登录、在网短、月付、支付失败、工单多、价格敏感都会提高风险）加一个看不到的噪声，再过 logistic 函数。截距用二分法求出，使不发优惠时的平均流失率正好是 12%。这只确定基线，不碰效应。

**app/data/simulate.py, lines 93–105**

```python
93: def solve_intercept(index: np.ndarray, target: float, noise_sd: float) -> float:
94:     """Find the intercept so the mean churn rate without outreach equals target.
95: 
96:     This sets the base rate only. The treatment effect is not calibrated.
97:     """
98:     lo, hi = -10.0, 5.0
99:     for _ in range(60):  # bisection; mean churn rises with the intercept
100:         mid = (lo + hi) / 2
101:         if expected_mu0(index, mid, noise_sd).mean() < target:
102:             lo = mid
103:         else:
104:             hi = mid
105:     return (lo + hi) / 2
```

### 优惠的效应

优惠去掉客户流失风险的一个比例 $r(x)$，所以 $τ(x) = μ_0(x) · r(x)$。比例来自三个故事：

**app/data/simulate.py, lines 108–128**

```python
108: def relative_effect(df: pd.DataFrame, sim: dict[str, Any]) -> np.ndarray:
109:     """r(x): share of churn risk removed by outreach (negative = harm).
110: 
111:     Persuadables: price-sensitive monthly customers who are drifting away
112:     (last login 7-30 days ago). A discount reaches them in time.
113:     Lost causes: no login for 45+ days. Outreach changes nothing.
114:     Sleeping dogs: long-tenure annual customers who barely use the product.
115:     A message reminds them they are paying, and some cancel.
116:     """
117:     days = df["days_since_login"].to_numpy(float)
118:     # 0.3 when very active, 1.0 inside 7-30 days, falls to 0 at 45 days.
119:     timing = np.where(days < 7, 0.3, np.where(days <= 30, 1.0, np.clip((45 - days) / 15, 0, 1)))
120:     persuadable = (
121:         df["price_sensitivity"].to_numpy() * timing * (1 - df["plan_annual"].to_numpy())
122:     )
123:     sleeping_dog = (
124:         df["plan_annual"].to_numpy()
125:         * (df["tenure_months"].to_numpy() > 24)
126:         * (df["sessions_30d"].to_numpy() <= 3)
127:     )
128:     return sim["persuadable_effect"] * persuadable - sim["sleeping_dog_effect"] * sleeping_dog
```

- **可说服者**：价格敏感、月付、上次登录在 7 到 30 天前的客户。折扣在他们犹豫的时候送到，最多去掉他们 35% 的流失风险。
- **铁定流失**：45 天以上没登录，效应为零。
- **沉睡的狗**：在网超过 24 个月、几乎不用产品的年付客户。消息提醒他们还在付钱，流失最多上升 15%。

风险里有看不到的噪声，所以给定可观测特征的真实效应要对噪声取平均。代码用 Gauss--Hermite 积分（`expected_mu0`）来做，`true_cate` 就正好是 $E[τ \mid x]$，也就是模型能学到的量。

### 分配、结果、价值

**app/data/simulate.py, lines 131–177**

```python
131: def simulate(
132:     n: int,
133:     seed: int,
134:     sim: dict[str, Any],
135:     design: str = "rct",
136: ) -> pd.DataFrame:
137:     """Return one row per subscriber with features, assignment, outcome, and oracle columns.
138: 
139:     design="rct": each customer is assigned to outreach by an independent coin flip.
140:     design="observational": customer-success reps contact risky customers more often,
141:     so the naive treated-vs-control difference is biased.
142:     """
143:     rng = np.random.default_rng(seed)
144:     df = simulate_covariates(n, rng)
145: 
146:     index = risk_index(df)
147:     noise_sd = sim["risk_noise_sd"]
148:     intercept = solve_intercept(index, sim["base_churn_rate"], noise_sd)
149:     r = relative_effect(df, sim)
150: 
151:     # Individual churn probabilities include unobserved noise.
152:     noise = rng.normal(0.0, noise_sd, size=n)
153:     mu0_i = _sigmoid(intercept + index + noise)
154:     mu1_i = np.clip(mu0_i * (1 - r), 0, 1)
155: 
156:     # The CATE given observed x averages over the noise: tau(x) = E[mu0 | x] * r(x).
157:     mu0_x = expected_mu0(index, intercept, noise_sd)
158: 
159:     if design == "rct":
160:         e = np.full(n, sim["treat_share"])
161:     elif design == "observational":
162:         lo, hi = sim["propensity_clip"]
163:         e = np.clip(_sigmoid(sim["obs_intercept"] + sim["obs_risk_slope"] * _std(index)), lo, hi)
164:     else:
165:         raise ValueError(f"unknown design: {design}")
166: 
167:     treatment = rng.binomial(1, e)
168:     churn = rng.binomial(1, np.where(treatment == 1, mu1_i, mu0_i))
169: 
170:     df["treatment"] = treatment
171:     df["churn_30d"] = churn
172:     df["value"] = (sim["margin"] * df["monthly_fee"] * sim["value_months"]).round(2)
173:     df["offer_cost"] = (sim["contact_cost"] + sim["discount_share"] * df["monthly_fee"]).round(2)
174:     df["true_mu0"] = mu0_x
175:     df["true_cate"] = mu0_x * r
176:     df["true_propensity"] = e
177:     return df
```

随机设计下每个客户独立抛一次概率 0.5 的硬币，两组人数会略有差别，SRM 检验才有东西可查。观测设计下，客服更常联系高风险客户，直接相减会严重偏差，IPW 和 AIPW 才有事可做。

客户价值是 12 个月月费的 70% 毛利（约 $75 到 $151）。优惠成本是 $1 联系费加一个月月费的 20%（约 $2.80 到 $4.60）。只有效应超过约 3.3 个百分点时优惠才回本，能达到的客户很少。

只因为数据是模拟的才存在的列（`true_mu0`、`true_cate`、`true_propensity`）不会出现在智能体能读的任何表里。

## 数据存储（Data store）

一个 SQLite 文件（`artifacts/uplift.db`）存放试验数据、当前用户、打分、待审优惠、联系记录和智能体记忆。SQLite 不需要服务器，Python 自带。智能体发起的读取走只读连接，即使有查询绕过了 SQL 检查也改不了数据：

**app/data/store.py, lines 53–56**

```python
53:     def query(self, sql: str, params: tuple = ()) -> pd.DataFrame:
54:         """Run a SELECT on a read-only connection. Writes fail at the driver level."""
55:         with self.connect(read_only=True) as conn:
56:             return pd.read_sql(sql, conn, params=params)
```

## 实验分析（Experiment analysis）

检查顺序很重要。分组坏了或者两组在处理前就不一样，任何效应估计都不可信，流水线在这里就停下。

### 样本比例失衡（SRM）

**app/causal/experiment.py, lines 18–33**

```python
18: def srm_test(n_treat: int, n_control: int, expected_share: float = 0.5) -> dict[str, float]:
19:     """Sample ratio mismatch: chi-square test of arm sizes against the planned split.
20: 
21:     A tiny p-value means assignment or logging is broken (e.g. a bug drops
22:     some treated users). Industry practice alerts at p < 0.001.
23:     """
24:     n = n_treat + n_control
25:     expected = np.array([n * expected_share, n * (1 - expected_share)])
26:     chi2, p = stats.chisquare([n_treat, n_control], f_exp=expected)
27:     return {
28:         "n_treat": int(n_treat),
29:         "n_control": int(n_control),
30:         "treat_share": n_treat / n,
31:         "chi2": float(chi2),
32:         "p_value": float(p),
33:     }
```

卡方检验比较两组人数和计划比例（比例取自 `sim.yaml`，没有写死）。业界惯例是 $p < 0.001$ 报警，失衡通常意味着日志或分组有 bug。

### 协变量平衡

**app/causal/experiment.py, lines 36–45**

```python
36: def standardized_mean_diff(x: pd.DataFrame, t: np.ndarray) -> pd.Series:
37:     """SMD per column: (mean_T - mean_C) / sqrt((var_T + var_C) / 2).
38: 
39:     Unlike a t-test, SMD does not shrink with sample size, so it measures
40:     whether the gap is large enough to matter. |SMD| < 0.1 is the usual bar.
41:     """
42:     t = np.asarray(t).astype(bool)
43:     xt, xc = x[t], x[~t]
44:     pooled = np.sqrt((xt.var(ddof=1) + xc.var(ddof=1)) / 2).replace(0, np.nan)
45:     return ((xt.mean() - xc.mean()) / pooled).fillna(0.0)
```

SMD 用均值差除以合并标准差。它和 t 检验不同，不会随样本量变大而变小，所以衡量的是差距大到值不值得在意。所有 $\lvert SMD\rvert < 0.1$ 算通过。

### 平均效应

报告两个估计量。Lin（2013）回归调整是在看结果*之前*就定下的主估计量：用处理、中心化的协变量以及它们的交互项回归流失，标准误用 HC2 稳健标准误。在随机试验里它保持一致，通常还能缩窄区间。旁边同时报告普通均值差和 Neyman 标准误。

**app/causal/experiment.py, lines 69–88**

```python
69: def ate_lin_adjusted(
70:     y: np.ndarray, t: np.ndarray, x: pd.DataFrame, alpha: float = 0.05
71: ) -> dict[str, float]:
72:     """Lin (2013) regression adjustment: y ~ t + x_c + t * x_c, x centered, HC2 errors.
73: 
74:     Using covariates that predict churn shrinks the standard error without
75:     adding bias in a randomized test. The coefficient on t is the ATE.
76:     """
77:     t = np.asarray(t, float)
78:     xc = (x - x.mean()).to_numpy(float)
79:     design = np.column_stack([np.ones_like(t), t, xc, xc * t[:, None]])
80:     fit = sm.OLS(np.asarray(y, float), design).fit(cov_type="HC2")
81:     est, se = -fit.params[1], fit.bse[1]  # negate: report churn reduction
82:     z = stats.norm.ppf(1 - alpha / 2)
83:     return {
84:         "estimate": float(est),
85:         "se": float(se),
86:         "ci_low": float(est - z * se),
87:         "ci_high": float(est + z * se),
88:     }
```

> **主结论用哪个估计**
> 主结论用 Lin 估计（0.58 pp，5% 水平下显著），因为它是事先定好的；均值差（0.76 pp）放在旁边报告。事后挑看起来更好的那个就是挑结果。两者相差不到一个标准误。统计功效也要注意：基线流失 12%、每组 2.5 万人时，80% 功效下能检测出的最小效应约为 0.8 pp，所以 0.6 pp 左右的效应在这样的试验里大约只有一半能达到显著。

### 分配不随机时

在观测数据变体上，流水线把三个估计和真值做对比。交叉拟合的 AIPW 同时用倾向得分模型和两个结果模型，只要其中一部分对，它就无偏。

**app/causal/experiment.py, lines 118–153**

```python
118: def aipw_ate(x: pd.DataFrame, t: np.ndarray, y: np.ndarray, folds: int = 5, seed: int = 0) -> dict:
119:     """Cross-fitted AIPW (doubly robust) estimate of the churn reduction, with a standard error.
120: 
121:     For each fold, the propensity model and the two outcome models are fit on
122:     the other folds and used to score this fold, so no unit is scored by a
123:     model that saw it. The estimate is the mean of the DR scores; its SE is
124:     their standard deviation / sqrt(n).
125: 
126:     The propensity model is a plain logistic regression, chosen for how well
127:     it predicts treatment, not borrowed from the heavily regularized CATE
128:     settings. Those settings pull e(x) toward 0.5, under-weight the rare
129:     high-risk controls, and leave bias (an earlier version missed by ~4 SE).
130:     Whether the weights balance the arms is checked afterwards (weighted SMD).
131:     """
132:     from lightgbm import LGBMClassifier
133:     from sklearn.model_selection import StratifiedKFold
134: 
135:     from app.causal.learners import LGBM_PARAMS, Propensity
136:     from app.causal.metrics import dr_pseudo_outcome
137: 
138:     t, y = np.asarray(t), np.asarray(y, float)
139:     n = len(t)
140:     e, m0, m1 = np.zeros(n), np.zeros(n), np.zeros(n)
141:     for k, (fit_idx, score_idx) in enumerate(
142:         StratifiedKFold(folds, shuffle=True, random_state=seed).split(x, t)
143:     ):
144:         xf, tf, yf = x.iloc[fit_idx], t[fit_idx], y[fit_idx]
145:         xs = x.iloc[score_idx]
146:         e[score_idx] = Propensity(known=None).fit(xf, tf).predict(xs)  # clipped to [0.05, 0.95]
147:         c0 = LGBMClassifier(random_state=seed + k, **LGBM_PARAMS).fit(xf[tf == 0], yf[tf == 0])
148:         c1 = LGBMClassifier(random_state=seed + k, **LGBM_PARAMS).fit(xf[tf == 1], yf[tf == 1])
149:         m0[score_idx] = c0.predict_proba(xs)[:, 1]
150:         m1[score_idx] = c1.predict_proba(xs)[:, 1]
151:     phi = dr_pseudo_outcome(y, t, m0, m1, e)
152:     est, se = float(phi.mean()), float(phi.std(ddof=1) / np.sqrt(n))
153:     return {"estimate": est, "se": se, "ci_low": est - 1.96 * se, "ci_high": est + 1.96 * se, "propensity": e}
```

早先的版本让倾向得分模型沿用增量学习器那套强正则化的 LightGBM 参数。这套参数把 $\hat e(x)$ 往 0.5 拉，少数高风险的对照组客户只拿到大约一半应得的权重，AIPW 偏离真值约 4 个标准误。加权后的平衡检查已经暴露了这个问题（加权后最大 SMD 0.16）。改用普通 logistic 回归、按它预测处理的好坏来选之后，加权最大 SMD 降到 0.038，估计为 +0.12 pp（标准误 0.35），置信区间覆盖真实的 0.62 pp。还剩一点负向偏差，因为 logistic 模型和真实分配规则并不完全一样，这里如实报告。

## 增量学习器（Uplift learners）

所有学习器接口一样：`fit(x, t, y)`，其中 $y$ 是是否流失；`predict(x)` 返回预测的流失*下降量*。分数越大，越应该联系这个客户。

### 基线

**流失风险模型**只用对照组训练，预测的是不发优惠时的流失概率。这是现状，增量模型要打败它。

**k-means 分群**在标准化特征上聚类，群里每个人都拿这个群的 A/B 差值：

**app/causal/learners.py, lines 91–117**

```python
91: class KMeansUplift:
92:     """Segment baseline: cluster customers, then use each cluster's A/B difference.
93: 
94:     This is the "segment-level" approach many teams start with. Every customer
95:     in a cluster gets the same effect estimate.
96:     """
97: 
98:     name = "kmeans"
99: 
100:     def __init__(self, k: int = 8, seed: int = 0):
101:         self.k, self.seed = k, seed
102: 
103:     def fit(self, x: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> KMeansUplift:
104:         t, y = np.asarray(t), np.asarray(y, float)
105:         self.scaler = StandardScaler().fit(x)
106:         self.km = KMeans(n_clusters=self.k, n_init=10, random_state=self.seed)
107:         labels = self.km.fit_predict(self.scaler.transform(x))
108:         self.cluster_tau = np.zeros(self.k)
109:         for c in range(self.k):
110:             in_c = labels == c
111:             treated, control = in_c & (t == 1), in_c & (t == 0)
112:             if treated.any() and control.any():
113:                 self.cluster_tau[c] = y[control].mean() - y[treated].mean()
114:         return self
115: 
116:     def predict(self, x: pd.DataFrame) -> np.ndarray:
117:         return self.cluster_tau[self.km.predict(self.scaler.transform(x))]
```

**常数 ATE** 给每个人同一个效应。它不能给任何人排序，但它是 PEHE 的合适参照：打不过它的学习器并没有找到客户之间真实的差别。

### T-learner

两个分类器，每组一个，增量就是两者预测之差。简单，但每个模型只看到一半数据，误差不会互相抵消。

### X-learner

**app/causal/learners.py, lines 142–174**

```python
142: class XLearner:
143:     """Kuenzel et al. (2019). Impute each unit's effect, then model the effect directly.
144: 
145:     Step 1: fit mu0, mu1 as in the T-learner.
146:     Step 2: imputed effects on churn,
147:             treated units: D1 = y - mu0(x);  control units: D0 = mu1(x) - y.
148:     Step 3: regress D1 and D0 on x to get tau1(x), tau0(x).
149:     Step 4: blend, tau(x) = e(x) * tau0(x) + (1 - e(x)) * tau1(x).
150:     Helps most when one arm is much larger than the other.
151:     """
152: 
153:     name = "x_learner"
154: 
155:     def __init__(self, seed: int = 0, propensity: Propensity | None = None, params: dict | None = None):
156:         self.seed, self.params = seed, params
157:         self.propensity = propensity or Propensity(known=0.5)
158: 
159:     def fit(self, x: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> XLearner:
160:         t, y = np.asarray(t), np.asarray(y, float)
161:         x0, x1 = x[t == 0], x[t == 1]
162:         m0 = _clf(self.seed, self.params).fit(x0, y[t == 0])
163:         m1 = _clf(self.seed + 1, self.params).fit(x1, y[t == 1])
164:         d1 = y[t == 1] - m0.predict_proba(x1)[:, 1]
165:         d0 = m1.predict_proba(x0)[:, 1] - y[t == 0]
166:         self.tau1 = _reg(self.seed + 2, self.params).fit(x1, d1)
167:         self.tau0 = _reg(self.seed + 3, self.params).fit(x0, d0)
168:         self.propensity.fit(x, t)
169:         return self
170: 
171:     def predict(self, x: pd.DataFrame) -> np.ndarray:
172:         e = self.propensity.predict(x)
173:         effect_on_churn = e * self.tau0.predict(x) + (1 - e) * self.tau1.predict(x)
174:         return -effect_on_churn
```

X-learner（Künzel 等，2019）先拟合两个结果模型，再用*另一组*的模型给每个客户补一个效应，把这些补出来的效应对特征回归，最后按倾向得分把两个效应模型加权合并。两组人数不平衡时最有用。在本项目里它的排序最好（第 [结果一览](#) 节）。

### 因果森林

**app/causal/learners.py, lines 177–208**

```python
177: class CausalForest:
178:     """Generalized random forest (Athey, Tibshirani, Wager 2019) via econml CausalForestDML.
179: 
180:     First removes the part of y and t that x predicts (double ML), then grows
181:     trees that split on where the effect differs. Honest splitting gives
182:     valid confidence intervals.
183:     """
184: 
185:     name = "causal_forest"
186: 
187:     def __init__(self, seed: int = 0, n_estimators: int = 300, known_propensity: bool = True):
188:         from econml.dml import CausalForestDML
189:         from sklearn.dummy import DummyClassifier
190: 
191:         # In an RCT the propensity is a constant; the class prior estimates it exactly.
192:         model_t = DummyClassifier(strategy="prior") if known_propensity else LogisticRegression(max_iter=1000)
193:         self.est = CausalForestDML(
194:             model_y=_reg(seed),
195:             model_t=model_t,
196:             discrete_treatment=True,
197:             n_estimators=max(4, n_estimators // 4 * 4),  # econml grows trees in groups of 4
198:             min_samples_leaf=100,
199:             cv=2,
200:             random_state=seed,
201:         )
202: 
203:     def fit(self, x: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> CausalForest:
204:         self.est.fit(np.asarray(y, float), np.asarray(t), X=x.to_numpy(float))
205:         return self
206: 
207:     def predict(self, x: pd.DataFrame) -> np.ndarray:
208:         return -self.est.effect(x.to_numpy(float)).ravel()
```

econml 的 `CausalForestDML` 先去掉特征能预测的那部分流失和处理（双重机器学习），再种诚实树（honest trees），在效应不同的地方分裂。随机试验里倾向得分是已知常数，所以用类别先验的 `DummyClassifier` 就是它的精确模型。

### IPW 学习器

**app/causal/learners.py, lines 211–233**

```python
211: class IPWLearner:
212:     """Transformed-outcome learner (Athey and Imbens 2016), an IPW method for CATE.
213: 
214:     Y* = y * (t - e) / (e * (1 - e)) has E[Y* | x] = mu1(x) - mu0(x), so any
215:     regression of Y* on x estimates the effect. Unbiased, but Y* is very noisy
216:     (values like +2 or -2 for every churner), so it needs a lot of data.
217:     """
218: 
219:     name = "ipw"
220: 
221:     def __init__(self, seed: int = 0, propensity: Propensity | None = None, params: dict | None = None):
222:         self.seed, self.params = seed, params
223:         self.propensity = propensity or Propensity(known=0.5)
224: 
225:     def fit(self, x: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> IPWLearner:
226:         t, y = np.asarray(t, float), np.asarray(y, float)
227:         e = self.propensity.fit(x, t).predict(x)
228:         y_star = y * (t - e) / (e * (1 - e))
229:         self.model = _reg(self.seed, self.params).fit(x, y_star)
230:         return self
231: 
232:     def predict(self, x: pd.DataFrame) -> np.ndarray:
233:         return -self.model.predict(x)
```

变换结果 $Y^* = y(t - e)/(e(1-e))$ 的期望等于效应，所以任何对 $Y^*$ 拟合的回归器都在估计增量。它无偏但噪声很大：$e = 0.5$ 时每个流失者都变成 $± 2$。

### 正则化

客户之间真实效应的差别只有约 1.5 pp。用默认的树参数时，第一版 T-learner、X-learner 和 IPW 的 PEHE 是 4.6 到 7.6 pp，比预测 0 还差得多。修正方法是有依据的，而不是调到某个数：用小而浅的树，再从一个四点网格里为每个学习器选参数，选择标准是验证集上的双重稳健损失（第 [基准测试（Benchmark）](#benchmark) 节），不需要真实效应。

**app/causal/learners.py, lines 30–34**

```python
30: GRID = [
31:     {"num_leaves": leaves, "min_child_samples": child}
32:     for leaves in (4, 8)
33:     for child in (500, 1000)
34: ]
```

## 评估指标（Metrics）

### PEHE

估计效应和真实效应之间的均方根误差，只能在模拟数据上算。

### Qini

按分数排序。对前 $k$ 个人，Qini 曲线计算多留住的人数：实验组留住数减去对照组留住数，对照组按实验组人数缩放。

**app/causal/metrics.py, lines 80–98**

```python
80: def qini_curve(score, retained, t, n_points: int = 100) -> tuple[np.ndarray, np.ndarray]:
81:     """Observed incremental retained customers when contacting the top phi share.
82: 
83:     Q(k) = R_T(k) - R_C(k) * N_T(k) / N_C(k)
84:     R_T, R_C: retained counts in the treated / control part of the top k.
85:     N_T, N_C: treated / control counts in the top k.
86:     The control count is rescaled to the treated group size (Radcliffe 2007).
87:     """
88:     order, group = _order_and_groups(score)
89:     y = np.asarray(retained, float)[order]
90:     tt = np.asarray(t)[order]
91:     rt = np.cumsum(y * (tt == 1))
92:     rc = np.cumsum(y * (tt == 0))
93:     nt = np.cumsum(tt == 1)
94:     nc = np.cumsum(tt == 0)
95:     q = rt - np.divide(rc * nt, nc, out=np.zeros_like(rc), where=nc > 0)
96:     q = _interpolate_ties(np.r_[0.0, q], group)
97:     phi, k = _grid(len(y), n_points)
98:     return np.r_[0.0, phi], np.r_[0.0, q[k]]
```

Qini 系数是这条曲线和随机投放直线之间的平均差距，再除以实验组人数。

### 真实 Qini

在模拟数据上，可以用真实效应代替带噪声的结果：$G(k)$ 是前 $k$ 个人真实 $τ$ 之和。归一化版本除以完美排序时的值，1 表示完美，0 表示随机，可以为负。

**app/causal/metrics.py, lines 63–71**

```python
63: def true_qini(score, tau, n_points: int = 100) -> float:
64:     """Noise-free Qini: Q* = (1 / (M n)) * sum_m [G(k_m) - phi_m * G(n)].
65: 
66:     Random targeting gives 0. Sorting by the true tau gives the maximum.
67:     """
68:     g = expected_gain_curve(score, tau)
69:     n = len(g) - 1
70:     phi, k = _grid(n, n_points)
71:     return float(np.mean(g[k] - phi * g[n]) / n)
```

### 并列分数

k-means 只给出 8 个不同的分数，大批客户分数相同。按行顺序打破并列，结果就会取决于文件怎么排序。这里改为取随机打破并列时的期望：每个并列组内部，累积曲线是组首到组尾的一条直线。

**app/causal/metrics.py, lines 36–48**

```python
36: def _interpolate_ties(cum: np.ndarray, group: np.ndarray) -> np.ndarray:
37:     """Replace a cumulative curve inside each tie group by a straight line
38:     between the group's start and end. This is its expected value under
39:     random tie-breaking. cum has length n+1 with cum[0] = 0."""
40:     n = len(group)
41:     ends = np.flatnonzero(np.r_[group[1:] != group[:-1], True]) + 1  # exclusive end per group
42:     starts = np.r_[0, ends[:-1]]
43:     pos = np.arange(1, n + 1)
44:     g_start, g_end = starts[group], ends[group]
45:     frac = (pos - g_start) / (g_end - g_start)
46:     out = cum.copy()
47:     out[1:] = cum[g_start] + frac * (cum[g_end] - cum[g_start])
48:     return out
```

### 双重稳健得分

**app/causal/metrics.py, lines 156–164**

```python
156: def dr_pseudo_outcome(y, t, m0, m1, e) -> np.ndarray:
157:     """Doubly robust (AIPW) score for the churn REDUCTION of each unit.
158: 
159:     phi = (m0 - m1) + (1-t)(y - m0)/(1-e) - t(y - m1)/e
160:     E[phi | x] equals the true reduction if either the outcome models or the
161:     propensity are right; in an RCT e is known, so phi is unbiased.
162:     """
163:     y, t = np.asarray(y, float), np.asarray(t, float)
164:     return (m0 - m1) + (1 - t) * (y - m0) / (1 - e) - t * (y - m1) / e
```

只要结果模型或倾向得分有一个对，$E[φ \mid x]$ 就等于真实效应；随机试验里倾向得分已知，所以一定对。DR 损失 $mean((φ - \hatτ)^2)$ 等于 PEHE$^2$ 加上一个对所有模型都相同的常数，所以不知道 $τ$ 也能像 PEHE 一样给模型排序。

## Bootstrap 置信区间（Bootstrap）

Bootstrap 只回答一个窄问题：如果换一个同样大小的测试集，观测到的对比会变动多少？模型固定不动，只在测试集上重抽样，而且两组分开抽，组内人数不变。

**app/causal/bootstrap.py, lines 13–27**

```python
13: def stratified_weights(t: np.ndarray, reps: int, seed: int) -> np.ndarray:
14:     """Return a (reps, n) matrix of resample counts.
15: 
16:     Rows are drawn with replacement separately inside the treated and control
17:     arms, so each replicate keeps the same arm sizes as the real test set.
18:     """
19:     rng = np.random.default_rng(seed)
20:     t = np.asarray(t)
21:     w = np.zeros((reps, len(t)), dtype=np.int32)
22:     for arm in (0, 1):
23:         idx = np.flatnonzero(t == arm)
24:         draws = rng.integers(0, len(idx), size=(reps, len(idx)))
25:         for b in range(reps):
26:             np.add.at(w[b], idx[draws[b]], 1)
27:     return w
```

结果是一个重抽样计数矩阵，所以每次重复的增量留存是一次矩阵乘法，不用 Python 循环：

**app/causal/bootstrap.py, lines 30–39**

```python
30: def incremental_retained(w: np.ndarray, mask: np.ndarray, retained: np.ndarray, t: np.ndarray) -> np.ndarray:
31:     """Per replicate: (treated retention - control retention) in the selected group * group size."""
32:     y = np.asarray(retained, float)
33:     sel_t = (mask & (t == 1)).astype(float)
34:     sel_c = (mask & (t == 0)).astype(float)
35:     n_t = w @ sel_t
36:     n_c = w @ sel_c
37:     rate_t = (w @ (sel_t * y)) / np.maximum(n_t, 1)
38:     rate_c = (w @ (sel_c * y)) / np.maximum(n_c, 1)
39:     return (rate_t - rate_c) * (n_t + n_c)
```

> **一个已经修正的错误**
> 第一版把 5 个互相重叠的训练/测试划分的 bootstrap 结果混在一起，报告比值 $(I_\text{uplift} - I_\text{risk})/|I_\text{risk}|$ 的中位数。混在一起的集合估计不了任何定义清楚的量，而且 $I_\text{risk}$ 接近 0 时比值会爆炸（区间从 $-354%$ 到 $+1382%$）。现在的版本对观测读数报告绝对差值，主结论来自相互独立的模拟。

## 基准测试（Benchmark）

30 次中的每一次，基准测试都重新模拟 5 万个用户，按 50/20/30 分成训练、验证、测试集，在训练集上拟合所有模型，在测试集上打分。

**app/causal/benchmark.py, lines 61–78**

```python
61: def fit_models(x_tr, t_tr, y_tr, x_va, phi_va, seed: int, cfg: dict[str, Any], treat_share: float):
62:     """Fit baselines and uplift learners; grid-search the tunable ones by validation DR loss."""
63:     models, info = {}, {}
64:     for name in BASELINES + UPLIFT_LEARNERS:
65:         start = time.perf_counter()
66:         candidates = GRID if name in TUNABLE else [None]
67:         best = None
68:         for params in candidates:
69:             model = make_learner(
70:                 name, seed=seed, treat_share=treat_share, forest_trees=cfg["forest_trees"],
71:                 kmeans_k=cfg["kmeans_k"], params=params,
72:             ).fit(x_tr, t_tr, y_tr)
73:             loss = M.dr_loss(model.predict(x_va), phi_va) if name != "churn_risk" else None
74:             if best is None or (loss is not None and loss < best[1]):
75:                 best = (model, loss, params)
76:         models[name] = best[0]
77:         info[name] = {"dr_loss": best[1], "params": best[2], "fit_seconds": round(time.perf_counter() - start, 2)}
78:     return models, info
```

主模型（因果森林）在任何运行之前就写在 `base.yaml` 里，所以主结论不涉及根据数据的挑选。旁边另报告按验证集 DR 损失的选择，用一个标准误规则，差得不多时退回主模型（各次模拟的选择次数：causal forest 23, x learner 4, ipw 3）。

主结论比较 20% 覆盖率下的真实策略价值。各次模拟相互独立，它们之间的离散程度就是有效的不确定性度量，包含训练和测试两方面的噪声。每次模拟的相对收益是主模型的真实策略价值除以风险排序的，再减 1。主结论是这些相对收益的中位数，区间来自对模拟次数的 bootstrap 重抽样。风险排序的真实价值总是明显大于 0，所以这个比值是稳定的。旁边也报告总和之比：

**app/causal/benchmark.py, lines 172–178**

```python
172: def median_with_ci(values, reps: int = 2000, seed: int = 0) -> dict[str, float]:
173:     """Median of per-draw values with a percentile interval from resampling draws."""
174:     v = np.asarray(values, float)
175:     rng = np.random.default_rng(seed)
176:     boot = np.median(v[rng.integers(0, len(v), size=(reps, len(v)))], axis=1)
177:     lo, hi = np.percentile(boot, [2.5, 97.5])
178:     return {"median": float(np.median(v)), "ci_low": float(lo), "ci_high": float(hi), "n_draws": int(len(v))}
```

**app/causal/benchmark.py, lines 161–169**

```python
161: def ratio_of_totals(model_vals, risk_vals, reps: int = 2000, seed: int = 0) -> dict[str, float]:
162:     """sum(model) / sum(risk) - 1 across draws, with a percentile interval from resampling draws."""
163:     a, b = np.asarray(model_vals, float), np.asarray(risk_vals, float)
164:     point = a.sum() / b.sum() - 1
165:     rng = np.random.default_rng(seed)
166:     idx = rng.integers(0, len(a), size=(reps, len(a)))
167:     boot = a[idx].sum(1) / b[idx].sum(1) - 1
168:     lo, hi = np.percentile(boot, [2.5, 97.5])
169:     return {"estimate": float(point), "ci_low": float(lo), "ci_high": float(hi), "n_draws": int(len(a))}
```

| 模型 | PEHE (pp) | 真实 Qini（归一化） | 20% 覆盖的策略价值 | 净价值策略 ($) |
| --- | --- | --- | --- | --- |
| 流失风险 | -- | 0.39 | 40.6 | -- |
| k-means | 1.88 | 0.13 | 22.5 | −252 |
| 常数 ATE | 1.64 | 0.00 | 18.2 | 0 |
| T-learner | 2.51 | 0.46 | 50.1 | −2,127 |
| X-learner | 1.78 | 0.55 | 53.2 | −620 |
| 因果森林 | 1.61 | 0.47 | 48.5 | −154 |
| IPW | 2.35 | 0.43 | 45.5 | −2,131 |
| Oracle（真实 $τ$） | 0 | 1.00 | 85.6 | 1,801 |
| 随机 | -- | 0.00 | 18.4 | -- |
|  \caption{30 次模拟的均值。策略价值是每 3,000 次联系多留住的人数。净价值策略只联系预测净价值为正的客户，报告他们的真实净价值。} | | | | |

## 方法选择器（Estimator selector）

同一套流程遇到不同样子的数据时也应该做出合理选择。`profile_data` 记录关键事实；`select` 按写好的规则选择，每条规则附带理由，智能体可以解释，审核人可以检查。

**app/causal/selector.py, lines 69–109**

```python
69: def select(p: DataProfile) -> Selection:
70:     """Rule table. Rules are checked in order; later rules adjust earlier choices."""
71:     s = Selection(estimators=[], policy="net_value_top_k", propensity="known")
72: 
73:     if p.design == "observational":
74:         s.estimators = ["causal_forest", "ipw", "x_learner"]
75:         s.propensity = "estimated"
76:         s.reasons.append("Not randomized: treatment depends on x, so we model the propensity "
77:                          "and use estimators that adjust for it. A plain T-learner is not allowed.")
78:         s.warnings.append("Effects rely on no unmeasured confounding; check propensity overlap.")
79:     elif not 0.3 <= p.treat_share <= 0.7:
80:         s.estimators = ["x_learner", "causal_forest", "ipw", "t_learner"]
81:         s.reasons.append(f"Arms are unbalanced (treated share {p.treat_share:.2f}); the X-learner "
82:                          "borrows strength from the large arm to model the small one.")
83:     else:
84:         s.estimators = ["causal_forest", "x_learner", "t_learner", "ipw"]
85:         s.reasons.append("Balanced randomized test: all learners are valid; propensity is known.")
86: 
87:     if p.positive_rate is not None and p.positive_rate < RARE_OUTCOME:
88:         s.estimators = [e for e in s.estimators if e != "t_learner"]
89:         s.warnings.append(f"Rare outcome ({p.positive_rate:.1%}): effect estimates are noisy; "
90:                           "expect wide intervals and prefer pooled learners.")
91:         s.reasons.append("Rare outcome: dropped the T-learner, whose two separate models each see few events.")
92: 
93:     if p.n > LARGE_N:
94:         s.estimators = [e for e in s.estimators if e in ("t_learner", "x_learner", "ipw")] or ["t_learner"]
95:         s.reasons.append(f"N = {p.n:,} is large: skip the causal forest for run time; fit on a subsample if needed.")
96: 
97:     if p.n_arms > 2:
98:         s.policy = "best_arm_net_value"
99:         s.reasons.append(f"{p.n_arms} arms: fit each treatment arm against control and give each "
100:                          "customer the arm with the highest net value, or no contact.")
101: 
102:     if p.outcome_type == "continuous":
103:         s.reasons.append("Continuous outcome: learners use regressors and the effect is in outcome units.")
104: 
105:     if not p.has_value_cost:
106:         s.policy = "tau_top_k" if p.n_arms <= 2 else "best_arm_tau"
107:         s.reasons.append("No value or cost columns: rank by estimated effect. Never rank by risk.")
108: 
109:     return s
```

分配是不是随机的，从数据本身看不出来，所以 `design` 由数据的负责人传入。第 [真实数据集（Real datasets）](#real-datasets) 节展示这些规则在三个公开数据集上的表现。

## 投放策略（Targeting policy）

**app/causal/policy.py, lines 23–42**

```python
23: def rank_by_net_value(
24:     scored: pd.DataFrame,
25:     budget: int,
26:     exclude_ids: set[int] | None = None,
27:     min_net_value: float = 0.0,
28: ) -> pd.DataFrame:
29:     """Pick up to `budget` customers with the highest positive net value.
30: 
31:     scored needs: customer_id, tau_hat, value, offer_cost.
32:     exclude_ids: customers contacted recently (cooldown), from memory.
33:     """
34:     df = scored.copy()
35:     df["net_value"] = net_value(df["tau_hat"], df["value"], df["offer_cost"])
36:     if exclude_ids:
37:         df = df[~df["customer_id"].isin(exclude_ids)]
38:     df = df[(df["tau_hat"] > 0) & (df["net_value"] > min_net_value)]
39:     df = df.sort_values("net_value", ascending=False).head(budget).reset_index(drop=True)
40:     df["rank"] = np.arange(1, len(df) + 1)
41:     df["offer"] = OFFER_NAME
42:     return df
```

$\hatτ ≤ 0$ 的客户无论风险多高都不发优惠。净价值为正的客户比预算少时，就少发；花光预算不是目标。

## 真实数据集（Real datasets）

三个公开的增量数据集用来检验选择器。它们不在仓库里，下载方法见操作手册。每个读取函数都把文件转成同一格式，我们希望变多的结果统一叫 `good`（留存、访问）。

**scripts/run_real_benchmarks.py, lines 43–57**

```python
43: def evaluate(ds, estimators: list[str], seed: int = 0, trees: int = 200) -> dict:
44:     """Fit each allowed learner on 70%, score Qini on 30%. Learners model bad = 1 - good."""
45:     tr, te = train_test_split(np.arange(len(ds.t)), train_size=0.7, stratify=ds.t, random_state=seed)
46:     share = float(ds.t[tr].mean())  # known assignment share of this randomized test
47:     bad = 1 - ds.good
48:     rows = {}
49:     for name in ["churn_risk"] + estimators:
50:         model = make_learner(name, seed=seed, treat_share=share, forest_trees=trees)
51:         model.fit(ds.x.iloc[tr], ds.t[tr], bad[tr])
52:         # churn_risk scores P(bad outcome without treatment): the usual "highest risk first" list.
53:         score = model.predict(ds.x.iloc[te])
54:         rows[name] = qini_with_ci(score, ds.good[te], ds.t[te])
55:     rng = np.random.default_rng(seed)
56:     rows["random"] = qini_with_ci(rng.random(len(te)), ds.good[te], ds.t[te])
57:     return {"n_train": len(tr), "n_test": len(te), "treat_share": share, "qini": rows}
```

{

| 数据集 | 选择器选了什么、为什么 | 留出集 Qini（95% CI） |
| --- | --- | --- |
| Orange 电信流失（Verhelst 等，2023），11,896 行，76% 处理，流失率 3.4% | X-learner、因果森林、IPW；结果稀少，去掉 T-learner；没有价值数据，按效应排序 | 没有模型胜过随机，所有区间都含 0 |
| Hillstrom 邮件（2008），64,000 行，3 组 | 四个学习器全部可用，每个处理组单独对对照组建模 | 女装邮件：因果森林 $+0.0072$（$+0.0041$, $+0.0101$），X-learner $+0.0072$，T-learner $+0.0066$。男装邮件：都不胜过随机 |
| Criteo 广告（Diemert 等，2018），1398 万行中抽 70,086 行，85% 处理 | 按全表规模去掉森林；结果稀少去掉 T-learner；剩 X-learner 和 IPW | X-learner $+0.0032$（$-0.0001$, $+0.0062$），边缘 |
}

## 打分器（Scorer bundle）

上线服务和智能体都不需要知道模型里面是哪个学习器，只调用一个方法：

**app/causal/scorer.py, lines 31–39**

```python
31:     def score(self, customers: pd.DataFrame) -> pd.DataFrame:
32:         """Add tau_hat (churn reduction), churn_risk, and net_value columns."""
33:         x = feature_matrix(customers)[self.feature_columns]
34:         out = customers.copy()
35:         out["tau_hat"] = self.uplift_model.predict(x)
36:         out["churn_risk"] = self.risk_model.predict(x)
37:         out["net_value"] = out["tau_hat"] * out["value"] - out["offer_cost"]
38:         out["model_version"] = self.version
39:         return out
```

打分器用 joblib 保存，并和训练数据、配置的哈希值一起记录到 MLflow。

# 智能体系统

## 智能体状态（Agent state）

LangGraph 在节点之间传递一个字典，每个节点只返回它改动的键。服务（数据库、SQL、知识库、记忆、模型）每次运行构建一次后注入，测试可以换成数据库副本。

**archive/agents_archive/state.py, lines 50–59**

```python
50: @dataclass
51: class Deps:
52:     """Services injected into every node, built once per run."""
53: 
54:     settings: dict[str, Any]
55:     store: Store
56:     sql: SQLService
57:     kb: KnowledgeBase
58:     memory: MemoryService
59:     scorer: UpliftScorer | None
```

## 智能体图（Agent graph）

**archive/agents_archive/graph.py, lines 73–105**

```python
73: def build_graph(deps: Deps):
74:     g = StateGraph(AgentState)
75:     nodes = {
76:         "router": route,
77:         "memory_load": load_memory,
78:         "sql": run_sql_agent,
79:         "ml": run_ml_agent,
80:         "rag": run_rag_agent,
81:         "policy": run_policy_agent,
82:         "reviewer": run_reviewer,
83:         "save_offers": save_offers,
84:         "report": run_report,
85:         "memory_save": save_memory,
86:     }
87:     for name, fn in nodes.items():
88:         g.add_node(name, partial(fn, deps=deps))
89: 
90:     g.add_edge(START, "router")
91:     g.add_edge("router", "memory_load")
92:     g.add_edge("memory_load", "sql")
93:     g.add_conditional_edges("sql", after_sql, {"rag": "rag", "ml": "ml"})
94:     g.add_edge("ml", "rag")
95:     g.add_conditional_edges("rag", after_rag, {"policy": "policy", "report": "report"})
96:     g.add_edge("policy", "reviewer")
97:     max_retries = deps.settings["agent"]["max_review_retries"]
98:     g.add_conditional_edges(
99:         "reviewer", partial(after_review, max_retries=max_retries),
100:         {"save_offers": "save_offers", "report": "report", "policy": "policy"},
101:     )
102:     g.add_edge("save_offers", "report")
103:     g.add_edge("report", "memory_save")
104:     g.add_edge("memory_save", END)
105:     return g.compile()
```

条件边决定路由。方法类问题从 SQL 直接到检索再到报告。投放请求要经过策略和审核。审核之后：通过就把名单存为待审批；有可修复问题就退回策略智能体（最多两次）；有阻断问题就结束并说明原因。

**archive/agents_archive/graph.py, lines 64–70**

```python
64: def after_review(state: AgentState, max_retries: int) -> str:
65:     review = state["review"]
66:     if review["passed"]:
67:         return "save_offers"
68:     if review["blocking"] or state.get("retries", 0) > max_retries:
69:         return "report"
70:     return "policy"
```

## 记忆智能体（Memory agent）

运行开始时，记忆智能体载入最近几次运行、审核人反馈和冷却名单（30 天内联系过的客户）。之前审核人排除的客户，这次也排除。运行结束时保存一条简短摘要。

**archive/agents_archive/memory_agent.py, lines 11–24**

```python
11: def load_memory(state: AgentState, deps: Deps) -> AgentState:
12:     days = deps.settings["agent"]["contact_cooldown_days"]
13:     feedback = deps.memory.recall("feedback", limit=5)
14:     # Reviewer feedback can carry customer exclusions for future campaigns.
15:     excluded = {int(i) for f in feedback for i in f["content"].get("exclude_ids", [])}
16:     return {
17:         "memory": {
18:             "recent_runs": deps.memory.recall("run", limit=3),
19:             "feedback": feedback,
20:             "cooldown_ids": sorted(deps.memory.recently_contacted(days)),
21:             "excluded_ids": sorted(excluded),
22:         },
23:         "trace": state.get("trace", []) + ["memory_agent: loaded runs, feedback, cooldown list"],
24:     }
```

## SQL 智能体（SQL agent）

**archive/agents_archive/sql_agent.py, lines 18–27**

```python
18: def run_sql_agent(state: AgentState, deps: Deps) -> AgentState:
19:     results, notes = {}, []
20:     for name in QUERIES_BY_INTENT.get(state["intent"], []):
21:         params = (state.get("customer_id"),) if name == "customer" else ()
22:         try:
23:             results[name] = deps.sql.run_template(name, params).to_dict("records")
24:         except Exception as exc:  # missing table before the first pipeline run
25:             notes.append(f"{name} failed: {exc}")
26:     trace = f"sql_agent: ran {', '.join(results) or 'no queries'}" + (f" ({'; '.join(notes)})" if notes else "")
27:     return {"sql": results, "trace": state.get("trace", []) + [trace]}
```

每种意图对应若干命名查询。参数由驱动绑定，从不拼进 SQL 文本。

## ML 智能体（ML agent）

**archive/agents_archive/ml_agent.py, lines 25–61**

```python
25: def run_ml_agent(state: AgentState, deps: Deps) -> AgentState:
26:     trace = list(state.get("trace", []))
27:     exp_df = deps.store.read_table("experiment")
28: 
29:     experiment = _report(deps, "experiment.json")
30:     if experiment is None:
31:         experiment = analyze_experiment(exp_df, feature_matrix(exp_df), expected_share=deps.settings["sim"]["treat_share"])
32:         trace.append("ml_agent: no saved experiment report; analyzed the table directly")
33: 
34:     # The design (randomized or not) comes from the data owner's metadata.
35:     profile = profile_data(exp_df, "treatment", "churn_30d", design="rct", value_col="value", cost_col="offer_cost")
36:     selection = select(profile)
37:     trace.append("ml_agent: " + describe(profile, selection).splitlines()[1])
38: 
39:     model = {"method": None, "version": None}
40:     if deps.scorer is not None:
41:         model = {"method": deps.scorer.method, "version": deps.scorer.version, "metrics": deps.scorer.metrics}
42:         bench = _report(deps, "benchmark.json")
43:         if bench:
44:             model["headline"] = bench["headline"]
45:             model["observed_readout"] = bench["observed_readout_draw0"]
46:     else:
47:         trace.append("ml_agent: no trained model found; run the pipeline first")
48: 
49:     return {
50:         "experiment": {
51:             "valid": experiment["valid"],
52:             "srm_p": experiment["srm"]["p_value"],
53:             "max_abs_smd": experiment["balance"]["max_abs_smd"],
54:             "ate_lin": experiment["ate_lin"],
55:             "ate_diff_in_means": experiment["ate_diff_in_means"],
56:         },
57:         "profile": profile.__dict__,
58:         "selection": selection.to_dict(),
59:         "model": model,
60:         "trace": trace,
61:     }
```

ML 智能体在请求过程中不训练模型，训练属于定时流水线。它读取实验报告、给数据画像、运行选择器，并附上冠军模型的版本和基准测试主结论。

## RAG 智能体（RAG agent）

**archive/agents_archive/rag_agent.py, lines 20–31**

```python
20: def run_rag_agent(state: AgentState, deps: Deps) -> AgentState:
21:     selection = state.get("selection") or {}
22:     query = " ".join(
23:         [state.get("question", ""), EXTRA_QUERY.get(state["intent"], "")]
24:         + selection.get("estimators", [])[:1]
25:         + selection.get("warnings", [])
26:     )
27:     hits = deps.kb.search(query, k=3)
28:     return {
29:         "knowledge": [{"citation": h.citation(), "text": h.text, "score": round(h.score, 3)} for h in hits],
30:         "trace": state.get("trace", []) + [f"rag_agent: {len(hits)} passages ({', '.join(h.citation() for h in hits)})"],
31:     }
```

检索语句把问题和 ML 智能体的发现（所选方法和警告）拼在一起，引用的规则就和当前情况对得上。每条结果都带着文件名和小节标题。

## 策略智能体（Policy agent）

**archive/agents_archive/policy_agent.py, lines 27–54**

```python
27: def run_policy_agent(state: AgentState, deps: Deps) -> AgentState:
28:     constraints = state.get("constraints") or {}
29:     memory = state.get("memory") or {}
30:     exclude = set(memory.get("cooldown_ids", [])) | set(memory.get("excluded_ids", []))
31:     exclude |= set(constraints.get("exclude_ids", []))
32: 
33:     scored = load_scores(deps)
34:     policy = (state.get("selection") or {}).get("policy", "net_value_top_k")
35:     budget = int(state.get("budget") or deps.settings["agent"]["default_budget"])
36:     if policy.startswith("tau"):
37:         offers = rank_by_tau(scored, budget, exclude)
38:     else:
39:         offers = rank_by_net_value(scored, budget, exclude, constraints.get("min_net_value", 0.0))
40: 
41:     cols = ["customer_id", "rank", "tau_hat", "churn_risk", "value", "offer_cost", "net_value", "offer"]
42:     records = offers[[c for c in cols if c in offers]].to_dict("records")
43:     summary = policy_summary(offers)
44:     summary.update({"budget": budget, "eligible_positive_net": int((scored["net_value"] > 0).sum()),
45:                     "excluded": len(exclude), "policy": policy})
46:     return {
47:         "offers": records,
48:         "policy_summary": summary,
49:         "campaign_id": state.get("campaign_id") or f"cmp-{time.strftime('%Y%m%d-%H%M%S')}",
50:         "trace": state.get("trace", []) + [
51:             f"policy_agent: {summary['n_offers']} offers (budget {budget}, "
52:             f"{summary['eligible_positive_net']} with positive net value, {len(exclude)} excluded)"
53:         ],
54:     }
```

排除名单有三个来源：冷却名单、以前的审核反馈、本次审核人加的约束。

## 审核智能体（Reviewer agent）

**archive/agents_archive/reviewer_agent.py, lines 18–64**

```python
18: def review(state: AgentState, settings: dict) -> dict:
19:     blocking, fixable, bad_ids = [], [], set()
20:     exp = state.get("experiment") or {}
21:     exp_cfg = settings["experiment"]
22: 
23:     if exp.get("srm_p", 1.0) < exp_cfg["srm_alpha"]:
24:         blocking.append(f"SRM: arm sizes differ from the plan (p = {exp['srm_p']:.2g})")
25:     if exp.get("max_abs_smd", 0.0) >= exp_cfg["smd_threshold"]:
26:         blocking.append(f"Imbalance: max |SMD| = {exp['max_abs_smd']:.3f}")
27: 
28:     model = state.get("model") or {}
29:     allowed = (state.get("selection") or {}).get("estimators", [])
30:     if model.get("method") and model["method"] not in allowed:
31:         blocking.append(f"Estimator {model['method']} is not allowed for this data ({', '.join(allowed)})")
32:     qini = (model.get("metrics") or {}).get("qini_true_normalized")
33:     if qini is not None and qini <= 0:
34:         blocking.append("Model ranks no better than random (normalized Qini <= 0)")
35: 
36:     offers = state.get("offers") or []
37:     memory = state.get("memory") or {}
38:     cooldown = set(memory.get("cooldown_ids", [])) | set(memory.get("excluded_ids", []))
39:     seen = set()
40:     for o in offers:
41:         cid = int(o["customer_id"])
42:         if o["tau_hat"] <= 0:
43:             fixable.append(f"customer {cid}: predicted effect <= 0 (sleeping dog or no effect)")
44:             bad_ids.add(cid)
45:         elif o["net_value"] <= 0:
46:             fixable.append(f"customer {cid}: net value <= 0")
47:             bad_ids.add(cid)
48:         if cid in cooldown:
49:             fixable.append(f"customer {cid}: contacted recently or excluded by a reviewer")
50:             bad_ids.add(cid)
51:         if cid in seen:
52:             fixable.append(f"customer {cid}: listed twice")
53:         seen.add(cid)
54:     budget = int(state.get("budget") or settings["agent"]["default_budget"])
55:     if len(offers) > budget:
56:         fixable.append(f"{len(offers)} offers exceed the budget of {budget}")
57: 
58:     return {
59:         "passed": not blocking and not fixable,
60:         "blocking": blocking,
61:         "fixable": fixable[:20],
62:         "n_fixable": len(fixable),
63:         "bad_ids": sorted(bad_ids),
64:     }
```

阻断问题表示证据不可信：SRM 或平衡检查没过、所用方法不在选择器允许范围内、模型排序不比随机好。可修复问题针对单个优惠：效应为负、净价值为负、在冷却期、重复、超出预算。每份名单最后仍要人通过 API 审批（第 [API](#api) 节）。

## 报告（Report）

**archive/agents_archive/report.py, lines 102–111**

```python
102: def run_report(state: AgentState, deps: Deps) -> AgentState:
103:     provider = get_provider(deps.settings["agent"]["provider"])
104:     template = build_text(state, deps)
105:     facts = {k: state.get(k) for k in ("intent", "experiment", "policy_summary", "review", "model")}
106:     narrative = provider.narrate(facts, template)
107:     return {
108:         "narrative": narrative,
109:         "provider": provider.name,
110:         "trace": state.get("trace", []) + [f"report: written by {provider.name} provider"],
111:     }
```

简报来自模板，只使用状态里的数字。可选的大模型只能改写措辞。

## 文本提供方（Providers）

确定性提供方用关键词规则路由、用模板生成文字，所以测试和 CI 不需要联网。可选的 Claude 提供方只改写叙述，而且它写出的每个数字都必须已经在模板里出现：

**archive/agents_archive/providers.py, lines 72–75**

```python
72: def numbers_match(text: str, reference: str) -> bool:
73:     """Every number in `text` must also appear in `reference` (the template built from state)."""
74:     allowed = set(re.findall(r"-?\d+(?:[.,]\d+)?", reference))
75:     return all(n in allowed for n in re.findall(r"-?\d+(?:[.,]\d+)?", text))
```

**archive/agents_archive/providers.py, lines 49–69**

```python
49:     def narrate(self, facts: dict[str, Any], template_text: str) -> str:
50:         response = self.client.beta.messages.create(
51:             model=self.model,
52:             max_tokens=2000,
53:             betas=["server-side-fallback-2026-07-01"],
54:             fallbacks="default",
55:             output_config={"effort": "low"},
56:             system=(
57:                 "You write short briefs for a retention manager. Use only the facts given. "
58:                 "Keep every number exactly as written. Plain sentences, no headings, under 180 words."
59:             ),
60:             messages=[{
61:                 "role": "user",
62:                 "content": "Facts (JSON):\n" + json.dumps(facts, default=str)
63:                 + "\n\nDraft to improve:\n" + template_text,
64:             }],
65:         )
66:         if response.stop_reason == "refusal":
67:             return template_text
68:         text = "".join(b.text for b in response.content if b.type == "text").strip()
69:         return text if numbers_match(text, template_text) else template_text
```

模型拒绝、加了新数字或者没装 SDK 时，都改用模板文字。

## SQL 服务（SQL service）

**app/services/sql_service.py, lines 49–58**

```python
49: def check_sql(sql: str) -> str:
50:     """Accept one SELECT (or WITH ... SELECT) statement; reject anything else."""
51:     stripped = sql.strip().rstrip(";").strip()
52:     if ";" in stripped:
53:         raise SQLGuardError("only one statement is allowed")
54:     if not re.match(r"^(select|with)\b", stripped, re.I):
55:         raise SQLGuardError("only SELECT queries are allowed")
56:     if _FORBIDDEN.search(stripped):
57:         raise SQLGuardError("query contains a forbidden keyword")
58:     return stripped
```

自由 SQL（只来自可选的大模型路径）必须是一条不含写操作关键词的 SELECT，然后在只读连接上执行。测试会尝试 `DROP`、多条语句、`UPDATE` 和 `PRAGMA`。

## 知识检索（Knowledge retrieval）

**app/services/knowledge.py, lines 54–63**

```python
54:     def search(self, query: str, k: int = 3, min_score: float = 0.05) -> list[Hit]:
55:         if self.matrix is None:
56:             return []
57:         sims = cosine_similarity(self.vectorizer.transform([query]), self.matrix).ravel()
58:         order = sims.argsort()[::-1][:k]
59:         return [
60:             Hit(self.chunks[i][0], self.chunks[i][1], self.chunks[i][2], float(sims[i]))
61:             for i in order
62:             if sims[i] >= min_score
63:         ]
```

知识库是 `docs/knowledge` 里的 8 张简短 markdown 卡片，按 `##` 标题切块。几十个块用 TF-IDF 加余弦相似度就够了，不需要向量模型。

## 记忆（Memory）

**app/services/memory.py, lines 56–63**

```python
56:     def recently_contacted(self, days: int, now: datetime | None = None) -> set[int]:
57:         """Customer ids contacted within the last `days` days (cooldown list)."""
58:         since = ((now or utc_now()) - timedelta(days=days)).isoformat()
59:         with self.store.connect() as conn:
60:             rows = conn.execute(
61:                 "SELECT DISTINCT customer_id FROM contacts WHERE contacted_at >= ?", (since,)
62:             ).fetchall()
63:         return {int(r[0]) for r in rows}
```

只有人工批准活动之后才记录联系。这样冷却期才真实：被驳回的名单不会让这些客户下个月被挡住。

# 工程化

## 流水线（Pipeline）

每一步都是普通函数，命令行、测试和 Airflow 跑的是同一份代码。

**pipelines/run_pipeline.py, lines 59–76**

```python
59: def step_generate(cfg) -> dict[str, Any]:
60:     """Simulate the A/B test, an observational variant, and the current subscriber base."""
61:     store = Store(cfg["paths"]["database"])
62:     n, seed, sim = cfg["n_subscribers"], cfg["seed"], cfg["sim"]
63:     exp = simulate(n, seed, sim, "rct")
64:     obs = simulate(n, seed, sim, "observational")
65:     cur = simulate(n, seed + CURRENT_SEED_OFFSET, sim, "rct")
66: 
67:     # Tables the agent can query never contain the oracle columns.
68:     store.write_table("experiment", exp.drop(columns=ORACLE_COLUMNS))
69:     store.write_table("observational", obs.drop(columns=ORACLE_COLUMNS))
70:     current = cur[["customer_id"] + FEATURES + ["value", "offer_cost"]]
71:     store.write_table("current_subscribers", current)
72:     # Oracle tables exist only for evaluation (and the agent eval), never for decisions.
73:     store.write_table("oracle_experiment", exp[["customer_id"] + ORACLE_COLUMNS])
74:     store.write_table("oracle_observational", obs[["customer_id"] + ORACLE_COLUMNS])
75:     store.write_table("oracle_current", cur[["customer_id"] + ORACLE_COLUMNS])
76:     return {"status": "success", "rows": {"experiment": len(exp), "observational": len(obs), "current": len(cur)}}
```

**pipelines/run_pipeline.py, lines 97–110**

```python
97: def step_analyze(cfg) -> dict[str, Any]:
98:     """SRM, balance, and the average effect. Stops the pipeline if the test is invalid."""
99:     store = Store(cfg["paths"]["database"])
100:     exp = store.read_table("experiment")
101:     obs = store.read_table("observational").merge(store.read_table("oracle_observational"), on="customer_id")
102:     result = analyze_experiment(
103:         exp, feature_matrix(exp), cfg["experiment"]["srm_alpha"],
104:         cfg["experiment"]["smd_threshold"], cfg["sim"]["treat_share"],
105:     )
106:     result["observational_check"] = observational_check(obs, feature_matrix(obs))
107:     _save_json(result, _reports(cfg) / "experiment.json")
108:     if not result["valid"]:
109:         raise RuntimeError("experiment failed SRM or balance checks; stop before modeling")
110:     return result
```

试验没通过 SRM 或平衡检查时，`step_analyze` 会抛错，后面所有步骤都停止。

## 质量闸门（Quality gates）

**pipelines/gates.py, lines 17–38**

```python
17: def evaluate_gates(experiment: dict[str, Any], bench: dict[str, Any]) -> dict[str, Any]:
18:     table = bench["table"]
19:     primary = bench["primary_model"]
20:     lin = experiment["ate_lin"]
21: 
22:     checks = {
23:         # The A/B test itself must be valid before anything downstream counts.
24:         "srm_passed": experiment["srm"]["passed"],
25:         "balance_passed": experiment["balance"]["passed"],
26:         "ate_ci_finite": _finite(lin["estimate"], lin["ci_low"], lin["ci_high"]),
27:         # Qini check: the primary model ranks better than random and better than k-means.
28:         "qini_beats_random": table[primary]["qini_true_normalized"]["mean"] > 0,
29:         "qini_beats_kmeans": table[primary]["qini_true_normalized"]["mean"]
30:         > table["kmeans"]["qini_true_normalized"]["mean"],
31:         # Policy-value check: at the planned coverage, uplift targeting keeps at least
32:         # as many customers as churn-risk targeting, on average over draws.
33:         "policy_value_vs_risk": table[primary]["policy_true"]["mean"] >= table["churn_risk"]["policy_true"]["mean"],
34:         "no_nan_metrics": all(
35:             _finite(cell["mean"]) for row in table.values() for cell in row.values() if cell is not None
36:         ),
37:     }
38:     return {"passed": all(checks.values()), "checks": checks}
```

这些是第一次完整运行前写好的合理性检查，不是显著性检验，也不是看了结果再定的目标。策略价值闸门比较的是多次模拟的均值。更严格的规则（收益置信区间下界大于 0）现在也能过（4.0 人），但不作为闸门。

## MLflow 注册表（MLflow registry）

**app/services/registry.py, lines 41–80**

```python
41: def log_and_register(
42:     scorer_path: Path,
43:     params: dict[str, Any],
44:     metrics: dict[str, float],
45:     report_path: Path | None,
46:     cfg: dict,
47:     promote: bool,
48: ) -> dict[str, Any]:
49:     """Log one run, register the scorer as a new model version, promote if allowed."""
50:     mlflow, client = _client(cfg)
51:     name = cfg["mlflow"]["model_name"]
52:     exp_name = cfg["mlflow"]["experiment"]
53:     if client.get_experiment_by_name(exp_name) is None:
54:         # Keep run artifacts next to the database, not in ./mlruns of whatever folder we run from.
55:         artifact_root = Path(cfg["paths"]["artifacts"]) / "mlartifacts"
56:         client.create_experiment(exp_name, artifact_location=artifact_root.resolve().as_uri())
57:     mlflow.set_experiment(exp_name)
58:     with mlflow.start_run() as run:
59:         mlflow.log_params(params)
60:         mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
61:         mlflow.log_artifact(str(scorer_path), artifact_path="scorer")
62:         if report_path and Path(report_path).exists():
63:             mlflow.log_artifact(str(report_path), artifact_path="reports")
64:         mlflow.set_tag("gates_passed", str(promote))
65: 
66:     version = client.create_model_version(
67:         name=_ensure_model(client, name), source=f"runs:/{run.info.run_id}/scorer", run_id=run.info.run_id
68:     ).version
69: 
70:     previous = None
71:     if promote:
72:         try:
73:             previous = client.get_model_version_by_alias(name, CHAMPION).version
74:         except Exception:  # no champion yet
75:             previous = None
76:         if previous and previous != version:
77:             client.set_registered_model_alias(name, PREVIOUS, previous)
78:         client.set_registered_model_alias(name, CHAMPION, version)
79:     return {"model_name": name, "version": str(version), "run_id": run.info.run_id,
80:             "promoted": promote, "previous_champion": previous}
```

每次运行都记录参数、指标、打分器文件和基准报告。新版本只有在闸门全部通过时才拿到 `champion` 别名；旧冠军保留 `previous_champion` 别名。回滚就是交换这两个别名：

**app/services/registry.py, lines 91–99**

```python
91: def rollback(cfg: dict) -> dict[str, Any]:
92:     """Point `champion` back at `previous_champion`, and swap the two aliases."""
93:     _, client = _client(cfg)
94:     name = cfg["mlflow"]["model_name"]
95:     current = client.get_model_version_by_alias(name, CHAMPION).version
96:     previous = client.get_model_version_by_alias(name, PREVIOUS).version
97:     client.set_registered_model_alias(name, CHAMPION, previous)
98:     client.set_registered_model_alias(name, PREVIOUS, current)
99:     return {"model_name": name, "champion": str(previous), "previous_champion": str(current)}
```

服务加载 `models:/uplift_scorer@champion`，MLflow 连不上时退回本地文件。所有依赖模型的 API 响应都会带上版本号。

## API

FastAPI 服务提供健康检查、模型信息、重载、实验和基准报告、打分、简单排序、完整智能体，以及活动审批。审批接口就是人工那一步：

**archive/agents_archive/legacy/api/campaign_endpoints.py (earlier version, lines 126–143 of app/api/main.py)**

```python
126: @app.post("/campaigns/{campaign_id}/decision")
127: def campaign_decision(campaign_id: str, req: ApproveRequest, deps: Deps = Depends(get_deps)) -> dict:
128:     """Human sign-off. Approval logs contacts (which start the cooldown); exclusions go to memory."""
129:     if "pending_offers" not in deps.store.tables():
130:         raise HTTPException(404, "no pending campaigns")
131:     pending = deps.store.query("SELECT * FROM pending_offers WHERE campaign_id = ?", (campaign_id,))
132:     if pending.empty:
133:         raise HTTPException(404, f"campaign {campaign_id} not found")
134:     deps.memory.remember("feedback", {"campaign_id": campaign_id, "reviewer": req.reviewer,
135:                                       "approve": req.approve, "exclude_ids": req.exclude_ids, "note": req.note})
136:     sent = 0
137:     if req.approve:
138:         to_send = pending[~pending["customer_id"].isin(req.exclude_ids)]
139:         sent = deps.store.log_contacts(to_send, campaign_id, datetime.now(UTC).isoformat())
140:     status = "approved" if req.approve else "rejected"
141:     with deps.store.connect() as conn:
142:         conn.execute("UPDATE pending_offers SET status = ? WHERE campaign_id = ?", (status, campaign_id))
143:     return {"campaign_id": campaign_id, "status": status, "contacts_logged": sent}
```

## 界面（UI）

`app/ui/streamlit_app.py` 有四个标签页。*Experiment* 显示 SRM、平衡、两个 ATE 估计和观测数据对比。*Benchmark* 显示主结论、指标表和 Qini 曲线（观测或真实）。*Targeting* 有预算滑块，对比同样规模的增量名单和风险名单。*Agent* 运行智能体，显示简报、审核结果和执行轨迹。

## Docker

同一个镜像用于 API、界面、流水线任务和 MLflow 服务器。先装依赖再复制代码，改代码不会重装包。
\lstinputlisting[language=bash,numbers=none,title={`infra/docker/Dockerfile`}]{../../infra/docker/Dockerfile}

## Airflow

**archive/retention_workflow/uplift_pipeline.py, lines 30–43**

```python
30: @dag(
31:     dag_id="uplift_retention_weekly",
32:     schedule="0 6 * * 1",  # Mondays 06:00
33:     start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
34:     catchup=False,
35:     max_active_runs=1,
36:     default_args={"retries": 1, "retry_delay": timedelta(minutes=10)},
37:     tags=["uplift", "retention", "causal"],
38: )
39: def uplift_retention_weekly():
40:     steps = ["generate", "validate", "analyze", "benchmark", "train", "gates", "register", "score", "agent"]
41:     tasks = [task(task_id=s)(_run)(s) for s in steps]
42:     for upstream, downstream in zip(tasks, tasks[1:], strict=False):
43:         upstream >> downstream
```

DAG 每周一运行。每个任务调用一个流水线步骤，DAG 本身不含逻辑，直接跑这些步骤就能测试它。

## 持续集成（CI）

\lstinputlisting[language=bash,numbers=none,title={`.github/workflows/ci.yml`}]{../../.github/workflows/ci.yml}
CI 依次运行代码检查、测试、小规模流水线（3 次模拟、100 棵树），任何闸门失败就失败，然后运行智能体评测并演练一次回滚。本地测试共 70 个；测试目录按要求不放进公开仓库，所以在 GitHub 上那一步会显示已跳过。

## 智能体评测（Agent evaluation）

`archive/agents_archive/legacy/evals/golden_cases.json` 里有 9 个标准用例：两种预算的投放、试验问题、两个方法问题、单客户查询、活动批准后的冷却期，以及两个审核人必须拦下的人为注入错误。每个用例都在数据库副本上运行，评测不会改动真实的优惠和记忆。

**archive/agents_archive/legacy/pipelines/agent_eval.py, lines 55–89**

```python
55: def check(case: dict, state: dict, deps: Deps) -> list[str]:
56:     """Return the list of failed expectations (empty = pass)."""
57:     exp, fails = case["expect"], []
58:     rev = state.get("review") or {}
59:     if "intent" in exp and state.get("intent") != exp["intent"]:
60:         fails.append(f"intent {state.get('intent')} != {exp['intent']}")
61:     if "review_passed" in exp and rev.get("passed") != exp["review_passed"]:
62:         fails.append(f"review passed = {rev.get('passed')}")
63:     offers = pd.DataFrame(state.get("offers") or [])
64:     if exp.get("offers_valid") and not offers.empty:
65:         if (offers["tau_hat"] <= 0).any() or (offers["net_value"] <= 0).any():
66:             fails.append("an offer has tau_hat <= 0 or net value <= 0")
67:     if exp.get("within_budget") and len(offers) > case["budget"]:
68:         fails.append(f"{len(offers)} offers > budget {case['budget']}")
69:     if exp.get("beats_population_true_effect") and not offers.empty:
70:         oracle = deps.store.read_table("oracle_current")
71:         chosen = oracle[oracle["customer_id"].isin(offers["customer_id"])]["true_cate"].mean()
72:         if not chosen > oracle["true_cate"].mean():
73:             fails.append("chosen customers do not have a higher true effect than average")
74:     if exp.get("no_recent_contacts") and not offers.empty:
75:         contacted = set(deps.store.read_table("contacts")["customer_id"])
76:         if contacted & set(offers["customer_id"]):
77:             fails.append("offered to customers inside the cooldown window")
78:     for text in exp.get("narrative_has", []):
79:         if text not in (state.get("narrative") or ""):
80:             fails.append(f"narrative missing '{text}'")
81:     if "citation_has" in exp:
82:         cites = " ".join(h["citation"] for h in state.get("knowledge") or [])
83:         if exp["citation_has"] not in cites:
84:             fails.append(f"no citation from {exp['citation_has']} (got: {cites})")
85:     if "fixable_issue" in exp and not any(exp["fixable_issue"] in i for i in rev.get("fixable", [])):
86:         fails.append("expected fixable issue not raised")
87:     if "blocking_issue" in exp and not any(exp["blocking_issue"] in i for i in rev.get("blocking", [])):
88:         fails.append("expected blocking issue not raised")
89:     return fails
```

其中一项检查用到模拟的隐藏真值：智能体选中的客户，真实效应必须高于当前用户的平均水平。

# 串起来

## 一个客户的旅程

以当前客户群里的 42 号客户为例，月费 $8.99（客户价值 $75.52，优惠成本 $2.80）。

1. 流水线用冠军因果森林给这批客户打分：流失风险 6.3%，预测流失下降 −0.48 pp。
2. 净价值 $=$ 预测下降 $×$ 价值 $-$ 成本 $=$ −3.16 美元。
3. 策略智能体只考虑预测效应为正、净价值为正的客户。
4. 直接问（`python -m scripts.ask_agent "Should we send an offer to customer 42?"`），智能体走客户查询路径，查到分数，检索优惠规则，回答“不要联系”。

## 局限和下一步

- **一切建立在模拟器上。**30 次模拟的区间只覆盖这个模拟器内部的噪声，不覆盖“模拟器像不像真实业务”这个疑问。真实数据上的结果更弱，也更参差。
- **个人效应估得不准。**分数用来排序，不要当成对每个客户的精确承诺。
- **净价值很脆弱。**用 2.5 万行训练时，净价值策略平均亏钱；用 5 万行训练时，一批客户赚了 +1,638 美元。更大的试验、更便宜的优惠或更精准的人群都会改变这笔账。
- **下一步**：双重稳健学习器（DR-learner）、按十分位校准 $\hatτ$、预算节奏控制，以及对增量策略本身做一次留出 A/B 试验（这是在真实客户上确认收益的唯一办法）。

## 自测题

1. 为什么按流失风险排序会把优惠发给铁定流失的人？*答：不发优惠时风险高，并不说明优惠能改变结果；铁定流失的人风险最高、效应为零。*
2. 为什么主结论用 Lin 估计而不是均值差？*答：它是事先定好的；事后挑看起来更好的那个就是挑结果。*
3. 真实数据上能算 Qini 吗？PEHE 呢？*答：Qini 能，它只用观测结果；PEHE 不能，它需要真实效应。*
4. 为什么 DR 损失和 PEHE 给模型的排序一样？*答：它的期望是 PEHE$^2$ 加一个所有模型共有的常数。*
5. 观测读数的 bootstrap 区间漏掉了什么？*答：训练噪声和模型选择，因为模型是固定的。*
6. 为什么批准之后才记录联系？*答：这样被驳回的名单不会让客户进入冷却期。*

\appendix

## 术语表

| ATE | 平均处理效应：所有客户效应的平均。 |
| --- | --- |
| CATE、增量、$τ(x)$ | 条件平均处理效应：特征为 $x$ 的客户的效应。 |
| SRM | 样本比例失衡：两组人数和计划不符。 |
| SMD | 标准化均值差：某个特征在两组间的差距。 |
| 倾向得分 $e(x)$ | 给定特征时收到优惠的概率。 |
| IPW / AIPW | （增强）逆概率加权，AIPW 是双重稳健的。 |
| PEHE | 估计效应的均方根误差。 |
| Qini | 排序指标：投放前 $k$ 个人比随机多出的结果数。 |
| 策略价值 | 一条投放规则多留住的人数。 |
| 净价值 | $\hatτ ×$ 价值 $-$ 成本。 |
| pp | 百分点。 |

## 参考文献

- Athey, S., Tibshirani, J., Wager, S. (2019). Generalized random forests. *Annals of Statistics*.
- Athey, S., Imbens, G. (2016). Recursive partitioning for heterogeneous causal effects. *PNAS*.
- Künzel, S., Sekhon, J., Bickel, P., Yu, B. (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. *PNAS*.
- Lin, W. (2013). Agnostic notes on regression adjustments to experimental data. *Annals of Applied Statistics*.
- Radcliffe, N. (2007). Using control groups to target on predicted lift. *Direct Marketing Analytics Journal*.
- Kennedy, E. (2023). Towards optimal doubly robust estimation of heterogeneous causal effects. *Electronic Journal of Statistics*.
- Kohavi, R., Tang, D., Xu, Y. (2020). *Trustworthy Online Controlled Experiments*. Cambridge University Press（SRM）.
- Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R. (2018). A large scale benchmark for uplift modeling. *AdKDD*.
- Hillstrom, K. (2008). MineThatData E-Mail Analytics and Data Mining Challenge.
- Verhelst, T., et al.\ (2023). A churn prediction dataset from the telecom sector: a new benchmark for uplift modeling.

## 常用命令

```bash
python -m pipelines.run_pipeline                       # full run (about 7 minutes)
python -m pipelines.run_pipeline --steps analyze,gates # selected steps
python -m scripts.ask_agent "Plan this month's retention campaign." --trace
python -m scripts.run_real_benchmarks                  # needs data/external
python -m scripts.rollback_model --status
python -m pipelines.agent_eval
python docs/tools/build_manuals.py
```
