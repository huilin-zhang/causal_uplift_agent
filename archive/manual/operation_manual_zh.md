# Causal Uplift Agent — 操作手册

> **代码已归档（2026 年 11 月 25 日）。** 本文介绍的投放智能体图（路由、SQL、RAG、规划、护栏、对话和记忆节点，标准用例评估，以及 `/agents`、`/agent/run`、`/campaigns/*` 接口）已移到 `archive/agents_archive/`。相关命令（`python -m scripts.ask_agent`、`python -m pipelines.agent_eval` 和流水线的 `agent` 步骤）不再可用。`app/agents` 文件夹现在存放原来 `app/rounds` 的轮次系统，见 README。

*客户留存增量建模与智能体 · 版本 0.1 · 2026*

## 关于本手册

本手册的目标是让项目在你的电脑上跑起来，并告诉你去哪里看结果。方法原理不在这里讲，见《代码讲解手册》。第一次请按顺序操作。第一次完整运行不需要云账号、API Key、Docker 或大模型。

## 运行后会得到什么

| 产出 | 位置 |
| --- | --- |
| 模拟 A/B 试验、当前用户、打分、优惠、记忆 | `artifacts/uplift.db`（SQLite） |
| 实验检查（SRM、平衡、平均效应） | `artifacts/reports/experiment.json` |
| 30 次模拟的全部模型基准 | `artifacts/reports/benchmark.json` |
| 主结论数字（唯一放进 git 的报告） | `artifacts/reports/benchmark_summary.json` |
| 质量闸门结果 | `artifacts/reports/gates.json` |
| 本月投放的智能体简报 | `artifacts/reports/agent_report.json` |
| 训练好的模型 | `artifacts/models/uplift_scorer.joblib` 以及 MLflow |
| MLflow 运行记录和模型注册表 | `artifacts/mlflow.db`、`artifacts/mlartifacts/` |
| API | <http://localhost:8000>（交互文档在 </docs>） |
| 看板 | <http://localhost:8501> |

## 需要准备什么

- Python 3.11（3.12 也可以）。用 `python --version` 检查。
- Git。
- 约 2 GB 磁盘空间装依赖包；如果下载公开数据集，再加 1 GB。
- 可选：Docker Desktop（第 [Docker](#docker) 节）、Anthropic API Key（第 [可选：大模型撰写简报](#) 节）、带 XeLaTeX 和 `ctex` 的 TeX Live（用于重新编译本手册）。

笔记本 CPU 就够。完整流水线约 7 分钟，精简运行约 1 分钟。

## 获取代码

```bash
git clone https://github.com/huilin-zhang/causal_uplift_agent.git
cd causal_uplift_agent
```

在编辑器里打开整个文件夹（VS Code：File → Open Folder），不要只打开单个文件。

## 创建虚拟环境

虚拟环境让本项目的依赖和其他项目互不影响。

Windows PowerShell：

```bash
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS 或 Linux：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

命令行提示符前面出现 `(.venv)` 就说明激活成功。

> **系统盘空间小？**
> 虚拟环境和 pip 的下载缓存可以放在任何盘。把环境建到别处（例如 `python -m venv D:\venvs\uplift`），安装前把 `PIP_CACHE_DIR` 设成同一个盘上的文件夹。

## 安装依赖

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install --no-deps -e .
```

`requirements.txt` 固定了产出本手册结果时的确切版本。第二条命令把项目本身装进环境，这样在项目目录下 `python -m ...` 才能找到模块。

## 可选：公开数据集

主要结果用模拟数据，不需要额外文件。三个公开数据集用来展示智能体如何针对不同类型的数据选方法。它们体积大、各有许可证，所以不放在仓库里。请放到：

- **Orange 电信流失增量数据**（Verhelst 等，2023）。下载：<https://www.dropbox.com/s/27kyinnh9jcjdcg/churn_uplift_anonymized.csv?dl=0><br> 来源页面：<https://github.com/TheoVerhelst/Churn-Uplift-Dataset-Paper><br> 放到 `data/external/orange/churn_uplift_anonymized.csv`。
- **Hillstrom 邮件试验**（2008）。下载：<http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv><br> 来源页面：<https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html><br> 放到 `data/external/hillstrom/`（任意 .csv 文件名）。
- **Criteo 增量数据 v2.1**（压缩后 311 MB，CC BY-NC-SA 4.0）。下载：<https://ailab.criteo.com/criteo-uplift-prediction-dataset/><br> 放在任意位置，然后抽样（见下）。

Criteo 文件有 1400 万行。抽一次 0.5% 的样本（约 7 万行，1.5 MB）：

```bash
python -m scripts.sample_criteo --source path/to/criteo-uplift-v2.1.csv.gz --rate 0.005
```

想把数据放在别处，把 `UPLIFT_DATA_DIR` 设成那个文件夹。

## 运行流水线

```bash
python -m pipelines.run_pipeline
```

每一步输出一行：

```text
[generate] done in 4.7s success
[validate] done in 0.2s success
[analyze] done in 2.1s True
draw 1/30 done in 13.5s
...
[benchmark] done in 330.5s
[train] done in 12.7s success
[gates] done in 0.0s passed
[register] done in 8.1s
[score] done in 1.2s success
[agent] done in 2.1s
```

想快一点，就减少模拟次数和树的数量。PowerShell：

```bash
$env:UPLIFT_DRAWS="3"; $env:UPLIFT_TREES="100"; $env:UPLIFT_BOOTSTRAP="200"
python -m pipelines.run_pipeline
```

macOS 或 Linux：

```bash
UPLIFT_DRAWS=3 UPLIFT_TREES=100 UPLIFT_BOOTSTRAP=200 python -m pipelines.run_pipeline
```

只跑部分步骤：`python -m pipelines.run_pipeline --steps analyze,gates`。

> **如果流水线停在 analyze**
> A/B 试验没通过 SRM 或平衡检查时，analyze 步骤会让后面全部停下。这是故意的：分组有问题的试验不报告效应。

## 查看结果

打开 `artifacts/reports/benchmark_summary.json`。默认设置（随机种子 0）下应看到下面的值（编译手册时从最近一次运行读取）：

| 字段 | 值 |
| --- | --- |
| `experiment.srm_p` | 0.567（通过） |
| `experiment.max_abs_smd` | 0.022（通过） |
| `experiment.ate_lin_pp` | 0.58 pp，区间 0.05 到 1.11（5% 水平下显著） |
| `benchmark.headline.median_relative_gain` | 19.1%，区间 9.2% 到 33.0% |
| `benchmark.headline.share_of_draws_uplift_wins` | 30 次中 26 次 |
| `gates.passed` | true |

换操作系统或库版本时，最后一位数字可能略有不同。每个数字的含义见《代码讲解手册》“结果一览”一节。

公开数据集：

```bash
python -m scripts.run_real_benchmarks
```

它会对每个数据集打印选择器选了哪些方法、为什么，以及每个方法在留出集上的 Qini 和 95% 区间，并写入 `artifacts/reports/real_benchmarks.json`。

## 向智能体提问

```bash
python -m scripts.ask_agent "Plan this month's retention campaign." --budget 500 --trace
python -m scripts.ask_agent "Is the A/B test valid? Check SRM and balance."
python -m scripts.ask_agent "Should we send an offer to customer 42?"
python -m scripts.ask_agent "Explain what the Qini coefficient measures."
```

`--trace` 会打印跑了哪些子智能体。投放类请求最后会给出一个活动编号，等待人工审批（见下一节）。

## 启动 API

```bash
uvicorn app.api.main:app --reload
```

打开 <http://localhost:8000/docs>，每个接口都能在这个页面上直接试。

| 接口 | 用途 |
| --- | --- |
| `GET /health` | 状态、已加载的模型版本、数据表 |
| `GET /model` | 模型方法、指标、哪个 MLflow 版本持有 `champion` 和 `previous_champion` |
| `POST /model/reload` | 重新加载当前冠军模型（回滚之后用） |
| `GET /experiment`、`GET /benchmark` | 保存的报告 |
| `POST /uplift/score` | 给新用户打分，返回效应、风险、净价值、模型版本 |
| `POST /policy/recommend` | 不经过智能体的净价值排序 |
| `POST /agent/run` | 完整智能体：输入问题，输出简报、审核结果和活动编号 |
| `POST /campaigns/{id}/decision` | 人工批准或驳回；批准后记录联系 |

在 PowerShell 里走一遍完整流程：

```bash
$r = Invoke-RestMethod -Method Post -Uri http://localhost:8000/agent/run `
     -ContentType "application/json" -Body '{"question":"Plan this month''s retention campaign.","budget":500}'
$r.narrative
Invoke-RestMethod -Method Post -Uri "http://localhost:8000/campaigns/$($r.campaign_id)/decision" `
     -ContentType "application/json" -Body '{"reviewer":"me","approve":true}'
```

批准后这些客户进入 30 天冷却期。再发同样的请求，他们不会出现在名单里。

## 启动看板

在第二个终端里（同样先激活环境）：

```bash
streamlit run app/ui/streamlit_app.py
```

打开 <http://localhost:8501>。四个标签页：Experiment、Benchmark、Targeting（预算滑块）、Agent。

## 质量检查

```bash
ruff check .                  # lint
pytest -q                     # 70 tests, about 1 minute (tests/ is kept locally)
python -m pipelines.agent_eval  # 9 golden cases, must be 9/9
```

智能体评测在数据库副本上运行，不会改动你的优惠、联系记录和记忆，结果写入 `artifacts/reports/agent_eval.json`。

## MLflow：运行记录、版本、回滚

每次流水线运行都会记录。浏览方式：

```bash
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db --port 5000
```

打开 <http://localhost:5000>。在 Models 下，`uplift_scorer` 列出各个版本以及 `champion`、`previous_champion` 两个别名。新版本只有在全部质量闸门通过时才拿到 `champion`。

回滚到上一个冠军：

```bash
python -m scripts.rollback_model --status   # who holds which alias
python -m scripts.rollback_model            # swap champion and previous_champion
```

然后调用 `POST /model/reload` 或重启 API。查看 `GET /health`：`model_version` 显示新的冠军。

## Docker

一个镜像运行所有部分。

```bash
docker compose build
docker compose run --rm pipeline       # first time: builds data, model, reports
docker compose up api ui mlflow        # serve
```

API 在 8000 端口，看板在 8501，MLflow 在 5000。`artifacts` 文件夹和本机共享，容器重启后结果还在。

## Airflow（可选）

`archive/retention_workflow/uplift_pipeline.py` 定义了每周运行的 DAG `uplift_retention_weekly`（每周一 UTC 06:00）。需要 Airflow 3，并且本项目装在同一个环境里：

```bash
pip install "apache-airflow>=3.0"
export AIRFLOW__CORE__DAGS_FOLDER=$PWD/infra/airflow/dags
airflow standalone
```

打开 <http://localhost:8080>，打开这个 DAG 并手动触发一次。每个任务对应流水线的一步；SRM 或平衡检查失败时，DAG 停在 `analyze`。

## GitHub Actions 持续集成

`.github/workflows/ci.yml` 在每次推送到 `main` 和每个 Pull Request 时运行：安装、代码检查、测试（仓库里没有 `tests/` 时跳过）、精简流水线、任何闸门失败即中止、智能体评测、回滚演练。报告作为构建产物上传。

## 可选：大模型撰写简报

默认情况下智能体用固定模板。想让 Claude 改写简报：

```bash
pip install anthropic
$env:ANTHROPIC_API_KEY="sk-ant-..."      # macOS/Linux: export ANTHROPIC_API_KEY=...
$env:AGENT_PROVIDER="anthropic"
python -m scripts.ask_agent "Plan this month's retention campaign."
```

模型只改写文字。如果它加了模板里没有的数字，或者调用失败，就改用模板文字。`LLM_MODEL` 可以换模型（默认 `claude-opus-5-5`）。

## 重新编译手册

```bash
python docs/tools/build_manuals.py          # extract code snippets and compile all four PDFs
python docs/tools/build_manuals.py --check  # only check that every snippet still exists
```

需要 XeLaTeX 和 `ctex` 宏包（TeX Live 或 MiKTeX）。编译在临时文件夹里进行，云同步客户端不会干扰。

## 常见问题

| 问题 | 解决办法 |
| --- | --- |
| `No module named app` | 在项目目录下运行命令，并执行 `pip install --no-deps -e .` |
| Linux 上 LightGBM 加载失败 | 安装 OpenMP 运行库：`sudo apt-get install libgomp1` |
| 看板显示 ``No pipeline results yet'' | 先运行流水线（第 [运行流水线](#) 节） |
| `/health` 显示 `model_loaded: false` | 还没有模型，或者 MLflow 连不上且没有本地文件；运行流水线 |
| 8000 或 8501 端口被占用 | `uvicorn ... --port 8001` 或 `streamlit run ... --server.port 8502` |
| 流水线太慢 | 用第 [运行流水线](#) 节的快速设置 |
| 智能体给出 0 个优惠 | 没有客户的预测净价值为正；这是正确结果，不是错误 |
| `run_real_benchmarks` 提示没有数据集 | 把文件放进 `data/external`（第 [可选：公开数据集](#) 节） |

## 命令速查

```bash
pip install -r requirements.txt && pip install --no-deps -e .
python -m pipelines.run_pipeline
python -m scripts.ask_agent "Plan this month's retention campaign." --trace
uvicorn app.api.main:app --reload
streamlit run app/ui/streamlit_app.py
ruff check . && pytest -q && python -m pipelines.agent_eval
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db --port 5000
python -m scripts.rollback_model
python -m scripts.run_real_benchmarks
docker compose run --rm pipeline && docker compose up api ui mlflow
python docs/tools/build_manuals.py
```
