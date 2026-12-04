"""Explain · scope: the question's language, intents, experiment, run and plan version.

Every Explain entry point (CLI `ask`, POST /rounds/explain, the web app's Explainer) passes the raw scope it
has (an experiment, a run, and whether the user chose them) to `resolve`, so all three answer the same
question about the same run.

Precedence: a run or experiment named in the question, then the request (CLI flags, API body), then the run
the user chose in the app, then the default. A run question with no experiment or run uses the newest run of
`explain.default_experiment` (coupon_30d_retention). An experiment with no run, named in a run question, gets a
plain statement of which experiments have runs. The resolved IDs stay fixed for the whole answer.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from app.agents.catalog import PLAN_DIR, registry
from app.agents.record import IDENTIFIER, active_release, list_releases, release_folder, verify

# Experiments the lab knows by name. Only registered experiments (plan/plan.yaml) can have runs.
NAMES = {
    "coupon_30d_retention": ("the coupon experiment", "发券实验",
                             r"coupon|优惠券|发券"),
    "nsw_job_training": ("the job training experiment", "职业培训实验",
                         r"job[ -]training|\bnsw\b|职业培训|就业培训"),
    "auto_loan_rate_discount": ("the auto loan experiment", "车贷实验",
                                r"auto[ -]?loan|car loan|车贷|汽车贷款"),
}

INTENT_RULES = {
    "release": r"releas|promot|qualif|\bship|launch|\bgate|roll ?out|go live|发布|上线|放量|晋级|准入|门槛",
    "result": r"improv|\blift|effect|result|outcome|how much|increase|decrease|show(ed|n)?\b|perform|"
              r"revenue|profit|conversion|结果|提升|效果|多少|增加|下降|表现|收入|营收|利润",
    "monitor": r"monitor|alert|drift|\bpsi\b|overlap|监控|告警|漂移|重叠",
    # Only comparisons across runs: "compare the arms" or "orders move earlier" are not history questions.
    "history": r"(earlier|previous|past|other|prior) (runs?|rounds?)|history|trend|last (rounds|runs)|between runs|"
               r"lessons?|历史|之前的?(轮|几轮)|上一轮|以往|往期|经验",
    "plan": r"\bplan\b|design|\barms?\b|control group|treatment group|denominator|hypothes|sample size|"
            r"方案|计划|设计|分母|处理组|对照组|假设|样本量",
    "decision": r"decision|decide|\bhold\b|advance|revert|决策|决定",
    "model": r"estimator|model selection|which model|selected model|选.*模型|模型选择",
}
TERM = re.compile(r"^\s*(what is|what are|what does|define|meaning of|explain the (term|concept))\b|"
                  r"^\s*how (does|do) (the |a |an )?[\w-]+( [\w-]+)? work\b|"
                  r"什么是|是什么|做什么|含义|定义|什么意思|怎么工作|如何工作|原理", re.IGNORECASE)
RUN_WORDS = re.compile(r"\brun\b|\bround\b|this (run|round|test)|online test|policy test|这轮|本轮|这一轮|轮次|"
                       r"线上测试|策略测试", re.IGNORECASE)
ACTIVE = re.compile(r"active|serving|live|current(ly)? (release|version|policy)|生效|当前版本|线上版本",
                    re.IGNORECASE)
OBSERVED = re.compile(r"real (customers|users)|observed|actual customers|in production|真实|实测|真实用户",
                      re.IGNORECASE)
RUN_ID = re.compile(r"\b(run[-_]?\d{3,}|run-\d{8}T\d{6}Z)\b", re.IGNORECASE)
RUN_INTENTS = {"release", "result", "monitor", "history", "decision", "model", "report"}
STAGE_WORDS = {
    "ETL": r"\betl\b", "Treatment": r"treatment assignment|randomi[sz]", "Data diagnose": r"diagnos|balance|srm",
    "Estimate": r"estimat", "Evaluate": r"evaluat|qini|auuc|calibrat", "Policy": r"\bpolicy\b(?! test)",
    "Budget optimize": r"budget", "Online test": r"online test|policy test|线上测试", "Monitor": r"monitor|监控",
    "Record": r"\brecord\b",
}


def language(text: str) -> str:
    """zh when there are at least two Chinese characters per English word, otherwise en.

    "Qini 是什么？" is Chinese (3 characters, 1 word); "What is 满减券?" is English (3 characters, 2 words).
    """
    cjk = len(re.findall(r"[㐀-鿿]", text))
    words = len(re.findall(r"[A-Za-z]+", text))
    return "zh" if cjk and cjk >= 2 * words else "en"


def intents(question: str) -> list[str]:
    found = [name for name, rule in INTENT_RULES.items() if re.search(rule, question, re.IGNORECASE)]
    if re.search(r"\breport\b|报告|stage|阶段", question, re.IGNORECASE):
        found.append("report")
    if TERM.search(question) and not RUN_WORDS.search(question) and set(found) <= {"plan"}:
        # "What is Qini?" asks for a term; "What is the coupon experiment plan?" asks for a plan;
        # "车贷实验的结果是什么？" asks for a result, so it is not a term question.
        return ["plan"] if "plan" in found else ["term"]
    if not found:
        return ["general"]
    if "decision" in found and "release" not in found and re.search(r"why|为什么|为何", question, re.IGNORECASE):
        found.append("release")
    return list(dict.fromkeys(found))


def stage_named(question: str) -> str | None:
    for stage, rule in STAGE_WORDS.items():
        if re.search(rule, question, re.IGNORECASE):
            return stage
    return None


@dataclass
class Scope:
    language: str
    intents: list[str]
    experiment: str | None = None
    release: str | None = None
    plan_id: str | None = None
    source: str = "none"              # question, request, ui, default or none
    needs_run: bool = False
    active: bool = False              # the question asks for the release that is serving now
    observed_requested: bool = False  # the question asks about real (observed) customers
    stage: str | None = None
    runs_available: dict[str, str] = field(default_factory=dict)  # experiment -> newest run
    outcome: str = "ok"               # ok, unavailable, clarify, error
    message: str = ""                 # the user-facing text when outcome is not ok
    options: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def display_name(experiment: str, lang: str, root: Path | None = None) -> str:
    if experiment in NAMES:
        return NAMES[experiment][1 if lang == "zh" else 0]
    specs = registry(root) if root else {}
    return specs[experiment].name if experiment in specs else experiment


def _mentioned_experiments(question: str, known: list[str]) -> list[str]:
    found = [key for key in known if key in question]
    found += [key for key, (_, _, rule) in NAMES.items() if re.search(rule, question, re.IGNORECASE)]
    return list(dict.fromkeys(found))


def _plan_ids(root: Path, experiment: str) -> list[str]:
    folder = root / experiment / PLAN_DIR
    return sorted(p.stem for p in folder.glob("*.md") if p.stem != "plan") if folder.is_dir() else []


def _registered_plan(root: Path, experiment: str) -> str | None:
    from app.agents.catalog import plan_name

    specs = registry(root)
    if experiment not in specs:
        return None
    name = plan_name(specs[experiment])
    return name if name in _plan_ids(root, experiment) else None


def _valid(root: Path, experiment: str, release: str) -> bool:
    try:
        verify(release_folder(root, experiment, release), ("round.json",))
        return True
    except (ValueError, OSError, KeyError):
        return False


def resolve(root: Path, question: str, *, experiment: str | None = None, release: str | None = None,
            source: str | None = None, default_experiment: str = "coupon_30d_retention") -> Scope:
    """Resolve the scope of one question. `source` says where experiment/release came from: request or ui."""
    lang = language(question)
    scope = Scope(language=lang, intents=intents(question), active=bool(ACTIVE.search(question)),
                  observed_requested=bool(OBSERVED.search(question)), stage=stage_named(question))
    specs = registry(root)
    for key in specs:
        try:
            newest = list_releases(root, key)
        except ValueError:
            continue
        if newest:
            scope.runs_available[key] = newest[0].name
    chosen_run = bool(release) or source == "ui"
    scope.needs_run = (bool(set(scope.intents) & RUN_INTENTS) or bool(RUN_ID.search(question)) or scope.active
                       or (scope.intents == ["general"] and chosen_run))

    # Experiment: named in the question, then the request or app selection, then the default.
    named_plans = [(exp, pid) for exp in specs for pid in _plan_ids(root, exp) if pid in question]
    named = _mentioned_experiments(question, list(specs))
    named += [exp for exp, _ in named_plans if exp not in named]
    if experiment is not None and not IDENTIFIER.fullmatch(experiment):
        raise ValueError("Invalid experiment or release identifier.")
    if release is not None and not IDENTIFIER.fullmatch(release):
        raise ValueError("Invalid experiment or release identifier.")
    if len(named) > 1 and experiment not in named:
        scope.outcome, scope.options = "clarify", named
        scope.message = _text(lang, "clarify_experiment", options=", ".join(f"`{n}`" for n in named))
        return scope
    if named and named[0] != experiment:
        scope.experiment, scope.source = named[0], "question"
        release = None  # a run chosen for another experiment does not carry over
    elif experiment:
        scope.experiment, scope.source = experiment, source or "request"
    if named_plans:
        scope.plan_id = next(pid for exp, pid in named_plans if exp == (scope.experiment or exp))

    # Run: named in the question, then the request or app selection, then the newest run.
    mentioned = RUN_ID.search(question)
    if mentioned:
        wanted = mentioned.group(1)
        owners = [key for key in specs if (root / key / "results" / wanted / "manifest.json").is_file()]
        if scope.experiment and scope.experiment in owners:
            owners = [scope.experiment]
        if len(owners) > 1:
            scope.outcome, scope.options = "clarify", owners
            scope.message = _text(lang, "clarify_run", run=wanted, options=", ".join(f"`{o}`" for o in owners))
            return scope
        if not owners:
            scope.outcome = "unavailable"
            scope.message = _text(lang, "no_such_run", run=wanted) + " " + _available(lang, scope, root)
            return scope
        scope.experiment, scope.release, scope.source = owners[0], wanted, "question"
    elif release:
        if not scope.experiment:
            owners = [key for key in specs if (root / key / "results" / release / "manifest.json").is_file()]
            if len(owners) != 1:
                scope.outcome = "clarify" if owners else "unavailable"
                scope.options = owners
                scope.message = (_text(lang, "clarify_run", run=release, options=", ".join(f"`{o}`" for o in owners))
                                 if owners else _text(lang, "no_such_run", run=release))
                return scope
            scope.experiment = owners[0]
        scope.release, scope.source = release, source or "request"

    if not scope.experiment and (scope.needs_run or "plan" in scope.intents):
        scope.experiment, scope.source = default_experiment, "default"
    if scope.experiment and "plan" in scope.intents and not scope.plan_id:
        scope.plan_id = _registered_plan(root, scope.experiment)
    if not scope.needs_run or scope.release:
        if scope.release and not _valid(root, scope.experiment, scope.release):
            scope.outcome = "error"
            scope.message = _text(lang, "invalid_run", run=scope.release)
        return scope

    # The question needs a run and none was named: the active release or the newest run.
    if scope.experiment not in specs:
        scope.outcome = "unavailable"
        scope.message = _text(lang, "no_runs", name=display_name(scope.experiment, lang, root)) + " " + \
            _available(lang, scope, root)
        return scope
    if scope.active:
        active = active_release(root, scope.experiment)
        if active is None:
            scope.outcome = "unavailable"
            scope.message = _text(lang, "no_active", name=display_name(scope.experiment, lang, root))
            return scope
        scope.release = active
    else:
        newest = scope.runs_available.get(scope.experiment)
        if newest is None:
            scope.outcome = "unavailable"
            scope.message = _text(lang, "no_runs", name=display_name(scope.experiment, lang, root)) + " " + \
                _available(lang, scope, root)
            return scope
        scope.release = newest
    if not _valid(root, scope.experiment, scope.release):
        scope.outcome = "unavailable"  # never answer from an older run in place of the newest one
        scope.message = _text(lang, "newest_invalid", run=scope.release,
                              name=display_name(scope.experiment, lang, root))
    return scope


def _available(lang: str, scope: Scope, root: Path) -> str:
    if not scope.runs_available:
        return _text(lang, "no_runs_anywhere")
    names = ", ".join(display_name(key, lang, root) for key in scope.runs_available)
    return _text(lang, "runs_available", names=names)


def opening(scope: Scope, root: Path) -> str:
    """One or two sentences on which run answers the question, in the question's language."""
    if not scope.release or not scope.experiment:
        return ""
    lang, name = scope.language, display_name(scope.experiment, scope.language, root)
    if scope.source == "default":
        if list(scope.runs_available) == [scope.experiment]:
            return _text(lang, "only_one", name=name, run=scope.release)
        return _text(lang, "default_run", name=name, run=scope.release)
    if scope.active:
        return _text(lang, "active_run", name=name, run=scope.release)
    return _text(lang, "named_run", name=name, run=scope.release)


TEXT = {
    "en": {
        "only_one": "The lab currently has run results for {name} only. This answer uses its latest run (`{run}`).",
        "default_run": "I'm using the latest run of {name} (`{run}`) for this answer.",
        "named_run": "This answer is about {name}, run `{run}`.",
        "active_run": "This answer is about the active release of {name}, run `{run}`.",
        "no_runs": "The lab has no recorded run for {name} yet.",
        "no_runs_anywhere": "No experiment has a recorded run yet.",
        "runs_available": "Run results are currently available for {names}.",
        "no_active": "No release of {name} is active yet, so there is no serving version to describe.",
        "no_such_run": "No registered experiment has a run named `{run}`.",
        "newest_invalid": "The newest run of {name} (`{run}`) failed its integrity check, so I cannot use it. "
                          "I will not answer from an older run in its place.",
        "invalid_run": "Run `{run}` failed its integrity check.",
        "clarify_experiment": "Which experiment do you mean: {options}?",
        "clarify_run": "Run `{run}` exists in more than one experiment: {options}. Which one do you mean?",
    },
    "zh": {
        "only_one": "目前 lab 只有{name}有运行结果。本回答使用其最新一轮（`{run}`）。",
        "default_run": "本回答使用{name}的最新一轮（`{run}`）。",
        "named_run": "本回答针对{name}的 `{run}` 轮。",
        "active_run": "本回答针对{name}当前生效的版本，即 `{run}` 轮。",
        "no_runs": "{name}在 lab 中还没有运行记录。",
        "no_runs_anywhere": "目前还没有任何实验有运行记录。",
        "runs_available": "目前有运行结果的是：{names}。",
        "no_active": "{name}目前没有生效的版本。",
        "no_such_run": "已注册的实验中没有名为 `{run}` 的轮次。",
        "newest_invalid": "{name}的最新一轮（`{run}`）未通过完整性校验，无法使用。我不会用更早的轮次代替它作答。",
        "invalid_run": "`{run}` 轮未通过完整性校验。",
        "clarify_experiment": "你指的是哪个实验：{options}？",
        "clarify_run": "多个实验都有 `{run}` 轮：{options}。你指的是哪一个？",
    },
}


def _text(lang: str, key: str, **values: str) -> str:
    return TEXT[lang][key].format(**values)
