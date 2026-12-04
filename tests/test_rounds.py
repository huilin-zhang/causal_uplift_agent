"""Regression coverage for the new experiment path and advisory boundary."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.agents.budget_optimize import allocate
from app.agents.diagnose import audit
from app.agents.etl import snapshot_report
from app.agents.explain import explain
from app.agents.explain_memory import history, lessons, remember
from app.agents.ml_workflow import adapter_for, registry, run_round
from app.agents.record import (
    active_release,
    change_release,
    data_folder,
    digest,
    read_json,
    release_folder,
    verify,
    write_json,
)
from app.agents.report import markdown
from app.agents.treatment_assignment import randomize
from app.api.main import app
from app.core.config import ROOT, reset_settings
from experiments.coupon_30d_retention.data.simulator import average_spend, discounts, threshold

EXPERIMENT = "coupon_30d_retention"
DATE = pd.Timestamp("2026-09-25T12:00:00Z")


@pytest.fixture(scope="module")
def spec():
    config = registry()[EXPERIMENT]
    return config.model_copy(update={"first_users": 12_000, "bootstrap_reps": 100, "seed_runs": 2,
                                    "online": config.online.model_copy(update={"users": 12_000})})


def experiments_copy(root: Path) -> Path:
    """A throw-away experiments folder holding only this experiment's plan/plan.yaml (no data or results)."""
    (root / EXPERIMENT / "plan").mkdir(parents=True)
    plan = ROOT / "experiments" / EXPERIMENT / "plan" / "plan.yaml"
    (root / EXPERIMENT / "plan" / "plan.yaml").write_bytes(plan.read_bytes())
    return root


@pytest.fixture(scope="module")
def release(tmp_path_factory, spec):
    root = experiments_copy(tmp_path_factory.mktemp("round_release") / "experiments")
    return run_round(spec, adapter_for(spec), root, "test-001", DATE)


def test_order_history_keeps_the_snapshot_counts(spec):
    """The back-filled log rebuilds the snapshot's order counts and recency exactly, and no order predates signup."""
    from app.agents.estimate_baseline import features_at, label_start

    simulator = adapter_for(spec)
    snapshot = simulator.snapshot("first", 3_000, spec.seed, DATE)
    start = label_start(spec, DATE)
    history = simulator.history(snapshot, spec.seed, DATE, (start,))
    rebuilt = features_at(history, DATE).set_index("user_id")
    expected = snapshot.set_index("user_id").loc[rebuilt.index]
    for column in ("orders_7d", "orders_28d", "orders_90d", "lifetime_orders", "order_recency_days",
                   "active_days_7d", "member"):
        assert (rebuilt[column] == expected[column]).all(), column
    assert (rebuilt["account_days"] >= expected["account_days"]).all()
    orders = history["orders"].merge(history["users"], on="user_id")
    assert orders["order_completed_time"].gt(orders["signup_time"]).all()
    assert orders["order_completed_time"].lt(DATE).all() and not orders["order_id"].duplicated().any()
    early = features_at(history, start)
    assert not early.loc[~early["registered"], ["lifetime_orders", "active_days_7d", "member"]].any().any()
    # Its own random stream: drawing the history does not change the snapshot.
    assert simulator.snapshot("first", 3_000, spec.seed, DATE).equals(snapshot)


def test_coupon_terms_follow_registered_plan():
    thresholds = threshold(np.array([99, 22, 30, 12]), np.array([0, 1, 2, 1]))
    assert thresholds.tolist() == [25, 25, 30, 15]
    # The discount is 5%, 15% or 25% of the average spend per order, rounded half-up to the cent;
    # $25 is the average spend of a customer with no order history.
    spend = average_spend(pd.DataFrame({"orders_90d": [0, 1, 2], "subtotal_mean_90d": [0, 22.0, 30.1]}))
    assert spend.tolist() == [25, 22, 30.1]
    assert discounts(spend).tolist() == [[0, 1.25, 3.75, 6.25], [0, 1.1, 3.3, 5.5], [0, 1.51, 4.52, 7.53]]


def test_order_log_matches_the_outcome_tables(spec):
    adapter = adapter_for(spec)
    frame = adapter.snapshot("first", 3_000, spec.seed, DATE)
    assigned = randomize(frame, {a: 0.25 for a in range(4)}, spec.seed + 2, DATE)
    assigned["action"] = assigned["group"]
    trial = adapter.observe(frame, assigned, spec.seed + 3)
    orders, outcomes = trial.tables["orders"], trial.outcomes.set_index("user_id")
    completed = orders[orders["is_qualifying_order"]]
    campaign = completed[completed["in_campaign"]].groupby("user_id").size()
    assert campaign.reindex(outcomes.index, fill_value=0).tolist() == outcomes["orders"].tolist()
    in_28_days = completed["order_placed_time"] < DATE + pd.Timedelta(days=28)
    assert (completed[in_28_days].groupby("user_id").size().reindex(outcomes.index, fill_value=0).tolist()
            == outcomes["orders_in_28_days"].tolist())
    # The plan's primary_column and long_column become the pipeline's outcome and long_outcome.
    assert outcomes["outcome"].tolist() == outcomes[spec.primary_column].tolist()
    assert outcomes["long_outcome"].tolist() == outcomes[spec.long_column].tolist()
    assert np.isclose(orders["platform_funded_coupon_cost"].sum(), trial.deliveries["cost"].sum())
    assert orders["order_id"].is_unique and set(trial.tables["support_tickets"]["user_id"]) <= set(outcomes.index)
    # Order details are descriptive: item lines add up to the subtotal, and canceled orders never reach a courier.
    items = trial.tables["order_items"]
    assert items.groupby("order_id")["item_price_usd"].sum().round(2).equals(
        orders.set_index("order_id")["order_subtotal_usd"].round(2).rename("item_price_usd").sort_index())
    assert items.groupby("order_id").size().reindex(orders["order_id"]).tolist() == orders["item_count"].tolist()
    assert (orders["fulfillment_type"] == "delivery").all()
    stages = orders.loc[orders["is_qualifying_order"], ["order_placed_time", "restaurant_accepted_time", "prep_started_time",
                                                         "food_ready_time", "courier_pickup_time", "order_completed_time"]]
    assert (stages.diff(axis=1).iloc[:, 1:] >= pd.Timedelta(0)).all().all()
    canceled = orders[~orders["is_qualifying_order"]]
    assert canceled["courier_id"].isna().all() and canceled["prep_started_time"].isna().all()
    assert (canceled[["delivery_fee_usd", "tip_usd"]] == 0).all().all()
    assert orders["restaurant_id"].notna().all() and orders["payment_method"].notna().all()
    assert orders["device_category"].notna().all()
    # Reorder rates are defined only for customers who ordered during the campaign.
    assert outcomes["reorder_30d"].isna().tolist() == outcomes["ordered"].eq(0).tolist()
    ordered = outcomes["ordered"].eq(1)
    assert (outcomes.loc[ordered, "reorder_30d"] >= outcomes.loc[ordered, "reorder_7d"]).all()
    assert (outcomes["order_and_reorder_30d"] == (outcomes["reorder_30d"] == 1)).all()


def test_retention_effect_follows_the_plan(spec):
    """No-coupon reorder rates match the planned levels, and the planted factors match plan section 5.2."""
    adapter, retention = adapter_for(spec), spec.simulated_retention_effect
    frame = adapter.snapshot("first", 60_000, spec.seed, DATE)
    assigned = randomize(frame, {0: 1.0}, spec.seed + 2, DATE)
    assigned["action"] = 0
    outcomes = adapter.observe(frame, assigned, spec.seed + 3).outcomes.merge(frame[["user_id", "lifecycle"]])
    observed = outcomes.groupby("lifecycle")["reorder_30d"].mean()
    for lifecycle, planned in retention.no_coupon_reorder_rate_30d.items():
        assert abs(observed[lifecycle] - planned) < 0.03, (lifecycle, observed[lifecycle], planned)
    # truth() is the expected primary outcome; with every user on no coupon its mean must match the observed rate.
    observed_joint, expected_joint = outcomes["outcome"].mean(), adapter.truth(frame)[:, 0].mean()
    assert abs(observed_joint - expected_joint) < 4 * np.sqrt(expected_joint * (1 - expected_joint) / len(frame))
    truth = adapter.retention_truth(frame)
    new = frame["lifecycle"].ne("active").to_numpy()
    delivery = spec.simulated_true_effect.delivery_probability
    gain = retention.carryover_lift + retention.new_customer_habit_lift
    np.testing.assert_allclose(truth[new, 2] / truth[new, 0], 1 + delivery * gain)
    np.testing.assert_allclose(truth[~new, 3] / truth[~new, 0], 1 + delivery * retention.coupon_25_multiplier * (
        retention.carryover_lift - retention.established_pull_forward))


def test_exact_and_greedy_respect_budget_and_one_action_per_user():
    net = np.array([[0, 1.0, 1.7], [0, 0.4, -0.2]])
    cost = np.array([[0, 0.5, 1.0], [0, 0.5, np.inf]])
    np.testing.assert_array_equal(allocate(net, cost, 1, 2), [1, 1])
    np.testing.assert_array_equal(allocate(net, cost, 1, 2, method="milp"), [2, 0])
    np.testing.assert_array_equal(allocate(net, cost, 0, 2), [0, 0])


def test_leakage_and_reassigned_users_stop_experiment(spec):
    adapter = adapter_for(spec)
    frame = adapter.snapshot("first", spec.first_users, spec.seed, DATE)
    polluted = frame.copy()
    polluted.loc[0, "available_time"] = DATE + pd.Timedelta(hours=1)
    assert snapshot_report(polluted, spec, DATE)["status"] == "investigate"
    shares = {a: 0.25 for a in range(4)}
    assigned = randomize(frame, shares, spec.seed + 2, DATE)
    pd.testing.assert_frame_equal(assigned, randomize(frame.iloc[::-1], shares, spec.seed + 2, DATE))
    assigned["action"] = assigned["group"]
    trial = adapter.observe(frame, assigned, spec.seed + 3)
    trial.assignments.loc[0, "action"] = (trial.assignments.loc[0, "action"] + 1) % 4
    report, _ = audit(frame, assigned, trial, shares, spec, DATE)
    assert report["status"] == "investigate"
    assert any("ledger differs" in message for message in report["problems"])


def test_round_has_independent_populations_and_pending_early_read(release):
    manifest = verify(release)
    record = read_json(release / "round.json")
    first = pd.read_parquet(data_folder(release) / "first_assignments.parquet")
    online = pd.read_parquet(data_folder(release) / "online_assignments.parquet")
    pd.testing.assert_series_equal(first["treatment_coupon"], first["group"], check_names=False)
    pd.testing.assert_series_equal(online["treatment_uplift"], online["group"], check_names=False)
    assert len(first) == len(online) == 12_000
    assert set(first.user_id).isdisjoint(online.user_id)
    assert set(first.group) == {-1, 0, 1, 2, 3}
    assert set(online.group) == {-2, -1, 0, 1}
    assert online.loc[online.group == -2, "exploration_action_probability"].gt(0).all()
    assert (online.loc[online.group == -1, "action"] == 0).all()
    assert record["online"]["early"]["decision"] == "wait"
    assert record["online"]["early"]["effects"]["long_outcome"] is None
    assert record["online"]["effects"]["long_outcome"] is not None
    assert record["stages"]["Online test"]["shadow_scoring_parity"]
    assert manifest["simulation"]
    # Decision-time logging fields of the two policy arms (plan section 4).
    policy = online[online.group.isin([0, 1])]
    assert {"model_version", "uplift_score_by_coupon", "uplift_rank", "allocation_reason"} <= set(online.columns)
    assert policy["model_version"].str.startswith(f"{release.name}/").all()
    assert policy["uplift_score_by_coupon"].map(len).eq(3).all()
    assert (policy["allocation_reason"] == "allocated").eq(policy["action"] > 0).all()
    assert online.loc[~online.group.isin([0, 1]), "allocation_reason"].isna().all()
    over_time = record["online"]["over_time"]
    assert [row["name"] for row in over_time["at_maturity"]][0] == "order_and_reorder_rate_30d"
    assert len(over_time["weekly"]) == 14 and over_time["weekly"][-1]["days"] == 6
    assert {"windows", "total", "deadweight", "basket"} <= set(record["online"]["cannibalization"])
    assert list(record["stages"])[-2:] == ["Monitor", "Record"]
    # The candidate arm runs stage 7's recommended policy, capped at its own share; the incumbent at the plan's 20%.
    caps = {"Candidate": record["candidate_policy"]["cap_share"], "Incumbent": 0.20}
    for arm, plan in record["online"]["resource_caps"].items():
        assert plan["reserved_cost"] <= plan["budget"]
        assert plan["coverage"] <= caps[arm] + 1e-9
    assert record["online"]["design"]["coverage_cap"] == record["candidate_policy"]["cap_share"]
    # The frozen candidate: stage 7's recommended strategy and model, named by both hashes everywhere it serves.
    budget = record["stages"]["Budget optimize"]
    candidate = record["candidate_policy"]
    assert candidate["strategy"] == budget["recommended"] and candidate["model"] == budget["chosen"][candidate["strategy"]]
    version = (f"{release.name}/{candidate['model']}@{manifest['artifacts']['model.joblib'][:12]}"
               f"+{manifest['artifacts']['candidate_policy.json'][:12]}")
    assert set(policy["model_version"]) == {version} == {record["online"]["model_version"]}
    weekly = record["monitoring"]["weekly"]  # the candidate serves the monitoring weeks only after "advance"
    assert weekly["model_version"] == (version if weekly["serving_policy"] == "Candidate" else "incumbent rule")
    assert manifest["policy_model"] == candidate["model"] and manifest["policy_reference"] == "candidate_policy.json"
    from app.agents.report_fmt import label

    gate = next(g for g in record["promotion_gates"] if g["gate"].startswith("2."))
    assert gate["evidence"] == "Not evaluated" or label(candidate["model"]) in gate["evidence"]


@pytest.mark.parametrize("provider,host,endpoint,key", [
    ("openrouter", "openrouter.ai", "/api/v1/chat/completions", "OPENROUTER_API_KEY"),
    ("gemini", "generativelanguage.googleapis.com", "/v1beta/openai/chat/completions", "GEMINI_API_KEY"),
    ("openai", "api.openai.com", "/v1/chat/completions", "OPENAI_API_KEY"),
    ("claude", "api.anthropic.com", "/v1/messages", "ANTHROPIC_API_KEY"),
    ("local", "127.0.0.1", "/v1/chat/completions", None),
])
def test_adapters_select_evidence_without_changing_it(release, monkeypatch, provider, host, endpoint, key):
    monkeypatch.setenv("UPLIFT_LLM_PROVIDER", provider)
    monkeypatch.setenv(f"UPLIFT_{provider.upper()}_MODEL", "unit-test")
    if key:
        monkeypatch.setenv(key, "test-key")
    monkeypatch.delenv("UPLIFT_LOCAL_BASE_URL", raising=False)

    def respond(request):
        assert request.url.host == host
        assert request.url.path == endpoint
        payload = json.loads(request.read())
        assert payload["model"] == "unit-test"
        assert "user_id" not in str(payload)
        if provider == "claude":
            assert request.headers["x-api-key"] == "test-key"
            return httpx.Response(200, json={"content": [{"type": "text", "text": '["decision"]'}]})
        if key:
            assert request.headers["Authorization"] == "Bearer test-key"
        return httpx.Response(200, json={"choices": [{"message": {"content": '["decision"]'}}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = explain(release.parent.parent.parent, "decision", folder=release, client=client)
    assert result["provider"] == provider
    assert result["citations"][0].endswith("#decision")
    assert "Evidence type: simulation" in result["answer"]


@pytest.mark.parametrize("provider,key", [
    ("openrouter", "OPENROUTER_API_KEY"), ("gemini", "GEMINI_API_KEY"),
    ("openai", "OPENAI_API_KEY"), ("claude", "ANTHROPIC_API_KEY"),
])
def test_hosted_providers_use_default_model_when_unset(release, monkeypatch, provider, key):
    from app.agents.explain import DEFAULT_MODELS
    monkeypatch.setenv("UPLIFT_LLM_PROVIDER", provider)
    monkeypatch.delenv(f"UPLIFT_{provider.upper()}_MODEL", raising=False)
    monkeypatch.delenv("UPLIFT_LLM_MODEL", raising=False)
    monkeypatch.setenv(key, "test-key")
    seen = []

    def respond(request):
        seen.append(json.loads(request.read())["model"])
        if provider == "claude":
            return httpx.Response(200, json={"content": [{"type": "text", "text": '["decision"]'}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": '["decision"]'}}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = explain(release.parent.parent.parent, "decision", folder=release, client=client)
    assert seen == [DEFAULT_MODELS[provider]]
    assert result["provider"] == provider and result["fallback"] is None


def test_fabricated_source_ids_fall_back(release, monkeypatch):
    monkeypatch.setenv("UPLIFT_LLM_PROVIDER", "local")
    monkeypatch.setenv("UPLIFT_LOCAL_MODEL", "test")

    def respond(_):
        return httpx.Response(200, json={"choices": [{"message": {"content": '["fake-source"]'}}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = explain(release.parent.parent.parent, "decision", folder=release, client=client)
    assert result["provider"] == "deterministic"
    assert result["fallback"] == "ValueError"
    assert "fake-source" not in result["answer"]


def test_round_memory_uses_verified_rounds(tmp_path):
    folder = release_folder(tmp_path, EXPERIMENT, "past-001")
    folder.mkdir(parents=True)
    record = {"experiment_id": EXPERIMENT, "release_id": "past-001", "simulation": True,
              "decision": "hold", "read_at": DATE.isoformat()}
    write_json(folder / "round.json", record)
    write_json(folder / "manifest.json", {"experiment_id": EXPERIMENT, "release_id": "past-001",
                                         "artifacts": {"round.json": digest(folder / "round.json")}})
    remember(folder, tmp_path)
    assert history(tmp_path, EXPERIMENT)[0].id == "past-001-decision"
    handed_off = lessons(tmp_path, EXPERIMENT, omit_release="next-002")
    assert handed_off[0] == {"text": "Online decision: hold. Evidence type: simulation.",
                             "citation": f"{EXPERIMENT}/results/past-001/round.json#decision"}
    assert lessons(tmp_path, EXPERIMENT, omit_release="past-001") == []
    write_json(folder / "round.json", {**record, "decision": "advance"})
    assert history(tmp_path, EXPERIMENT) == []


def test_explainer_answers_from_earlier_rounds_without_a_selected_run(tmp_path, monkeypatch):
    from app.agents import explain as explain_module
    from app.core.config import get_settings

    monkeypatch.setattr(explain_module, "get_settings", lambda: {**get_settings(), "llm": {"plugins": []}})
    folder = release_folder(tmp_path, EXPERIMENT, "past-001")
    folder.mkdir(parents=True)
    write_json(folder / "round.json", {"experiment_id": EXPERIMENT, "release_id": "past-001", "simulation": True,
                                       "decision": "hold", "read_at": DATE.isoformat()})
    write_json(folder / "manifest.json", {"experiment_id": EXPERIMENT, "release_id": "past-001",
                                         "artifacts": {"round.json": digest(folder / "round.json")}})
    remember(folder, tmp_path)
    result = explain(tmp_path, "What was the online decision?", engine="legacy")
    assert result["citations"] == [f"{EXPERIMENT}/results/past-001/round.json#decision"]
    assert "Online decision: hold" in result["answer"]


def test_graph_explainer_defaults_to_the_newest_run_of_a_registered_experiment(tmp_path, monkeypatch):
    """The graph engine needs the experiment registered (plan/plan.yaml); it then answers from its newest run."""
    from app.agents import explain as explain_module
    from app.core.config import get_settings

    monkeypatch.setattr(explain_module, "get_settings", lambda: {**get_settings(), "llm": {"plugins": []}})
    monkeypatch.setenv("UPLIFT_LLM_PROVIDER", "deterministic")
    root = experiments_copy(tmp_path / "experiments")
    folder = release_folder(root, EXPERIMENT, "past-001")
    folder.mkdir(parents=True)
    write_json(folder / "round.json", {"experiment_id": EXPERIMENT, "release_id": "past-001", "simulation": True,
                                       "primary": "Order rate", "decision": "hold", "read_at": DATE.isoformat()})
    write_json(folder / "manifest.json", {"experiment_id": EXPERIMENT, "release_id": "past-001",
                                         "artifacts": {"round.json": digest(folder / "round.json")}})
    result = explain(root, "What was the online decision?", engine="graph")
    assert result["citations"][0] == f"{EXPERIMENT}/results/past-001/round.json#decision"
    assert "`past-001`" in result["answer"] and "Online decision: hold" in result["answer"]


def test_release_pointer_promotes_then_rolls_back_verified_bundles(tmp_path):
    experiment = "round_test"

    def make_release(release, parent, *, simulation=False):
        folder = release_folder(tmp_path, experiment, release)
        folder.mkdir(parents=True)
        (folder / "model.joblib").write_bytes(release.encode())
        write_json(folder / "manifest.json", {"experiment_id": experiment, "release_id": release,
                                             "decision": "advance", "gates_passed": True,
                                             "simulation": simulation, "parent_release": parent,
                                             "rollback_release": parent,
                                             "artifacts": {"model.joblib": digest(folder / "model.joblib")}})
        return folder

    baseline = make_release("baseline", None)
    make_release("v2", "baseline")
    make_release("sim", "v2", simulation=True)
    assert change_release(tmp_path, experiment, "baseline", "Reviewer") == "baseline"
    assert change_release(tmp_path, experiment, "v2", "Reviewer") == "v2"
    with pytest.raises(ValueError, match="Promotion"):
        change_release(tmp_path, experiment, "sim", "Reviewer")
    assert change_release(tmp_path, experiment, "v2", "Reviewer", rollback=True) == "baseline"
    assert active_release(tmp_path, experiment) == "baseline"
    (baseline / "model.joblib").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Invalid artifact"):
        verify(baseline)


def test_fastapi_round_and_preview(release, monkeypatch):
    monkeypatch.setenv("UPLIFT_EXPERIMENTS", str(release.parent.parent.parent))
    monkeypatch.setenv("UPLIFT_LLM_PROVIDER", "deterministic")
    reset_settings()
    try:
        client = TestClient(app)
        assert client.get("/rounds").json()["experiments"][0]["releases"] == [release.name]
        assert client.get(f"/rounds/{EXPERIMENT}/{release.name}/report").status_code == 200
        assert client.post("/rounds/explain", json={"experiment": EXPERIMENT, "release": release.name,
                                                    "question": "decision"}).status_code == 200
        snapshot = pd.read_parquet(data_folder(release) / "online_snapshot.parquet").head(50)
        rows = json.loads(snapshot.to_json(orient="records", date_format="iso"))  # as a client sends them
        cutoff = str(rows[0]["available_time"])
        untouched = client.post(f"/rounds/{EXPERIMENT}/score", json={"cutoff": cutoff, "rows": rows})
        assert untouched.status_code == 409
        preview = client.post(f"/rounds/{EXPERIMENT}/score",
                              json={"cutoff": cutoff, "rows": rows, "release": release.name})
        assert preview.status_code == 200, preview.text
        scored = preview.json()
        assert scored["preview"] and scored["simulation"]
        assert len(scored["rows"]) == len(rows)
    finally:
        reset_settings()


def test_scoring_serves_the_frozen_candidate_and_checks_its_file(release, tmp_path):
    import shutil

    from app.agents.ml_workflow import score_release

    record = json.loads((release / "round.json").read_text(encoding="utf-8"))
    snapshot = pd.read_parquet(data_folder(release) / "online_snapshot.parquet").head(50)
    rows = json.loads(snapshot.to_json(orient="records", date_format="iso"))
    cutoff = pd.Timestamp(rows[0]["available_time"])
    scored = score_release(release, rows, cutoff)
    assert scored["model"] == record["candidate_policy"]["model"]
    assert scored["version"] == record["online"]["model_version"]
    root = tmp_path / "experiments"
    shutil.copytree(release.parent.parent, root / EXPERIMENT)
    folder = release_folder(root, EXPERIMENT, release.name)
    policy = folder / "candidate_policy.json"
    policy.write_text(policy.read_text(encoding="utf-8") + " ", encoding="utf-8")  # any change breaks its hash
    with pytest.raises(ValueError, match="Invalid artifact"):
        score_release(folder, rows, cutoff)
    policy.unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        score_release(folder, rows, cutoff)




def _page_text(test) -> str:
    html = " ".join(element.proto.body for element in test.get("html"))
    return " ".join([html, *(str(m.value) for m in test.metric), *(m.value for m in test.markdown)])


def test_library_card_outcomes_come_only_from_a_recorded_online_test():
    from app.ui.runs import key_outcomes

    # No run, or a run without an online test result: the card shows no result bullets.
    assert key_outcomes(None) is None
    assert key_outcomes({"online": {}}) is None
    effect = lambda value: {"effect": value, "lower": value - 0.01, "upper": value + 0.01}  # noqa: E731
    record = {"online": {"design": {"coverage_cap": 0.2}, "versus_holdout": {
        "Incumbent": {"outcome": effect(0.004)}, "Candidate": {"outcome": effect(0.006)}}}}
    results = key_outcomes(record)
    assert results["coverage"] == 0.2 and results["baseline"]["effect"] == 0.004
    assert results["relative"] == pytest.approx(0.5)
    # A relative change against a baseline lift at or below zero is not reported.
    record["online"]["versus_holdout"]["Incumbent"]["outcome"] = effect(-0.002)
    assert key_outcomes(record)["relative"] is None


def test_streamlit_renders_every_stage_and_the_airflow_page(release, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("UPLIFT_EXPERIMENTS", str(release.parent.parent.parent))
    reset_settings()
    try:
        app_path = Path(__file__).resolve().parents[1] / "app" / "ui" / "streamlit_app.py"
        for stage in [*map(str, range(1, 12)), "review"]:
            test = AppTest.from_file(str(app_path))
            test.query_params.update(page="run", run=f"coupon_30d_retention_01-{release.name}", stage=stage)
            test.run(timeout=60)
            assert not test.exception, (stage, test.exception)
            assert len(test.button) >= 12  # stage rail buttons, not page links
            assert '<div class="stage-handoff">' not in _page_text(test)  # no input and output box
            assert '<nav class="uplift-switcher"' not in _page_text(test)  # no run switcher on the pipeline page
            if stage == "2":
                assert "Treatment definition" in _page_text(test)
            if stage == "3":
                assert "proceed to stage 4" in _page_text(test)
        test = AppTest.from_file(str(app_path))
        test.run(timeout=60)  # the Library: one card per experiment
        assert not test.exception
        assert "Promotion and retention" in _page_text(test) and "Key outcomes" in _page_text(test)
        test = AppTest.from_file(str(app_path))
        test.query_params.update(page="airflow")
        test.run(timeout=60)
        assert not test.exception
        assert "uplift_coupon_weekly" in _page_text(test)
    finally:
        reset_settings()


def _check_evaluation(evaluation: dict, spec) -> None:
    """Stage 5: per-arm metrics for every model, own-model outcome scores, and the seed study."""
    models = evaluation["models"]
    assert "cluster" not in models and set(evaluation["seed_study"]["models"]) >= {"t_learner", "risk"}
    arms = [str(a) for a in range(1, len(spec.actions))]
    for name, m in models.items():
        if name == "risk":
            assert "qini_by_arm" not in m and "qini_minus_risk" not in m
            continue
        assert set(m["qini_by_arm"]) == set(m["calibration_error_by_arm"]) == set(arms)
        assert m["qini_by_arm"][str(evaluation["benchmark_action"])] == m["qini_ci"]
        for stat in (*m["qini_by_arm"].values(), m["qini_minus_risk"]):
            assert stat["lower"] <= stat["estimate"] <= stat["upper"]
        for arm, stat in m["calibration_error_by_arm"].items():
            assert 0 <= stat["estimate"] and 0 < stat["noise_floor"] and 0 <= stat["p"] <= 1
            assert stat["bins"] == len(m["calibration_by_arm"][arm]) <= evaluation["calibration_bins"]
        if name == "constant":
            assert all(abs(s["estimate"]) < 1e-12 for s in m["qini_by_arm"].values())
            assert all(blp is None for blp in m["blp_by_arm"].values())
            assert all(len(bins) == 1 for bins in m["calibration_by_arm"].values())  # one tie group, one bin
        assert (m["own_outcome"] is not None) == (name in ("s_learner", "t_learner"))
    t = models["t_learner"]["own_outcome"]
    assert set(t) == {str(a) for a in range(len(spec.actions))} and sum(v["n"] for v in t.values()) == evaluation["test_rows"]
    study = evaluation["seed_study"]
    assert study["seeds"] == [spec.seed + 1000 * k for k in range(spec.seed_runs)]
    selected = evaluation["selected"]
    assert study["models"][selected]["runs"][0]["qini"] == models[selected]["qini"]  # run 0 is the main fit
    matrix = np.array(study["policy"]["matrix"])
    assert np.allclose(matrix, matrix.T) and np.allclose(np.diag(matrix), 1)
    lists = study["models"][selected]["lists"]
    assert lists["in_all"] <= study["list_size"] + 1e-6 and study["list_size"] <= lists["in_any"] + 1e-6
    assert study["check"]["status"] == "Waiting" and study["check"]["thresholds"] == {"sd_to_bootstrap_se": 0.5,
                                                                                      "policy_overlap": 0.8}


def test_round_records_every_stage_report(release, spec):
    record = read_json(release / "round.json")
    assert [*record["stages"]][:3] == ["ETL", "Treatment", "Data diagnose"]
    etl_stage = record["stages"]["ETL"]
    assert etl_stage["status"] == "pass" and etl_stage["source"] == "simulated"
    assert etl_stage["snapshots"]["first"]["rows"] == spec.first_users
    snapshot = record["stages"]["Treatment"]["snapshot"]
    assert len(snapshot["summary"]) == len(spec.features)
    assert snapshot["cohort_flow"]["eligible"] == spec.first_users
    assert {"feature_time", "available_time"} <= set(snapshot["sample_rows"][0])
    assert record["stages"]["Treatment"]["unit"] == spec.treatment.unit
    review = record["stages"]["Data diagnose"]["review"]
    assert review["verdict"] == "proceed" and len(review["checks"]) == 7
    estimator = record["stages"]["Estimate"]
    assert {"prediction_baseline", "baseline_policy", "segments", "uplift_models", "uplift_tree_rules", "h2o"} <= set(estimator)
    base, rule = estimator["prediction_baseline"], estimator["baseline_policy"]
    assert base["selected"] in {"logistic_regression", "lightgbm"} and len(base["metrics"]) == 6
    assert sum(base["splits"].values()) == base["registered"] == base["users"] - base["not_registered"]
    assert rule["chosen_users"] == round(spec.coverage * spec.first_users)
    # Three tiers by score (5%, 15%, 25% coupon); the difference is share × (predicted own coupon − no coupon).
    assert [t["arm"] for t in rule["tiers"]] == list(range(1, len(spec.actions)))
    assert sum(t["users"] for t in rule["tiers"]) == rule["chosen_users"]
    assert rule["difference"] == pytest.approx(rule["share"] * sum(
        t["users"] * (t["predicted"] - t["predicted_no_coupon"]) for t in rule["tiers"]) / rule["chosen_users"])
    assert rule["bootstrap_draws"] >= rule["zero_draws"] >= 0
    assert {"first_history_orders.parquet", "baseline_training.parquet", "baseline_scores.parquet"} <= {
        p.name for p in data_folder(release).iterdir()}
    from app.agents.estimate_selection import CANDIDATES
    from app.agents.ml_workflow import mlflow_candidates

    selection, uplift = record["model_selection"], estimator["uplift_models"]
    assert set(selection["validation_dr_loss"]) == set(CANDIDATES) == {c["model"] for c in uplift["candidates"]}
    assert uplift["candidates"][0]["model"] == selection["selected"]
    # MLflow logs the values of round.json, under the same names.
    logged = mlflow_candidates(record, spec)
    for item in uplift["candidates"]:
        metrics = logged[item["model"]]["metrics"]
        assert metrics["validation_dr_loss"] == item["validation"]["dr_loss"]
        assert metrics["validation_effect_arm1_mean"] == item["effects"]["1"]["mean"]
        assert logged[item["model"]]["params"]["inputs"] == item["settings"]["inputs"]
    models = record["evaluation"]["models"]
    assert all(m["qini_ci"]["lower"] <= m["qini"] <= m["qini_ci"]["upper"] for m in models.values())
    assert abs(models["constant"]["qini"]) < 1e-12  # tied scores rank nobody first
    _check_evaluation(record["evaluation"], spec)
    assert len(record["promotion_gates"]) == 7
    _check_policy(record, spec, release)
    weekly = record["monitoring"]["weekly"]
    assert len(weekly["weeks"]) == spec.monitoring_weeks
    assert {"data", "treatment", "effect", "policy"} <= set(weekly["weeks"][0])
    assert weekly["weeks"][-1]["data"]["long_mature"] == 0  # recent 28-day labels stay pending
    assert weekly["weeks"][-1]["long_read_at"] is None and weekly["weeks"][0]["long_read_at"]
    assert weekly["weeks"][-1]["effect"]["cumulative_lift"]["n"] > weekly["weeks"][0]["effect"]["cumulative_lift"]["n"]
    assert "Doubly robust" in record["offline_policy"]["method"]
    assert set(record["timings"]) == {"ETL", "Treatment", "Data diagnose", "Estimate", "Evaluate", "Policy",
                                  "Budget optimize", "Online test", "Record", "Monitor"}
    assert record["stages"]["Record"]["refreshed_snapshot"]["status"] == "pass"
    assert {"manifest", "parent", "rollback"} <= set(record["stages"]["Record"])


def _check_policy(record: dict, spec, release: Path) -> None:
    """Stages 6 and 7: N users, cross-fitted train users, k* per model and arm, and the budget solutions."""
    policy, budget = record["stages"]["Policy"], record["stages"]["Budget optimize"]
    people = policy["population"]
    splits = record["stages"]["Estimate"]["splits"]
    assert people["users"] == sum(splits.values()) == spec.first_users - people["holdout"]
    assert people["cross_fitted"] == splits["train"] and people["test_users"] == splits["test"]
    arms = [str(a) for a in range(1, len(spec.actions))]
    for model in policy["models"]:
        for arm in arms:
            item = policy["fixed_coverage"][model][arm]
            assert item["profit"] >= 0 and len(item["curve"]) == 100
            assert item["profit"] == pytest.approx(item["benefit"] - item["cost"])
            assert item["users"] == round(item["best_coverage"] * people["users"])
            spread = policy["effect_spread"][model][arm]
            assert spread["q1"] <= spread["median"] <= spread["q3"]
    assert len(policy["calibration_check"]["rows"]) == len(policy["models"]) * len(arms)
    assert policy["calibration_check"]["status"] == "Waiting"  # the rule is a proposal
    for curve in policy["score"]["models"].values():
        first, last = curve["points"][0], curve["points"][-1]
        assert first["coverage"] == 0 and first["users_with_coupon"] == 0
        assert abs(first["outcome"]["estimate"]) < 1e-12 and first["net_iroi"] is None
        assert last["users_with_coupon"] == sum(n for a, n in curve["actions"].items() if a != spec.actions[0].name)
    assert budget["budget"] == pytest.approx(spec.budget_per_user * people["users"])
    for item in budget["models"].values():
        for scenario in ("full", "top_k"):
            plan = item[scenario]
            assert plan["reserved"] <= budget["budget"] + 1e-6 and plan["users_with_coupon"] <= plan["cap"]
            assert sum(plan["actions"].values()) == people["users"]
        assert item["full"]["cap"] == people["users"]
        for scenario in ("full", "top_k"):
            # The test view: the rule as it ships, on the held-out test users alone.
            plan, tested = item[scenario], item[scenario]["test_plan"]
            n_test = tested["eligible"]
            share = 1.0 if scenario == "full" else plan["cap"] / people["users"]
            assert tested["cap"] == int(np.floor(share * n_test + 1e-9))
            assert tested["users_with_coupon"] <= tested["cap"] and sum(tested["actions"].values()) == n_test
            assert tested["reserved_cost"] <= spec.budget_per_user * n_test + 1e-6
    assert set(budget["chosen"]) == {"full", "top_k"} and budget["recommended"] in budget["chosen"]
    # A plan whose shipped rule gives no test user a coupon is never the chosen model, unless every plan gives none.
    for scenario, model in budget["chosen"].items():
        assert budget["models"][model][scenario]["test_plan"]["users_with_coupon"] > 0 or not any(
            item[scenario]["test_plan"]["users_with_coupon"] for item in budget["models"].values())
    # Stage 7 values the policy that ships: the recommended plan's value is the frozen candidate's offline value.
    recommended = budget["models"][budget["chosen"][budget["recommended"]]][budget["recommended"]]
    assert recommended["observed"]["net_value"]["estimate"] == pytest.approx(
        record["offline_policy"]["candidate_profit"]["estimate"], abs=1e-9)
    shipped = pd.read_parquet(release / "heldout_policy_actions.parquet")["candidate"]
    assert {spec.actions[a].name: int((shipped == a).sum()) for a in range(len(spec.actions))} ==         recommended["test_plan"]["actions"]
    assert budget["shown_model"] == budget["chosen"]["top_k"]
    if budget["exact_top_k"].get("status") == "ok":
        assert budget["exact_top_k"]["net_value"] >= budget["exact_top_k"]["greedy_net_value"] - 1e-6
    assert len(budget["example"]["rows"]) == 6


def test_new_learners_recover_the_simulated_effect_direction(release, spec):
    import joblib

    models = joblib.load(release / "model.joblib")
    test = pd.read_parquet(data_folder(release) / "test.parquet")
    truth = adapter_for(spec).truth(test)
    for name in ("s_learner", "uplift_tree", "causal_forest"):
        mu, effects = models.predict(test, name)
        assert effects.shape == (len(test), len(spec.actions))
        np.testing.assert_allclose(effects[:, 0], 0)
    _, forest = models.predict(test, "causal_forest")
    # Averaged over the coupon arms: in the 12,000-user test round one arm alone can come out negative by chance.
    correlations = [np.corrcoef(forest[:, arm], truth[:, arm] - truth[:, 0])[0, 1] for arm in range(1, len(spec.actions))]
    assert np.mean(correlations) > 0


def test_assignment_check_flags_feature_driven_assignment(release, spec):
    from app.agents.diagnose import assignment_check
    from app.agents.estimate_segments import segment_uplift

    test = pd.read_parquet(data_folder(release) / "test.parquet")
    random = assignment_check(test, spec, 1)
    assert all(abs(arm["auc"] - 0.5) < 0.06 for arm in random["arms"].values())
    biased = test.copy()
    biased["group"] = np.where(biased["active_days_7d"] >= 4, 1, 0)
    flagged = assignment_check(biased, spec.model_copy(update={"actions": spec.actions[:2]}), 1)
    assert flagged["arms"]["1"]["auc"] > 0.6
    segments = segment_uplift(test, spec)
    row = segments["rules"][0]
    assert row["adj_lower"] <= row["lower"] and row["adj_upper"] >= row["upper"]


def test_ranking_contributions_match_the_gain_curve():
    from app.agents.evaluate_scorecard import ranking_contributions
    from app.causal.metrics import expected_gain_curve

    rng = np.random.default_rng(0)
    score, pseudo = rng.normal(size=500).round(1), rng.normal(size=500)
    coverage = np.linspace(0, 1, 11)
    terms = ranking_contributions(score, pseudo, coverage)
    expected = expected_gain_curve(score, pseudo)[np.round(coverage * 500).astype(int)] / 500
    np.testing.assert_allclose(terms["gain"].mean(axis=0), expected, atol=1e-12)
    flat = ranking_contributions(np.zeros(500), pseudo, coverage)
    assert abs(flat["qini"].mean()) < 1e-12


def test_h2o_is_skipped_without_java(monkeypatch, spec):
    from app.agents import estimate_h2o

    monkeypatch.setattr(estimate_h2o, "java_home", lambda: None)
    result = estimate_h2o.fit_predict(pd.DataFrame(), {}, spec)
    assert result["status"] == "skipped"


def test_doubly_robust_value_reduces_to_ipw_with_zero_nuisance(release):
    from app.agents.evaluate_value import ipw

    test = pd.read_parquet(data_folder(release) / "test.parquet")
    actions = np.full(len(test), 2)
    zero = {"outcome": np.zeros((len(test), 4))}
    np.testing.assert_allclose(ipw(test, actions, "outcome", zero), ipw(test, actions, "outcome"))


def test_round_records_lessons_without_changing_the_decision(release):
    record = read_json(release / "round.json")
    assert record["prior_lessons"] == []  # first round in a fresh release folder
    assert "Lessons from earlier rounds" not in markdown(record)
    lesson = {"text": "Online decision: hold.", "citation": f"{EXPERIMENT}/results/past-001/round.json#decision"}
    report = markdown({**record, "prior_lessons": [lesson]})
    assert "## Lessons from earlier rounds" in report and lesson["citation"] in report
    assert f"**Online decision · {record['decision']}**" in report


def test_parquet_tables_keep_types_and_give_stable_hashes(tmp_path):
    from app.agents.record import digest, read_frame, save_frame, table_file

    frame = pd.DataFrame({"user_id": [1, 2, 3], "coupon_id": ["C1", None, "C3"],
                          "order_id": pd.array([10, None, 30], dtype="Int64"),
                          "delivered_time": pd.to_datetime(["2026-09-25T12:01:00Z", None, "2026-09-25T12:03:00Z"])})
    for name in ("a", "b"):
        save_frame(tmp_path, name, frame)
    assert digest(tmp_path / table_file("a")) == digest(tmp_path / table_file("b"))
    pd.testing.assert_frame_equal(read_frame(tmp_path / table_file("a")), frame)


def test_staged_etl_data_round_trips_exactly(spec, tmp_path):
    """Airflow runs the ETL step as its own task; the staged snapshots must load back unchanged."""
    from app.agents import etl

    prepared = etl.prepare(spec, adapter_for(spec), DATE)
    loaded = etl.load(etl.save(prepared, etl.staging_folder(tmp_path / "experiments", EXPERIMENT, "staged-001")))
    pd.testing.assert_frame_equal(prepared.first, loaded.first)
    pd.testing.assert_frame_equal(prepared.online, loaded.online)
    assert loaded.screening == prepared.screening
    assert loaded.report["staged"].endswith("coupon_30d_retention/data/.staging/staged-001")


def test_release_splits_data_and_results_and_hashes_both(release, spec):
    data = data_folder(release)
    assert release.parent.name == "results" and data.parent.name == "data" and data.name == release.name
    manifest = verify(release)
    assert {"first_snapshot.parquet", "train.parquet", "online_outcomes.parquet"} <= set(manifest["data"])
    # Every simulated table is kept: the true outcomes and each monitoring week's users and trial.
    weeks = {f"week{w}_{name}.parquet" for w in range(1, spec.monitoring_weeks + 1)
             for name in ("snapshot", "assignments", "delivery", "outcomes")}
    assert {"test_truth.parquet", *weeks} <= set(manifest["data"])
    truth = pd.read_parquet(data / "test_truth.parquet")
    assert list(truth.columns) == ["user_id", *(f"true_{action.name}" for action in spec.actions),
                                   *(f"true_later_orders_{action.name}" for action in spec.actions)]
    assert len(truth) == len(pd.read_parquet(data / "test.parquet", columns=["user_id"]))
    assert {"model.joblib", "round.json", "report.md", "plan.yaml", "01_etl.md", "09_monitor.md", "10_record.md"} \
        <= set(manifest["artifacts"])
    assert not set(manifest["artifacts"]) & set(manifest["data"])
    assert not list(data.glob("*.joblib"))
    assert [p.name for p in release.glob("*.parquet")] == ["heldout_policy_actions.parquet"]  # policy output
    implementation = read_json(release / "runtime.json")["implementation"]
    assert f"experiments/{EXPERIMENT}/data/simulator.py" in implementation
    assert f"experiments/{EXPERIMENT}/plan/plan.yaml" in implementation


def test_stage_reports_cover_every_step(release):
    from app.agents.report import STAGE_REPORTS

    for number, (stage, name, _) in enumerate(STAGE_REPORTS, 1):
        text = (release / name).read_text(encoding="utf-8")
        assert text.startswith(f"# Step {number} · {stage} · {EXPERIMENT} · {release.name}")
        assert "Evidence: Simulated users" in text


def test_treatment_report_formats_strata(release):
    # The strata are on the Treatment page, so they are in its report file.
    text = (release / "02_treatment.md").read_text(encoding="utf-8")
    assert "| Coupon threshold band | User status | Users |" in text
    assert "## First randomized experiment · randomization strata" in text
    assert "## Online uplift policy test cohort · randomization strata" in text
    assert "| \\$15 | Active users |" in text
    assert "| \\$25 | New users |" in text
    assert "**Dormant user:**" in text
    assert "**Active user:**" in text
    assert "**New user:**" in text


POLICY_MODELS = ("s_learner", "t_learner", "x_learner", "uplift_tree", "causal_forest")

# Every section of each web app stage page, in order, and its figures (option groups expanded).
# The web app draws these files, so this is also the page's content.
STAGE_PAGES = {
    "01_etl.md": (["User snapshot", "Snapshot record", "Cohort flow", "User feature table (first 12 rows)",
                   "Summary statistics", "Categorical features in the snapshot"], set()),
    "02_treatment.md": (["Arms", "Snapshots", "First randomized experiment · randomization strata",
                         "Online uplift policy test cohort · randomization strata",
                         "Effect of each coupon against no coupon (intention to treat)", "Design considerations"], set()),
    "03_data_diagnose.md": (["Seven diagnostic steps", "2 · Sample ratio", "3 · Pre-treatment balance",
                             "4 · Assignment predictability and overlap", "5 · Leakage check",
                             "6 · Covariate shift check", "7 · Label maturity"], {"balance", "propensity"}),
    "04_estimate.md": (["Tab: Prediction baseline", "Prediction model", "Model checks", "Baseline strategy",
                        "Tab: Segment uplift", "Matrix 1 · Strata (rule-defined groups)", "Matrix 2 · k-means clusters",
                        "Tab: Machine learning uplift model", "Candidate models", "Model results"],
                       {"baseline_deciles", "baseline_roc", "segments_strata", "segments_clusters"}),
    "05_evaluate.md": (["Scorecard", "Tab: 1 Outcome prediction ability", "Ranking Ability Evaluation (ROC AUC)",
                        "Prediction Probability Accuracy Evaluation (LogLoss)", "Tab: 2 Treatment effect accuracy",
                        "Tab: 3 Treatment ranking", "Qini by model and coupon arm", "Uplift curve", "Tab: 4 Calibration",
                        "Best linear predictor (BLP) slope", "Bin-level calibration", "Tab: 5 Inference",
                        "Bootstrap confidence intervals", "Seed stability"],
                       {"calibration_arm1", "calibration_arm2", "calibration_arm3", "gain_arm1", "gain_arm2",
                        "gain_arm3", "seed_qini"}),
    "06_policy.md": (["Tab: 1 Fixed coverage", "Best coverage by model and coupon arm",
                      "Benefit, cost and profit at the best coverage", "Marginal benefit and marginal cost",
                      "Ranking quality", "Tab: 2 Threshold", "Predicted effect by model and coupon arm",
                      "Calibration check", "Tab: 3 Score", "How the policy at top k works",
                      "How the observed values are computed (doubly robust)", "Policy value curve",
                      "Guardrails against top k"],
                     {*(f"margin_arm{a}_{m}" for a in (1, 2, 3) for m in POLICY_MODELS),
                      *(f"value_{m}" for m in POLICY_MODELS), *(f"guardrails_{m}" for m in POLICY_MODELS)}),
    "07_budget_optimize.md": (["Tab: 1 Results", "Net incremental value matrix", "Greedy budget optimizer",
                               "Model comparison", "Tab: 2 Optimization problem"], set()),
    "08_online_test.md": (["Tab: 1 Test and outcomes", "1 · Treatment", "2 · Candidate policy under test",
                           "3 · Outcome windows", "4 · Outcome over time", "Tab: 2 Cannibalization and interference",
                           "1 · Cannibalization check", "2 · Interference check", "Tab: 3 Context and treatment history",
                           "1 · Context-aware treatment", "2 · Controlling for treatment history",
                           "Tab: 4 Against the prediction baseline", "1 · What is compared", "2 · Outcome by outcome"],
                          {"outcome_timeline", "weekly_guardrails", "baseline_lifts"}),
    "09_monitor.md": (["What is monitored, and what it is compared with", "Tab: Data", "1 · Feature distribution check",
                       "2 · Label maturity check", "Tab: Treatment", "1 · Propensity distribution check",
                       "2 · Overlap check", "Tab: Effect", "1 · Overall check, per coupon arm",
                       "2 · Segment check, within each arm", "Tab: Policy", "1 · Target variables",
                       "2 · Segment check: coupon mix per stratum", "3 · Overlap check for new users",
                       "Tab: Out-of-distribution response", "Tab: Alert log and promotion gate", "Alert log",
                       "Promotion gate"],
                      {"feature_psi", "coupon_mix", "propensity_overlap", "arm_effects", "segment_changes",
                       "target_variables"}),
    "10_record.md": (["Tab: 1 Stage summary", *(f"{n} · {s}" for n, s in enumerate(
                          ("ETL", "Treatment", "Data diagnose", "Estimate", "Evaluate", "Policy", "Budget optimize",
                           "Online test", "Monitor"), start=1)),
                      "Tab: 2 Round record", "Round identity", "Dates (UTC)", "Versions", "Key settings (from the plan)",
                      "Files to download"], set()),
}


def test_stage_reports_hold_every_section_and_figure_of_the_web_page(release):
    from app.agents.report_format import parse

    for name, (headings, figures) in STAGE_PAGES.items():
        page = parse((release / name).read_text(encoding="utf-8"))
        assert page.headings() == headings, name
        found = {file.split(".")[1] for file in page.figures()}
        assert found == figures, name
    evaluate = (release / "05_evaluate.md").read_text(encoding="utf-8")
    assert "k-means" not in evaluate and "[!WAIT] Seed stability check" in evaluate
    assert "Policy value" not in evaluate and "Promotion gate" not in evaluate
    budget = (release / "07_budget_optimize.md").read_text(encoding="utf-8")
    assert budget.index("> [!BOX] Executive summary") < budget.index("## Tab: 1 Results")
    assert "Calibration check" in (release / "06_policy.md").read_text(encoding="utf-8")


def test_stage_report_files_are_all_in_the_manifest(release):
    from app.agents.report import REPORT_FORMAT, STAGE_FILES
    from app.agents.report_bundles import BUNDLES, members
    from app.agents.report_format import parse

    manifest = verify(release)
    assert manifest["report_format"] == REPORT_FORMAT
    assert set(manifest["artifacts"]) == {p.name for p in release.iterdir() if p.is_file()} - {"manifest.json"}
    for _, name, _ in STAGE_FILES:
        raw = (release / name).read_bytes()
        assert b"\r\n" not in raw and b".building-" not in raw and str(release.parent.parent).encode() not in raw
        page = parse(raw.decode("utf-8"))
        for figure in page.figures():
            assert {figure, figure.replace(".svg", ".vl.json")} <= set(manifest["artifacts"])
        for block in page.all_blocks():
            if block.kind == "more_rows":
                assert block.items[0] in manifest["artifacts"]
            if block.kind == "download":
                assert block.items[0].rsplit("/", 1)[-1] in {**manifest["artifacts"], **manifest["data"],
                                                               **BUNDLES, "manifest.json": ""}
    # The Record report offers the release files and five zips; every zip holds at least one file of the manifest.
    record = parse((release / "10_record.md").read_text(encoding="utf-8"))
    targets = {b.items[0] for b in record.all_blocks() if b.kind == "download"}
    assert {"round.json", "manifest.json", "model.joblib", "candidate_policy.json"} <= targets
    for bundle in BUNDLES:
        assert bundle in targets and members(bundle, manifest["artifacts"], manifest["data"]), bundle
    assert len(members("stage_reports.zip", manifest["artifacts"], manifest["data"])) == len(STAGE_FILES)


def test_stage_reports_are_byte_stable(release):
    from app.agents.report import build_stages

    record, spec = read_json(release / "round.json"), read_json(release / "spec.json")
    fields = {k: v for k, v in verify(release).items() if k not in ("artifacts", "data")}
    built = build_stages(record, spec, fields, set(verify(release)["data"]))
    for name, content in built.items():
        assert (release / name).read_bytes() == content, name


def test_rebuild_reports_changes_only_the_stage_files(release, tmp_path):
    import shutil

    from app.agents.ml_workflow import STAGE_FILE, rebuild_reports

    root = tmp_path / "experiments"
    shutil.copytree(release.parent.parent, root / EXPERIMENT)
    folder = release_folder(root, EXPERIMENT, release.name)
    before = verify(folder)
    for path in folder.iterdir():  # turn the copy into an old-format release
        if STAGE_FILE.match(path.name):
            path.unlink()
    (folder / "01_etl.md").write_text("# old dump\n", encoding="utf-8")
    old = {k: v for k, v in before.items() if k != "report_format"}
    old["artifacts"] = {n: digest(folder / n) for n in sorted(p.name for p in folder.iterdir())
                        if n != "manifest.json"}
    write_json(folder / "manifest.json", old)
    rebuilt = verify(rebuild_reports(root, EXPERIMENT, release.name))
    assert rebuilt["artifacts"] == before["artifacts"] and rebuilt["data"] == before["data"]
    assert {k: v for k, v in rebuilt.items() if k not in ("artifacts",)} == \
        {k: v for k, v in before.items() if k not in ("artifacts",)}
    assert (root / EXPERIMENT / "results" / f".old-{release.name}" / "01_etl.md").read_text() == "# old dump\n"
    with pytest.raises(FileExistsError):  # the kept folder must be checked before another rebuild
        rebuild_reports(root, EXPERIMENT, release.name)


def test_report_html_is_built_from_the_stage_reports(release, tmp_path):
    import shutil

    from app.agents.report_html import export_html

    root = tmp_path / "experiments"
    shutil.copytree(release.parent.parent, root / EXPERIMENT)
    folder = release_folder(root, EXPERIMENT, release.name)
    html = export_html(folder).read_text(encoding="utf-8")
    figures = sum(len(names) for _, names in STAGE_PAGES.values())  # every chart of every stage page, inline
    assert html.count("<section id=\"step-") == 10 and html.count("<svg") >= figures
    assert digest(folder / "manifest.json")[:16] in html
    verify(folder)  # the export sits outside the manifest and does not break it


def test_rag_indexes_each_stage_tab(release):
    from app.llm.rag import experiment_documents
    from app.services.knowledge import split_sections

    docs = experiment_documents(release.parent.parent.parent, ("AGENTS.md",), 5)
    names = {path.name for _, path, _ in docs if path.parent == release}
    assert {"report.md", "01_etl.md", "05_evaluate.md", "09_monitor.md"} <= names
    assert not {n for n in names if not n.endswith(".md")}
    sections = dict(split_sections(release / "05_evaluate.md"))
    assert "Tab: 3 Treatment ranking" in sections and "Qini" in sections["Tab: 3 Treatment ranking"]


def test_tampered_data_or_moved_release_fails_verification(release, tmp_path):
    import shutil

    copy = tmp_path / "experiments"
    shutil.copytree(release.parent.parent, copy / EXPERIMENT)
    moved = release_folder(copy, EXPERIMENT, release.name)
    verify(moved)
    with (data_folder(moved) / "train.parquet").open("ab") as handle:
        handle.write(b"x")
    with pytest.raises(ValueError, match="Invalid artifact: train.parquet"):
        verify(moved)
    other = copy / "other_experiment"
    shutil.copytree(copy / EXPERIMENT, other)
    with pytest.raises(ValueError, match="identity"):
        verify(release_folder(copy, "other_experiment", release.name))


def test_ask_command_answers_with_citations(release, capsys, monkeypatch):
    import sys

    from pipelines import run_pipeline

    monkeypatch.setenv("UPLIFT_LLM_PROVIDER", "deterministic")
    root = release.parent.parent.parent
    monkeypatch.setattr(sys, "argv", ["run_pipeline", "--root", str(root), "ask", "What was the online decision?",
                                      "--experiment", EXPERIMENT])
    run_pipeline.main()
    out = json.loads(capsys.readouterr().out)
    assert out["citations"] and any(c.startswith(f"{EXPERIMENT}/results/{release.name}/round.json")
                                    for c in out["citations"])
