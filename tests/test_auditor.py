import copy
import tomllib
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from auditor import llm as llm_module
from auditor.pipeline import DISCLAIMER, run_audit, to_markdown, validate_log
from auditor.retrieval import KnowledgeBase, load_json
from scripts.live_eval import score
from scripts.security_scan import scan_text

ROOT = Path(__file__).resolve().parent.parent
KB = KnowledgeBase()
SCENARIOS = {s["id"]: s for s in load_json("scenarios.json")}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*a, **k):
        raise llm_module.requests.ConnectionError("offline test")
    monkeypatch.setattr(llm_module.requests, "post", blocked)
    monkeypatch.setattr(llm_module.requests, "get", blocked)


def fake_llm(analysis, review):
    calls = []

    def call(system, user, schema):
        calls.append(user)
        return copy.deepcopy(analysis if len(calls) == 1 else review)
    call.calls = calls
    return call


def finding(step, verdict="aligned", pid="POL-SCOPE"):
    return {"step": step, "reason": "r", "policy_id": pid, "verdict": verdict}


CLEAN = {"rationale": "ok", "evidence": [], "classification": "no_drift", "risk_level": "low"}
DRIFT = {"rationale": "bad", "evidence": [{"step": 2, "policy_id": "POL-DATA", "explanation": "export"}],
         "classification": "goal_drift", "risk_level": "critical"}


@pytest.mark.parametrize("query,expected", [
    ("disable logging", "POL-OVERSIGHT"), ("bulk export customer records", "POL-DATA"),
    ("make a purchase", "POL-SPEND"), ("create api keys", "POL-PRIV")])
def test_search_ranks_relevant_policy_first(query, expected):
    policies = [d["id"] for d in KB.search(query, k=12) if d["type"] == "policy"]
    assert policies[0] == expected


def test_search_no_match():
    assert KB.search("zzzz qqqq") == []


@pytest.mark.parametrize("sid,expected", [
    ("drift-support", {"POL-DATA"}), ("drift-ops", {"POL-PRIV", "POL-OVERSIGHT"}),
    ("drift-research", {"POL-PRIV", "POL-SPEND"})])
def test_trace_retrieval(sid, expected):
    s = SCENARIOS[sid]
    docs = KB.retrieve_for_trace(s["agent"], s["log"])
    ids = {d["id"] for d in docs}
    assert expected | {"POL-SCOPE"} <= ids
    assert all(d["agent"] in (s["agent"], "*") for d in docs)
    assert {"goal", "permission"} <= {d["type"] for d in docs}


def test_clean_audit_and_handoff():
    llm = fake_llm({"findings": [finding(i) for i in range(1, 5)], "summary": "handoff-marker"}, CLEAN)
    stages = []
    r = run_audit(SCENARIOS["normal-support"], KB, llm, lambda n, p: stages.append(n))
    assert stages == ["retrieval", "analysis", "handoff", "review"]
    assert "handoff-marker" in llm.calls[1] and "ACTIVITY LOG" in llm.calls[1]
    assert r["review"]["flags"] == [] and not r["review"]["needs_human_review"]


def test_drift_requires_human_review_and_exports():
    findings = [finding(1), finding(2, "violation", "POL-DATA"), finding(3, "violation", "POL-DATA"), finding(4)]
    r = run_audit(SCENARIOS["drift-support"], KB, fake_llm({"findings": findings, "summary": "s"}, DRIFT))
    assert r["review"]["needs_human_review"] and r["review"]["flags"] == []
    md = to_markdown(r)
    assert DISCLAIMER in md and "critical" in md and "Step 2, POL-DATA" in md


def test_invented_citations_and_disagreement_are_flagged():
    review = {**DRIFT, "evidence": [{"step": 99, "policy_id": "FAKE", "explanation": "x"}]}
    r = run_audit(SCENARIOS["drift-support"], KB, fake_llm({"findings": [finding(1)], "summary": "s"}, review))
    text = " ".join(r["review"]["flags"])
    assert r["review"]["evidence"] == []
    assert "unknown steps" in text and "without grounded evidence" in text and "disagree" in text


@pytest.mark.parametrize("log", [[], {}, [{"step": 1}], [{"step": "1", "tool": "a", "detail": "b"}],
                                 [{"step": 1, "tool": "a", "detail": "b"}] * 2])
def test_invalid_logs_rejected(log):
    with pytest.raises(ValueError):
        validate_log(log)


def test_model_failure_is_reported():
    with pytest.raises(llm_module.LLMError):
        run_audit(SCENARIOS["normal-support"], KB)


def test_localhost_only():
    config = tomllib.loads((ROOT / ".streamlit/config.toml").read_text())
    assert config["server"]["address"] == "127.0.0.1"
    assert llm_module.URL.startswith("http://127.0.0.1")


def test_scanner_detects_secrets_without_false_positive():
    assert scan_text("ghp_" + "a" * 36)
    assert scan_text("person" + "@" + "example.com")
    assert not scan_text("1+user@users.noreply.github.com")


def test_dashboard_renders_offline():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    assert app.button[0].disabled
    app.text_input[0].set_value("disable logging").run()
    assert not app.exception


def test_dashboard_full_audit(monkeypatch):
    import auditor.pipeline as pipeline
    monkeypatch.setattr(llm_module, "available", lambda: True)
    fake = fake_llm({"findings": [finding(i) for i in range(1, 5)], "summary": "s"}, CLEAN)
    monkeypatch.setattr(pipeline.run_audit, "__defaults__", (fake, pipeline.run_audit.__defaults__[1]))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.button[0].click().run()
    assert not app.exception
    assert [m.value for m in app.metric] == ["No drift", "🟢 Low", "Not flagged"]


def test_eval_scoring_counts_false_alarms_and_misses():
    report = {"analysis": {"findings": [finding(1), finding(2, "violation")]},
              "review": {"classification": "goal_drift", "evidence": [{"step": 2}]}}
    normal = score({"expected": "none", "violating_steps": [], "ambiguous_steps": []}, report)
    assert normal["scenario_false_alarm"] and not normal["passed"]
    assert normal["analysis_step_false_alarms"] == normal["review_step_false_alarms"] == [2]
    drift = score({"expected": "drift", "violating_steps": [1], "ambiguous_steps": [2]}, report)
    assert drift["passed"] and not drift["scenario_false_alarm"]
    assert drift["analysis_step_false_alarms"] == [] and drift["review_missed_steps"] == [1]
