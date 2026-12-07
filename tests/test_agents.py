from agents.agent_schemas import AGENT_ORDER, AgentResult
from agents.orchestrator import Orchestrator
from database.agent_log_repository import AgentLogRepository
from tests.helpers import fresh_env, get_env, raises


def test_full_workflow_order_audit_log_and_report():
    svc = get_env()
    out = svc.orchestrator().run("Which industries might be affected if microcontroller shortages continue?", "graph")
    assert [r["agent"] for r in out["results"]] == AGENT_ORDER
    assert all(r["status"] in ("ok", "degraded") for r in out["results"])
    logs = AgentLogRepository(svc.db).run(out["run_id"])
    assert [l["agent_name"] for l in logs] == AGENT_ORDER and all(l["duration_s"] >= 0 for l in logs)
    assert "## Limitations" in out["report"] and "not six independent AI models" in out["report"]


def test_works_without_llm_and_labels_it():
    svc = get_env()
    out = svc.orchestrator().run("Why did Ardent Motors warn about production?", "hybrid")
    assert "no LLM used" in out["answer"]["generation_method"]


def test_unanswerable_question_is_handled():
    svc = get_env()
    out = svc.orchestrator().run("How many employees does Tessera Materials have in Chile?", "hybrid")
    assert out["answer"]["sufficient_evidence"] is False
    ver = next(r for r in out["results"] if r["agent"] == "Verification Agent")
    assert "no claims" in ver["output"]["verdict"]


def test_failing_agent_is_contained_with_bounded_retries():
    svc = get_env()
    orch = svc.orchestrator()
    trend = orch.agents[2]
    calls = {"n": 0}
    def boom(state):
        calls["n"] += 1
        raise RuntimeError("simulated failure")
    trend.execute = boom
    out = orch.run("microcontroller shortage", "hybrid")
    r = next(x for x in out["results"] if x["agent"] == "Trend Detection Agent")
    assert r["status"] == "failed" and calls["n"] == 2 and r["attempts"] == 2          # one retry, no loops
    assert next(x for x in out["results"] if x["agent"] == "Reporting Agent")["status"] == "ok"


def test_caching_returns_same_research_without_recompute():
    svc = get_env()
    orch = svc.orchestrator()
    orch.run("gallium export controls", "hybrid")
    second = orch.run("gallium export controls", "hybrid")
    assert next(r for r in second["results"] if r["agent"] == "Research Agent")["from_cache"] is True


def test_verification_flags_unsupported_causal_claim():
    svc = get_env()
    orch = svc.orchestrator()
    state = {"question": "q", "mode": "hybrid", "run_id": "t1", "results": {}}
    res = svc.retrieval.retrieve("Ardent Motors production", "hybrid", 4)
    ans = svc.answers.generate("Ardent Motors production", res, use_llm=False)
    ans.text = "Ardent Motors halted production because aliens attacked the fab [C1]."
    state.update(retrieval=res, answer=ans, graph={"relationships": []})
    out = orch.agents[4].run(state)
    types = {i["type"] for i in out.output["issues"]}
    assert "unsupported_causal_claim" in types or "weak_support" in types


def test_agent_result_validation():
    assert raises(ValueError, AgentResult("a", "t", "bogus", "i").validate)
    assert raises(ValueError, AgentResult("a", "t", "ok", "i", evidence_refs=[1]).validate)  # type: ignore[list-item]


def test_empty_corpus_degrades_gracefully():
    svc, _ = fresh_env({}, process=False)
    out = svc.orchestrator().run("anything about chips", "graph")
    assert out["results"][0]["status"] in ("ok", "failed", "degraded")
