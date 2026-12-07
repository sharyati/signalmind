"""Fixed-order workflow: Research -> Graph -> Trend -> Analyst -> Verification -> Reporting.
No loops: each agent runs at most twice (one retry). A failing agent is recorded; later agents continue with degraded input,
except when the Research Agent fails (nothing to analyse)."""
from __future__ import annotations

import uuid

from agents.agent_schemas import AGENT_ORDER, AgentResult
from agents.analyst_agent import AnalystAgent
from agents.base_agent import AgentContext
from agents.graph_agent import GraphAgent
from agents.reporting_agent import ReportingAgent
from agents.research_agent import ResearchAgent
from agents.trend_agent import TrendAgent
from agents.verification_agent import VerificationAgent
from database.agent_log_repository import AgentLogRepository


class Orchestrator:
    def __init__(self, ctx: AgentContext):
        self.ctx = ctx
        self.agents = [ResearchAgent(ctx), GraphAgent(ctx), TrendAgent(ctx), AnalystAgent(ctx), VerificationAgent(ctx), ReportingAgent(ctx)]
        self.logs = AgentLogRepository(ctx.db)

    def run(self, question: str, mode: str = "graph", progress=None) -> dict:
        state = {"question": question.strip(), "mode": mode, "run_id": uuid.uuid4().hex[:10], "results": {}}
        if not state["question"]:
            raise ValueError("Question is empty.")
        for i, agent in enumerate(self.agents):
            if progress:
                progress(i / len(self.agents), f"{agent.name} working…")
            needs = {"Knowledge Graph Agent": "retrieval", "Trend Detection Agent": "retrieval", "Analyst Agent": "retrieval", "Verification Agent": "answer"}
            if agent.name in needs and needs[agent.name] not in state:
                res = AgentResult(agent.name, agent.task, "skipped", agent.input_summary(state), {"note": f"Skipped: upstream output '{needs[agent.name]}' missing."}).validate()
                self.logs.log(state["run_id"], agent.name, agent.task, res.input_summary, res.output, "", 0.0, "skipped", [])
            elif agent.name == "Reporting Agent" and "answer" not in state:
                res = AgentResult(agent.name, agent.task, "skipped", agent.input_summary(state), {"note": "No answer available to report."}).validate()
                self.logs.log(state["run_id"], agent.name, agent.task, res.input_summary, res.output, "", 0.0, "skipped", [])
            else:
                res = agent.run(state)
            state["results"][agent.name] = res
        if progress:
            progress(1.0, "Done")
        ans = state.get("answer")
        return {"run_id": state["run_id"], "question": state["question"], "mode": mode,
                "results": [state["results"][n].to_dict() for n in AGENT_ORDER if n in state["results"]],
                "answer": ans.to_dict() if ans else None, "report": state.get("report", "")}
