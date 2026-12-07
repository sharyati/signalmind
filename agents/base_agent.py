"""Shared plumbing: timing, bounded retries, caching, audit logging, graceful failure."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from agents.agent_schemas import AgentResult
from database.agent_log_repository import AgentLogRepository


@dataclass
class AgentContext:
    db: Any
    settings: Any
    retrieval: Any        # RetrievalPipeline
    answers: Any          # AnswerGenerator
    models: Any           # ModelManager
    get_graph: Any
    load_signals: Any
    hypotheses: Any       # HypothesisRepository
    cache: dict = field(default_factory=dict)


class BaseAgent:
    name = "Agent"
    task = ""
    max_retries = 1      # at most 2 attempts in total: no loops
    state_keys: tuple = ()   # shared-state keys stored with a cached result and restored on a cache hit

    def __init__(self, ctx: AgentContext):
        self.ctx = ctx
        self.logs = AgentLogRepository(ctx.db)

    def input_summary(self, state: dict) -> str:
        return f"question={state['question']!r}, mode={state['mode']}"

    def cache_key(self, state: dict) -> str | None:
        return None

    def execute(self, state: dict) -> tuple[dict, list[str]]:
        raise NotImplementedError

    def run(self, state: dict) -> AgentResult:
        started = datetime.now(timezone.utc).isoformat(timespec="seconds")
        t0 = time.perf_counter()
        key = self.cache_key(state)
        ck = hashlib.sha1(f"{self.name}|{key}".encode()).hexdigest() if key else None
        if ck and ck in self.ctx.cache:
            out, refs, saved = self.ctx.cache[ck]
            state.update(saved)
            res = AgentResult(self.name, self.task, "ok", self.input_summary(state), out, refs, time.perf_counter() - t0, started, from_cache=True)
        else:
            res, err = None, None
            for attempt in range(1, self.max_retries + 2):
                try:
                    out, refs = self.execute(state)
                    status = out.pop("_status", "ok")
                    res = AgentResult(self.name, self.task, status, self.input_summary(state), out, refs, 0.0, started, attempts=attempt)
                    if ck and status == "ok":
                        self.ctx.cache[ck] = (out, refs, {k: state[k] for k in self.state_keys if k in state})
                    break
                except Exception as exc:  # contained: the orchestrator decides how to continue
                    err = f"{type(exc).__name__}: {exc}"
            if res is None:
                res = AgentResult(self.name, self.task, "failed", self.input_summary(state), {}, [], 0.0, started, error=err, attempts=self.max_retries + 1)
            res.duration_s = round(time.perf_counter() - t0, 4)
        res.validate()
        self.logs.log(state["run_id"], self.name, self.task, res.input_summary, res.output if res.status != "failed" else {"error": res.error},
                      started, res.duration_s, res.status, res.evidence_refs)
        return res
