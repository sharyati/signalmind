"""Structured, validated messages exchanged by agents (dataclasses + explicit validation; no external framework)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

STATUSES = ("ok", "degraded", "failed", "skipped")
AGENT_ORDER = ["Research Agent", "Knowledge Graph Agent", "Trend Detection Agent", "Analyst Agent", "Verification Agent", "Reporting Agent"]


@dataclass
class AgentResult:
    agent: str
    task: str
    status: str
    input_summary: str
    output: dict = field(default_factory=dict)
    evidence_refs: list[str] = field(default_factory=list)
    duration_s: float = 0.0
    started_at: str = ""
    error: str | None = None
    from_cache: bool = False
    attempts: int = 1

    def validate(self) -> "AgentResult":
        if self.status not in STATUSES:
            raise ValueError(f"invalid status {self.status!r}")
        if not isinstance(self.output, dict) or not isinstance(self.evidence_refs, list):
            raise ValueError("output must be a dict and evidence_refs a list")
        if any(not isinstance(x, str) for x in self.evidence_refs):
            raise ValueError("evidence_refs must be strings (chunk or document ids)")
        return self

    def to_dict(self) -> dict:
        return asdict(self)
