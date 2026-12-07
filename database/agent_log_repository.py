"""Audit log for multi-agent runs."""
from __future__ import annotations

from database.sqlite_manager import Database, dumps, loads


class AgentLogRepository:
    def __init__(self, db: Database):
        self.db = db

    def log(self, run_id: str, agent_name: str, task: str, input_summary: str, output: dict, started_at: str,
            duration_s: float, status: str, evidence_refs: list[str]) -> None:
        self.db.execute(
            "INSERT INTO agent_logs(run_id, agent_name, task, input_summary, output_json, started_at, duration_s, status, evidence_refs) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (run_id, agent_name, task, input_summary[:500], dumps(output)[:20000], started_at, round(duration_s, 4), status,
             dumps(evidence_refs)))

    def run(self, run_id: str) -> list[dict]:
        rows = self.db.query("SELECT * FROM agent_logs WHERE run_id=? ORDER BY id", (run_id,))
        for r in rows:
            r["output"] = loads(r.pop("output_json"), {})
            r["evidence_refs"] = loads(r["evidence_refs"], [])
        return rows

    def recent_runs(self, n: int = 20) -> list[dict]:
        return self.db.query("SELECT run_id, MIN(started_at) AS started_at, COUNT(*) AS steps FROM agent_logs "
                             "GROUP BY run_id ORDER BY MIN(id) DESC LIMIT ?", (n,))
