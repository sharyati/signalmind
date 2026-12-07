"""SQLite access layer. One connection, autocommit-per-statement, JSON helpers."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents(
  document_id TEXT PRIMARY KEY, document_title TEXT, source_name TEXT, source_type TEXT,
  publication_date TEXT, ingestion_date TEXT, document_category TEXT, author TEXT,
  file_path TEXT, document_hash TEXT UNIQUE, extraction_status TEXT, processing_status TEXT,
  source_url TEXT, is_synthetic INTEGER DEFAULT 0, error TEXT, n_pages INTEGER, n_chars INTEGER,
  text_path TEXT);
CREATE TABLE IF NOT EXISTS chunks(
  chunk_id TEXT PRIMARY KEY, document_id TEXT, chunk_index INTEGER, page INTEGER, section TEXT,
  text TEXT, text_hash TEXT, n_tokens INTEGER);
CREATE INDEX IF NOT EXISTS ix_chunks_doc ON chunks(document_id);
CREATE TABLE IF NOT EXISTS entities(
  entity_id TEXT PRIMARY KEY, canonical_name TEXT, entity_type TEXT, aliases TEXT, description TEXT, method TEXT);
CREATE TABLE IF NOT EXISTS mentions(
  id INTEGER PRIMARY KEY AUTOINCREMENT, document_id TEXT, chunk_id TEXT, entity_id TEXT,
  surface TEXT, start INTEGER, end INTEGER, method TEXT, confidence REAL);
CREATE INDEX IF NOT EXISTS ix_mentions_doc ON mentions(document_id);
CREATE INDEX IF NOT EXISTS ix_mentions_ent ON mentions(entity_id);
CREATE TABLE IF NOT EXISTS events(
  event_id TEXT PRIMARY KEY, event_type TEXT, event_description TEXT, involved_entities TEXT,
  event_date TEXT, date_precision TEXT, publication_date TEXT, document_id TEXT, chunk_id TEXT,
  supporting_text TEXT, polarity TEXT, extraction_confidence REAL, method TEXT);
CREATE INDEX IF NOT EXISTS ix_events_doc ON events(document_id);
CREATE TABLE IF NOT EXISTS relations(
  edge_id TEXT PRIMARY KEY, source_id TEXT, target_id TEXT, edge_type TEXT, document_id TEXT,
  chunk_id TEXT, evidence_text TEXT, event_timestamp TEXT, timestamp_basis TEXT,
  confidence REAL, method TEXT);
CREATE INDEX IF NOT EXISTS ix_rel_doc ON relations(document_id);
CREATE TABLE IF NOT EXISTS topics(topic_id TEXT PRIMARY KEY, label TEXT, keywords TEXT);
CREATE TABLE IF NOT EXISTS doc_topics(document_id TEXT, topic_id TEXT, score REAL);
CREATE TABLE IF NOT EXISTS signals(signal_id TEXT PRIMARY KEY, detected_at TEXT, payload TEXT);
CREATE TABLE IF NOT EXISTS hypotheses(
  hypothesis_id TEXT PRIMARY KEY, created_at TEXT, title TEXT, payload TEXT,
  evidence_strength REAL, status TEXT DEFAULT 'new', notes TEXT DEFAULT '');
CREATE TABLE IF NOT EXISTS agent_logs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, agent_name TEXT, task TEXT, input_summary TEXT,
  output_json TEXT, started_at TEXT, duration_s REAL, status TEXT, evidence_refs TEXT);
CREATE TABLE IF NOT EXISTS research_history(
  id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, question TEXT, mode TEXT, answer_json TEXT);
CREATE TABLE IF NOT EXISTS human_reviews(
  id INTEGER PRIMARY KEY AUTOINCREMENT, question_id TEXT, mode TEXT, rating INTEGER, notes TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
"""


class Database:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self.init_schema()

    def init_schema(self) -> None:
        with self._lock:
            self.conn.executescript(SCHEMA)
            self.conn.commit()

    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self.conn.execute(sql, tuple(params))
            self.conn.commit()
            return cur

    def executemany(self, sql: str, rows: Iterable[Iterable[Any]]) -> None:
        with self._lock:
            self.conn.executemany(sql, [tuple(r) for r in rows])
            self.conn.commit()

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, tuple(params)).fetchall()]

    def query_one(self, sql: str, params: Iterable[Any] = ()) -> dict | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def scalar(self, sql: str, params: Iterable[Any] = (), default=0):
        with self._lock:
            row = self.conn.execute(sql, tuple(params)).fetchone()
        return row[0] if row and row[0] is not None else default

    def set_meta(self, key: str, value: Any) -> None:
        self.execute("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", (key, json.dumps(value)))

    def get_meta(self, key: str, default=None):
        row = self.query_one("SELECT value FROM meta WHERE key=?", (key,))
        return json.loads(row["value"]) if row else default

    def clear_analysis_tables(self) -> None:
        """Wipe derived tables (not documents/hypotheses/logs) before a full re-analysis."""
        for t in ("chunks", "entities", "mentions", "events", "relations", "topics", "doc_topics", "signals"):
            self.execute(f"DELETE FROM {t}")

    def close(self) -> None:
        with self._lock:
            self.conn.close()


def dumps(obj: Any) -> str:
    return json.dumps(obj, default=str, ensure_ascii=False)


def loads(s: str | None, default=None):
    if not s:
        return default
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return default
