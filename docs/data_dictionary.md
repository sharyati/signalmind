# Data dictionary (SQLite `data/signalmind.db`)

| Table | Key columns |
|---|---|
| `documents` | `document_id` (`DOC-` + first 10 hex of SHA-256), title, source_name, source_type, publication_date (ISO or NULL), ingestion_date, document_category, author, file_path, document_hash (UNIQUE), extraction_status (`pending/ok/no_text/failed`), processing_status (`pending/processed/failed/skipped`), source_url, is_synthetic, error, n_pages, n_chars, text_path |
| `chunks` | `chunk_id` (`<doc>-C000`), document_id, chunk_index, page, section, text, text_hash, n_tokens (word-count approximation) |
| `entities` | `entity_id` (`type:slug`), canonical_name, entity_type, aliases (JSON), description, method |
| `mentions` | document_id, chunk_id, entity_id, surface, start/end (offsets in the chunk text), method (`gazetteer/rule-suffix/spacy-ner`), confidence |
| `events` | `event_id` (`EVT-` + hash), event_type, event_description, involved_entities (JSON ids), event_date (NULL = unknown), date_precision (`day/month/quarter/unknown`), publication_date, document_id, chunk_id, supporting_text, polarity (`active/abating`), extraction_confidence, method (`rule-trigger[;hedged]`) |
| `relations` | `edge_id`, source_id, target_id, edge_type, document_id, chunk_id, evidence_text, event_timestamp, timestamp_basis (`event/publication/unknown`), confidence, method |
| `topics`, `doc_topics` | KMeans/TF-IDF document clusters with top terms |
| `signals` | `signal_id`, detected_at, payload JSON (series, evidence, explanation, classification) |
| `hypotheses` | `hypothesis_id`, title, payload JSON, evidence_strength, status (`new/accepted/rejected/inconclusive`), notes |
| `agent_logs` | run_id, agent_name, task, input_summary, output_json, started_at, duration_s, status, evidence_refs |
| `research_history`, `human_reviews`, `meta` | question history, 1-5 answer ratings, key/value run info |

Other files: `data/graphs/knowledge_graph.json` (NetworkX node-link), `data/embeddings/` (Chroma directory or `numpy_store.npz`, `embedding_cache.npz` or `lsa_model.pkl`), `data/processed/<doc>.json` (extracted pages + metadata), `data/exports/evaluation_*.{json,csv}`.

Signal object fields: `signal_id, signal_type, classification, subject(_label), detection_date, previous_frequency, current_frequency, pct_change, zscore, anomaly_score, slope, date_basis, n_docs_recent, n_sources_recent, related_documents, related_entities, evidence[{chunk_id, document_id, date, text}], explanation, series, first_detected, last_detected, active_now`.
