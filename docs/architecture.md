# Architecture

SignalMind is a local-first pipeline with six layers. Everything runs on one machine; the only optional network use is a one-time model download that **you** trigger (embedding model, spaCy model, Ollama model).

```mermaid
flowchart LR
  subgraph L1[1 Ingestion]
    A[PDF / TXT / CSV / MD / HTML / pasted text] --> B[Registry + SHA-256 dedup]
    B --> C[Extract text + metadata]
  end
  subgraph L2[2 NLP]
    C --> D[Clean + sentence-aware chunks]
    D --> E[Entities: gazetteer + patterns + optional spaCy]
    E --> F[Entity resolution]
    D --> G[Events + relations rule-based, with provenance]
    D --> H[Embeddings]
  end
  subgraph L3[3 Storage]
    H --> V[(ChromaDB / NumPy vector store)]
    F --> S[(SQLite: docs, chunks, entities, events, relations, hypotheses, logs)]
    G --> S
    S --> K[Temporal knowledge graph NetworkX]
  end
  subgraph L4[4 Hybrid RAG]
    V --> R1[Vector]
    S --> R2[BM25]
    K --> R3[Graph traversal]
    R1 & R2 & R3 --> RR[RRF fusion + dedupe]
  end
  subgraph L5[5 Predictive intelligence]
    S --> T[De-duplicated time series]
    K --> T
    T --> Z[z-score + Isolation Forest + slope]
    Z --> SG[Signals: trend / anomaly / emerging]
    SG --> HY[Hypotheses + evidence-strength + contradictions]
  end
  subgraph L6[6 Agents]
    RR --> AG[Research → Graph → Trend → Analyst → Verification → Reporting]
    SG --> AG
    HY --> AG
  end
  AG --> UI[Streamlit UI]
  LLM[Ollama - optional] -.-> AG
  LLM -.-> HY
```

## Module map

| Layer | Package | Key files |
|---|---|---|
| Config/DB | `config.py`, `database/` | `sqlite_manager.py` (schema), repositories for documents, hypotheses, agent logs |
| Ingestion | `ingestion/` | loaders per format, `document_registry.py`, `document_deduplication.py`, `ingestion_pipeline.py` |
| NLP | `nlp/` | `text_cleaning`, `chunking`, `date_utils`, `domain_lexicon`, `entity_extraction`, `entity_resolution`, `event_extraction`, `relation_extraction`, `embeddings`, `topic_modeling`, `nlp_pipeline` |
| Retrieval | `retrieval/` | `vector_store`, `vector_retriever`, `bm25_retriever`, `hybrid_retriever`, `graph_retriever`, `retrieval_pipeline`, `citation_manager`, `answer_generator` |
| Graph | `knowledge_graph/` | `graph_schema`, `graph_builder`, `graph_metrics`, `temporal_graph`, `graph_explorer`, `entity_store` |
| LLM | `llm/` | `ollama_client`, `model_manager`, `prompt_templates`, `structured_output`, `fallback_generator` |
| Prediction | `prediction/` | `temporal_features`, `trend_analysis`, `anomaly_detection`, `emerging_signals`, `signal_explanations` |
| Intelligence | `intelligence/` | `hypothesis_engine`, `evidence_assessment`, `contradiction_analysis` |
| Agents | `agents/` | six agents + `orchestrator`, `base_agent`, `agent_schemas` |
| Evaluation | `evaluation/` | benchmark, metrics, answer evaluation, comparison runner, report |
| UI | `app.py`, `pages/`, `ui.py`, `visualization/` | nine pages |
| Glue | `services.py`, `reports_writer.py`, `scripts/` | wiring + full pipeline |

## Deviations from the original brief (and why)

* `retrieval/` holds the RAG code (the brief used both `rag/` and `retrieval/`); `answer_generator.py` lives there too.
* `intelligence/hypothesis_repository.py` re-exports `database/hypothesis_repository.py` (one implementation, both paths work).
* Added `nlp/date_utils.py`, `nlp/domain_lexicon.py`, `nlp/relation_extraction.py`, `services.py`, `ui.py`, `reports_writer.py` - needed to avoid duplicated logic.
* Two extra node types, **Industry** and **Material**, so `Event AFFECTS Industry` and raw-material supply chains can be expressed.
* Pydantic is not used: agents exchange validated dataclasses (`agents/agent_schemas.py`) - the brief allowed "or equivalent" and it removes a dependency.
* The multi-agent system is **six prompt-free software roles** with at most one optional LLM call (Analyst Agent); it is not six models.

## Graceful degradation

| Missing | Behaviour |
|---|---|
| Ollama / no model | Extractive, labelled answers; template hypotheses labelled "Template (non-LLM)" |
| sentence-transformers | LSA (TF-IDF + SVD) embeddings, labelled "fallback" everywhere |
| ChromaDB | NumPy/npz vector store with the same interface |
| spaCy | Gazetteer + suffix rules only (lower recall on unseen company names) |
| PyMuPDF | PDF files report a clear extraction error; other formats unaffected |
