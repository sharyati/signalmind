# Knowledge graph design

**Library:** NetworkX `MultiDiGraph` (parallel edges allowed, one per piece of evidence). Persisted as node-link JSON (`data/graphs/knowledge_graph.json`) and always rebuildable from SQLite.

**Nodes:** Organization, Company, Person, Location, Technology, Component, Product, Event, Topic, Document (+ Industry, Material). Entity nodes carry `label`, `aliases`; Event nodes carry `event_type, event_date, publication_date, polarity, confidence`; Document nodes carry `publication_date, source, synthetic`.

**Edges:** MANUFACTURES, USES, SUPPLIES, LOCATED_IN, REPORTS, EXPERIENCES, AFFECTS, CONNECTED_TO, RELATED_TO, MENTIONS, PARTICIPATES_IN, CAUSED_BY, PRECEDES, OCCURS_IN. `graph_schema.EDGE_RULES` states which node types each edge may connect; invalid edges are dropped and counted.

**Provenance on every edge:** `source_document_id, chunk_id, evidence_text, event_timestamp, timestamp_basis, extraction_confidence, extraction_method`.

| Class | Edges | Meaning |
|---|---|---|
| Reported relationship | MANUFACTURES, SUPPLIES, USES, LOCATED_IN, REPORTS, EXPERIENCES, AFFECTS | explicit verb pattern in the evidence sentence |
| Explicit causal claim | CAUSED_BY | causal cue between two event triggers ("due to", "led to"…) - the *text* claims it; SignalMind does not verify it |
| Association only | CONNECTED_TO, PARTICIPATES_IN, OCCURS_IN, MENTIONS, RELATED_TO, PRECEDES | co-occurrence, membership, temporal order or topic cluster - never evidence of causation |

**Temporal views:** an edge's time is its event date when stated, otherwise its document's publication date (basis recorded); undated edges are excluded from any date-bounded view (`temporal_graph.filter_graph`, `monthly_snapshots`, `first_seen_edges`).

**Metrics** (`graph_metrics.py`, entity+event projection without documents/topics): degree centrality, betweenness (sampled above 300 nodes), PageRank, clustering coefficient, connected components, greedy-modularity communities, relationship count, document and event frequency.

**Why NetworkX:** zero infrastructure, in-memory speed for thousands of nodes, rich algorithms, easy serialisation. It would be replaced by a graph database only at millions of edges or for multi-user concurrent writes.
