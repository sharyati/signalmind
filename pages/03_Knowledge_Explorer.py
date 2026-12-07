import pandas as pd
import streamlit as st

from knowledge_graph.graph_explorer import describe_edge, edges_of, find_paths, neighborhood
from knowledge_graph.graph_metrics import compute_metrics
from knowledge_graph.graph_schema import ENTITY_TYPES, EDGE_TYPES
from knowledge_graph.temporal_graph import edge_dates, filter_graph, monthly_snapshots
from ui import need_data, setup, show_document
from visualization.knowledge_graph_viz import graph_figure
from visualization.theme import show_df, show_fig, plotly_layout

svc = setup("Knowledge Explorer")
st.header("Knowledge Explorer")
G = svc.graph()
if not need_data(svc, "the graph") or G is None:
    st.stop()
metrics = compute_metrics(G)
table = metrics["table"]

with st.sidebar:
    st.markdown("### Graph filters")
    types = st.multiselect("Entity types", ENTITY_TYPES + ["Event"], default=ENTITY_TYPES + ["Event"])
    rels = st.multiselect("Relationship types", [e for e in EDGE_TYPES if e not in ("MENTIONS", "RELATED_TO")], default=[e for e in EDGE_TYPES if e not in ("MENTIONS", "RELATED_TO", "CONNECTED_TO", "PRECEDES")])
    dates = edge_dates(G)
    dr = st.select_slider("Date range", options=dates, value=(dates[0], dates[-1])) if len(dates) > 1 else (None, None)
    min_conf = st.slider("Minimum extraction confidence", 0.0, 1.0, 0.0, 0.05)
    depth = st.slider("Neighbourhood depth", 1, 3, 1)
    include_docs = st.checkbox("Show document nodes (MENTIONS)", value=False)

q = st.text_input("Search entity")
ents = table if not q else table[table.label.str.contains(q, case=False)]
if ents.empty:
    st.warning("No matching entity.")
    st.stop()
choice = st.selectbox("Entity", ents.entity_id.tolist(), format_func=lambda i: f"{G.nodes[i]['label']} ({G.nodes[i]['node_type']})")
et = set(rels) | ({"MENTIONS"} if include_docs else set())
H = filter_graph(G, node_types=set(types) | ({"Document"} if include_docs else set()), edge_types=et, date_from=dr[0], date_to=dr[1], min_confidence=min_conf)
if choice not in H:
    H.add_node(choice, **G.nodes[choice])
sub = neighborhood(H, choice, depth, max_nodes=70)
c1, c2 = st.columns([3, 2])
with c1:
    show_fig(st, graph_figure(sub, highlight=choice), "kg")
    st.caption(f"Showing {sub.number_of_nodes()} nodes / {sub.number_of_edges()} edges around the selected entity (never the whole graph). Dotted = association only; amber = explicit causal cue.")
with c2:
    row = table[table.entity_id == choice]
    if len(row):
        r = row.iloc[0]
        st.markdown(f"##### {r.label}")
        st.write({"type": r.type, "PageRank": round(r.pagerank, 4), "degree centrality": round(r.degree_centrality, 4), "betweenness": round(r.betweenness, 4),
                  "clustering": round(r.clustering, 3), "documents": int(r.document_frequency), "events": int(r.event_frequency), "relationships": int(r.relationship_count),
                  "community": int(r.community)})
st.subheader("Relationships and their evidence")
es = [e for e in edges_of(sub, choice, exclude={"MENTIONS"})]
if es:
    show_df(st, pd.DataFrame(es)[["source", "relation", "target", "kind", "timestamp", "confidence", "method", "document_id"]])
    pick = st.selectbox("Inspect evidence", range(len(es)), format_func=lambda i: f"{es[i]['source']} {es[i]['relation']} {es[i]['target']}")
    e = es[pick]
    st.markdown(f"<div class='sm-ev'>{e['evidence']}</div>", unsafe_allow_html=True)
    st.caption(f"{e['kind']} · timestamp basis: {e['timestamp_basis']} · doc {e['document_id']} · chunk {e['chunk_id']}")
    with st.expander("Open supporting document"):
        show_document(svc, e["document_id"], key="kgdoc")
else:
    st.info("No edges for this entity under the current filters.")
st.subheader("Connection between two entities")
other = st.selectbox("Find paths to…", [i for i in ents.entity_id.tolist() if i != choice] or [choice], format_func=lambda i: G.nodes[i]["label"])
for p in find_paths(G, choice, other, cutoff=3, max_paths=3, exclude_edge_types={"MENTIONS", "RELATED_TO"}):
    st.markdown("**Path** (each hop shows what the edge actually is - a path is not a causal chain)")
    for h in p:
        st.markdown(f"- {h['from_node']} —*{h['relation']}*→ {h['to_node']} · {h['kind']} · doc `{h['document_id']}`")
st.subheader("How the graph grew")
snap = monthly_snapshots(G)
if len(snap):
    import plotly.express as px
    show_fig(st, plotly_layout(px.line(snap, x="month", y=["edges", "nodes"], markers=True), 280, "Cumulative relationships (excluding MENTIONS/RELATED_TO)"), "snap")
st.subheader("Communities")
for c in metrics["communities"][:8]:
    st.caption(f"Community {c['id']} ({c['size']}): " + ", ".join(c["members"][:10]))
