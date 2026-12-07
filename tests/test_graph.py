from knowledge_graph.graph_builder import build_graph, load_graph, save_graph
from knowledge_graph.graph_explorer import find_paths, neighborhood
from knowledge_graph.graph_metrics import compute_metrics
from knowledge_graph.graph_schema import EDGE_RULES, EDGE_TYPES, validate_edge
from knowledge_graph.temporal_graph import filter_graph
from nlp.date_utils import find_dates
from nlp.entity_extraction import EntityExtractor
from nlp.entity_resolution import EntityResolver
from nlp.event_extraction import extract_events, find_triggers, is_abating
from tests.helpers import fresh_env, get_env
import networkx as nx


def test_alias_resolution_and_conservative_matching():
    r = EntityResolver()
    assert r.resolve("TSMC", "Company") == r.resolve("Taiwan Semiconductor Manufacturing Company", "Company")
    assert r.resolve("Helix Biotech", "Company") != r.resolve("Helix Microsystems", "Company")
    assert r.resolve("Acme Corp.", "Company") == r.resolve("Acme Corporation", "Company")


def test_entities_extracted_with_method():
    m = EntityExtractor(use_spacy=False).extract("NovaFab supplies microcontrollers to Ardent Motors in Penang.")
    ids = {x.entity_id for x in m}
    assert {"company:novafab-foundry", "component:microcontroller", "company:ardent-motors", "location:penang"} <= ids
    assert all(x.method for x in m)


def test_event_dates_unknown_not_invented_and_future_dates_ignored():
    ex = EntityExtractor(use_spacy=False)
    t = "A shortage of chips hit buyers."
    e = extract_events("D", "2026-03-01", "D-C0", t, ex.extract(t))[0].event
    assert e.event_date is None and e.date_precision == "unknown" and e.publication_date == "2026-03-01"
    t2 = "Lead times may ease by Q4 2026 after the shortage."
    e2 = extract_events("D", "2026-03-01", "D-C0", t2, ex.extract(t2))[0].event
    assert e2.event_date is None
    t3 = "An outage on 3 February halted production."
    assert extract_events("D", "2026-03-01", "D-C0", t3, [])[0].event.event_date == "2026-02-03"


def test_polarity_and_negation():
    assert is_abating("The shortage is easing") and not is_abating("delays could grow if supply does not improve")
    assert "shipping_disruption" in [t for t, _, _ in find_triggers("shipping delays at the port")] and "delay" not in [t for t, _, _ in find_triggers("shipping delays at the port")]


def test_date_parser_precision():
    d = {x["precision"]: x["iso"] for x in find_dates("On 12 February, in March 2026 and in Q2 2026.", "2026-03-01")}
    assert d == {"day": "2026-02-12", "month": "2026-03-01", "quarter": "2026-04-01"}


def test_every_edge_has_provenance_and_valid_types():
    G = get_env().graph()
    assert G.number_of_edges() > 100
    for u, v, d in G.edges(data=True):
        assert d["edge_type"] in EDGE_TYPES
        assert validate_edge(G.nodes[u]["node_type"], d["edge_type"], G.nodes[v]["node_type"])
        for k in ("source_document_id", "evidence_text", "extraction_confidence", "extraction_method", "event_timestamp", "timestamp_basis"):
            assert k in d
        assert d["evidence_text"] and d["source_document_id"] in G


def test_causal_edges_require_explicit_cue():
    G = get_env().graph()
    cues = ("caused", "because of", "due to", "as a result of", "resulting", "stemming", "attributed", "driven by", "triggered", "owing to", "led to", "leading to", "causing", "resulting in", "results in")
    causal = [d for _, _, d in G.edges(data=True) if d["edge_type"] == "CAUSED_BY"]
    assert causal and all(any(c in d["evidence_text"].lower() for c in cues) for d in causal)


def test_no_causal_edge_from_cooccurrence_only():
    svc, _ = fresh_env({"a.txt": "NovaFab reported a shortage of microcontrollers. Ardent Motors delayed production on 4 March 2026."})
    G = svc.graph()
    assert not [1 for _, _, d in G.edges(data=True) if d["edge_type"] == "CAUSED_BY"]


def test_graph_roundtrip_and_time_filter():
    svc = get_env(); G = svc.graph()
    save_graph(G, svc.paths.graph_file); G2 = load_graph(svc.paths.graph_file)
    assert (G.number_of_nodes(), G.number_of_edges()) == (G2.number_of_nodes(), G2.number_of_edges())
    H = filter_graph(G, date_from="2026-04-01", date_to="2026-04-30")
    assert 0 < H.number_of_edges() < G.number_of_edges()
    assert all("2026-04-01" <= d["event_timestamp"] <= "2026-04-30" for _, _, d in H.edges(data=True))


def test_metrics_with_disconnected_nodes_and_empty_graph():
    G = nx.MultiDiGraph(); G.add_node("a", node_type="Company", label="A"); G.add_node("b", node_type="Company", label="B")
    m = compute_metrics(G)
    assert len(m["table"]) == 2 and m["n_components"] == 2
    assert compute_metrics(nx.MultiDiGraph())["n_nodes"] == 0


def test_traversal_and_paths():
    G = get_env().graph()
    n = neighborhood(G, "company:novafab-foundry", 1, max_nodes=30)
    assert "company:novafab-foundry" in n and n.number_of_nodes() <= 30
    assert neighborhood(G, "no-such-node") .number_of_nodes() == 0
    paths = find_paths(G, "company:novafab-foundry", "company:ardent-motors", 3, 2, {"MENTIONS", "RELATED_TO"})
    assert paths and all(h["evidence"] for h in paths[0])
    assert find_paths(G, "company:novafab-foundry", "does-not-exist") == []


def test_document_without_entities_is_ok():
    svc, _ = fresh_env({"x.txt": "The weather was pleasant and the event was well attended."})
    assert svc.db.scalar("SELECT COUNT(*) FROM documents WHERE processing_status='processed'") == 1
