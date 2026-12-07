"""Typed node / edge vocabulary for the temporal knowledge graph, plus edge validation rules."""
from __future__ import annotations

# Node types requested in the specification ...
CORE_NODE_TYPES = ["Organization", "Company", "Person", "Location", "Technology", "Component",
                   "Product", "Event", "Topic", "Document"]
# ... plus two needed to express "Event AFFECTS Industry" and raw-material supply chains.
EXTRA_NODE_TYPES = ["Industry", "Material"]
NODE_TYPES = CORE_NODE_TYPES + EXTRA_NODE_TYPES
ENTITY_TYPES = [t for t in NODE_TYPES if t not in ("Event", "Topic", "Document")]

EDGE_TYPES = ["MANUFACTURES", "USES", "SUPPLIES", "LOCATED_IN", "REPORTS", "EXPERIENCES", "AFFECTS",
              "CONNECTED_TO", "RELATED_TO", "MENTIONS", "PARTICIPATES_IN", "CAUSED_BY", "PRECEDES", "OCCURS_IN"]

_ORG = {"Company", "Organization"}
_ALL_ENT = set(ENTITY_TYPES)
_THINGS = {"Component", "Product", "Material", "Technology"}

# edge_type -> (allowed source types, allowed target types)
EDGE_RULES: dict[str, tuple[set[str], set[str]]] = {
    "MANUFACTURES": (_ORG, {"Component", "Product", "Material"}),
    "USES": (_ORG | {"Product", "Industry"}, _THINGS),
    "SUPPLIES": (_ORG, _ORG | {"Industry"} | _THINGS),
    "LOCATED_IN": (_ORG | {"Location", "Person"}, {"Location"}),
    "REPORTS": (_ORG | {"Document"}, {"Event"}),
    "EXPERIENCES": (_ORG | {"Location", "Industry"}, {"Event"}),
    "AFFECTS": ({"Event"}, _ALL_ENT),
    "CONNECTED_TO": (_ALL_ENT, _ALL_ENT),  # association only (co-occurrence), never causation
    "RELATED_TO": ({"Document", "Event", "Topic"} | _ALL_ENT, {"Topic"} | _ALL_ENT),
    "MENTIONS": ({"Document"}, _ALL_ENT),
    "PARTICIPATES_IN": (_ALL_ENT, {"Event"}),
    "CAUSED_BY": ({"Event"}, {"Event"} | _ALL_ENT),  # only with an explicit causal cue in the text
    "PRECEDES": ({"Event"}, {"Event"}),
    "OCCURS_IN": ({"Event"}, {"Location"}),
}

# Edge types that assert something stronger than association; used by verification/hypothesis code.
CAUSAL_EDGE_TYPES = {"CAUSED_BY"}
ASSOCIATION_EDGE_TYPES = {"CONNECTED_TO", "RELATED_TO", "MENTIONS", "PRECEDES"}

NODE_COLORS = {
    "Company": "#3dd6f5", "Organization": "#5b8def", "Person": "#f0a6ff", "Location": "#4ade9f", "Technology": "#9d8cff",
    "Component": "#7cc4ff", "Product": "#f2b84b", "Event": "#ff6b6b", "Topic": "#b9a7ff", "Document": "#7f8fae",
    "Industry": "#ff9f6b", "Material": "#38d9c0",
}


def validate_edge(source_type: str, edge_type: str, target_type: str) -> bool:
    rule = EDGE_RULES.get(edge_type)
    if not rule:
        return False
    return source_type in rule[0] and target_type in rule[1]
