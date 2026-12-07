"""Sentence-level relation extraction. A relation is emitted ONLY when an explicit lexical pattern supports it.
Co-occurrence alone never produces MANUFACTURES/SUPPLIES/AFFECTS/CAUSED_BY (only the weak CONNECTED_TO,
built later in graph_builder and clearly typed as association)."""
from __future__ import annotations

import re
from dataclasses import dataclass

from nlp.entity_extraction import Mention
from nlp.event_extraction import EventExtraction

ORG = {"Company", "Organization"}
THING = {"Component", "Product", "Material"}
_MFG = re.compile(r"\b(manufactur\w+|produc(?:e|es|ed|ing)|mak(?:e|es|ing)|fabricat\w+|builds?)\b")
_SUPPLY = re.compile(r"\b(supplies|supplied|supplying|to supply|will supply|provides?|provided|providing|delivers?|delivered|delivering|ships|shipped)\b")
_USE = re.compile(r"\b(us(?:e|es|ed|ing)|rel(?:y|ies|ied) on|depend\w* on|requires?|incorporat\w+|powered by|built with)\b")
_LOC = re.compile(r"\b(based|headquartered|located|situated) (in|at)\b")
_PASSIVE = re.compile(r"\b(supplied|manufactured|produced|made|fabricated) by\b")
_REPORT = re.compile(r"\b(said|says|reported|reports|warned|warns|announced|disclosed|noted|stated|told|confirmed|flagged|cautioned|acknowledged)\b")
_EXPERIENCE = re.compile(r"\b(fac(?:e|es|ed|ing)|experienc\w+|suffer\w*|endur\w*|grappl\w+|struggl\w+|battl\w+|contend\w+|saw|seeing)\b")
_AFFECT = re.compile(r"\b(affect\w*|impact\w*|hit|hits|hitting|hurt\w*|squeez\w+|weigh\w* on|disrupt\w*|threaten\w*|slow\w*|"
                     r"constrain\w*|hamper\w*|curb\w*|strain\w*|pressur\w+|stall\w*)\b")
_AFFECTED_BY = re.compile(r"\b(hit|affected|impacted|hurt|squeezed|constrained|slowed|hampered|strained|disrupted)\s+by\b")
_CAUSE_BACK = re.compile(r"\b(caused by|due to|because of|as a result of|resulting from|stemming from|attributed to|driven by|triggered by|owing to)\b")
_CAUSE_FWD = re.compile(r"\b(causing|caused|led to|leading to|resulting in|results in|triggering|triggered|prompting)\b")
AFFECT_TARGETS = {"Industry", "Company", "Organization", "Product", "Component", "Location", "Technology", "Material"}


@dataclass
class RelationCandidate:
    source_id: str
    edge_type: str
    target_id: str
    evidence: str
    confidence: float
    method: str


def extract_entity_relations(sentence: str, mentions: list[Mention]) -> list[RelationCandidate]:
    ms = [m for m in mentions if m.entity_id]
    out: list[RelationCandidate] = []
    for i, a in enumerate(ms):
        for b in ms[i + 1:i + 4]:
            if a.entity_id == b.entity_id:
                continue
            gap = sentence[a.end:b.start].lower()
            if len(gap) > 90 or ";" in gap:
                continue
            c = lambda t, s=a, o=b, conf=0.75: out.append(RelationCandidate(s.entity_id, t, o.entity_id, sentence, conf, "rule-verb-pattern"))
            if a.entity_type in ORG and b.entity_type in {"Component", "Product", "Material"} and _MFG.search(gap):
                c("MANUFACTURES")
            if a.entity_type in ORG and b.entity_type in (ORG | {"Industry"} | THING) and _SUPPLY.search(gap):
                c("SUPPLIES")
            if (a.entity_type in ORG | {"Product", "Industry"}) and b.entity_type in {"Component", "Technology", "Material"} and _USE.search(gap):
                c("USES")
            if a.entity_type in ORG and b.entity_type == "Location" and _LOC.search(gap):
                c("LOCATED_IN")
            pm = _PASSIVE.search(gap)
            if pm and a.entity_type in THING and b.entity_type in ORG:
                verb = pm.group(1)
                c("SUPPLIES" if verb == "supplied" else "MANUFACTURES", s=b, o=a)
    return out


def extract_event_relations(ee: EventExtraction) -> list[RelationCandidate]:
    ev, sent = ee.event, ee.sentence
    ts, te = ee.trigger
    out: list[RelationCandidate] = []
    for m in ee.mentions:
        if not m.entity_id:
            continue
        before, after = m.end <= ts, m.start >= te
        between = sent[m.end:ts].lower() if before else (sent[te:m.start].lower() if after else "")
        if len(between) > 130:
            between = ""
        if m.entity_type == "Location":
            out.append(RelationCandidate(ev.event_id, "OCCURS_IN", m.entity_id, sent, 0.55, "locative-mention-in-event-sentence"))
        else:
            out.append(RelationCandidate(m.entity_id, "PARTICIPATES_IN", ev.event_id, sent, 0.55, "entity-in-event-sentence"))
        if m.entity_type in ORG and before and _REPORT.search(between):
            out.append(RelationCandidate(m.entity_id, "REPORTS", ev.event_id, sent, 0.7, "reporting-verb-pattern"))
        if m.entity_type in ORG | {"Industry", "Location"} and before and _EXPERIENCE.search(between):
            out.append(RelationCandidate(m.entity_id, "EXPERIENCES", ev.event_id, sent, 0.7, "experience-verb-pattern"))
        if m.entity_type in AFFECT_TARGETS:
            if after and _AFFECT.search(between):
                out.append(RelationCandidate(ev.event_id, "AFFECTS", m.entity_id, sent, 0.7, "explicit-affect-verb"))
            elif before and _AFFECTED_BY.search(between):
                out.append(RelationCandidate(ev.event_id, "AFFECTS", m.entity_id, sent, 0.7, "explicit-affected-by"))
    return out


def extract_causal_links(ees: list[EventExtraction]) -> list[RelationCandidate]:
    """CAUSED_BY edges only when an explicit causal cue sits BETWEEN two event triggers of the same sentence."""
    out: list[RelationCandidate] = []
    ordered = sorted(ees, key=lambda x: x.trigger[0])
    for i, a in enumerate(ordered):
        for b in ordered[i + 1:]:
            if a.event.event_type == b.event.event_type:
                continue
            gap = a.sentence[a.trigger[1]:b.trigger[0]].lower()
            if len(gap) > 120:
                continue
            if _CAUSE_BACK.search(gap):      # "<effect a> due to <cause b>"
                out.append(RelationCandidate(a.event.event_id, "CAUSED_BY", b.event.event_id, a.sentence, 0.7, "explicit-causal-cue"))
            elif _CAUSE_FWD.search(gap):     # "<cause a> led to <effect b>"
                out.append(RelationCandidate(b.event.event_id, "CAUSED_BY", a.event.event_id, a.sentence, 0.7, "explicit-causal-cue"))
    return out
