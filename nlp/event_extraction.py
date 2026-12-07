"""Rule-based event extraction (shortages, delays, disruptions, price rises, expansions, export controls, ...).

Design choices (see docs/methodology.md):
  * one event per (sentence, event type); spans nested in a higher-priority trigger are dropped
    ("shipping delays" is a shipping_disruption, not also a generic delay);
  * event_date is ONLY a date written in the same sentence and not later than the publication date;
    otherwise it is None ("unknown"). Publication date is stored separately and never copied into event_date;
  * polarity: 'abating' when easing/resolution language is present, else 'active' -> used by contradiction analysis;
  * extraction confidence is a transparent additive heuristic, not a probability."""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from datetime import timedelta

from nlp.date_utils import find_dates, to_date
from nlp.entity_extraction import Mention
from nlp.text_cleaning import sentence_spans

TRIGGERS: dict[str, list[str]] = {
    "shipping_disruption": [r"\bport congestion\b", r"\bcongested ports?\b", r"\bshipping (?:delays?|disruptions?|bottlenecks?)\b",
                            r"\bcontainer shortages?\b", r"\bvessels? (?:were |was |are )?(?:rerouted|diverted)\b", r"\bre-?rout(?:e|es|ed|ing)\b",
                            r"\bport strikes?\b", r"\bstrike at\b.{0,30}\bport\b", r"\bfreight (?:disruptions?|bottlenecks?)\b",
                            r"\bblockage\b", r"\bcanal closure\b", r"\bberth(?:ing)? delays?\b", r"\bfreight rates? (?:rose|jumped|surged|climbed|increased)\b"],
    "export_restriction": [r"\bexport (?:controls?|restrictions?|bans?|licen[sc]ing|licen[sc]es?|curbs?)\b", r"\bexport-control\b",
                           r"\bsanctions?\b", r"\bembargo\b", r"\blicen[sc]e requirements?\b", r"\btariffs?\b"],
    "production_disruption": [r"\b(?:halt(?:ed|s)?|suspend(?:ed|s)?|stopp(?:ed|ing)|idl(?:ed|ing))\b.{0,40}\b(?:production|output|lines?|operations|fab)\b",
                              r"\bproduction (?:halt|stoppage|outage|disruption|cuts?)\b", r"\boutage\b", r"\bshut ?downs?\b",
                              r"\bequipment (?:failure|fault|outage)\b", r"\bcut(?:ting|s)? (?:its )?(?:output|production)\b",
                              r"\bcurtail(?:ed|s|ing)? (?:its )?(?:output|production)\b"],
    "factory_expansion": [r"\bnew (?:fab|fabs|factory|plant|facility|foundry)\b",
                          r"\b(?:build|building|builds|construct|constructing|expand|expanding|expands|break ground)\b.{0,40}\b(?:fab|factory|plant|facility|foundry)\b",
                          r"\bgroundbreaking\b", r"\bfab expansion\b", r"\bcapacity expansion\b"],
    "shortage": [r"\bshortages?\b", r"\bsupply (?:crunch|squeeze|constraints?)\b", r"\bsupply is (?:tight|constrained)\b",
                 r"\bin short supply\b", r"\bundersupply\b", r"\bsold out\b", r"\bstock-?outs?\b"],
    "price_increase": [r"\bprices? (?:rose|rise|rises|jumped|surged|climbed|increased|increase)\b", r"\bprice (?:increases?|hikes?|surges?)\b",
                       r"\b(?:costs?|pricing) (?:rose|rise|surged|climbed|increased)\b", r"\bsurcharges?\b", r"\bmore expensive\b",
                       r"\bcost increases?\b"],
    "delay": [r"\bdelay(?:s|ed|ing)?\b", r"\bpostponed?\b", r"\bpushed back\b", r"\bbacklogs?\b", r"\blonger lead times?\b",
              r"\blead times? (?:have |has )?(?:stretched|lengthened|extended)\b", r"\bbehind schedule\b"],
    "capacity_change": [r"\bcapacity\b.{0,30}\b(?:increase|decrease|rise|fall|cut|ramp|tight|constraint|utili[sz]ation|expanded?|reduced)\b",
                        r"\b(?:ramp(?:ing|s)?) up\b", r"\bwafer starts\b", r"\butili[sz]ation rates?\b"],
    "investment": [r"\binvest(?:s|ed|ing|ment|ments)?\b", r"\bcommit(?:s|ted)?\b.{0,30}\b(?:billion|million)\b", r"\bsubsid(?:y|ies)\b",
                   r"\bfunding\b", r"\bpledg(?:e|es|ed)\b"],
}
PRIORITY = list(TRIGGERS)  # dict order == priority order
_RX = {t: [re.compile(p, re.I) for p in pats] for t, pats in TRIGGERS.items()}
LABEL = {t: t.replace("_", " ") for t in TRIGGERS}
PROBLEM_TYPES = {"shortage", "delay", "production_disruption", "price_increase", "shipping_disruption", "export_restriction"}
ABATING = re.compile(r"\b(eas(?:e|es|ed|ing)|alleviat\w+|resolv\w+|recover\w+|normali[sz]\w+|stabili[sz]\w+|improv\w+|"
                     r"lifted|ended|resum\w+|restored|returned to (?:normal|full)|"
                     r"no (?:significant|major|material|broad|signs? of|evidence of|further|longer)|fell|fall(?:en|s|ing)?|declin\w+|subsid\w+|moderat\w+)\b", re.I)
_NEG_BEFORE = re.compile(r"\b(not|no|never|unless|without|fails? to|failed to|n't)\W+(?:\w+\W+){0,2}$", re.I)


def is_abating(sentence: str) -> bool:
    """True when the sentence uses easing/resolution language that is not itself negated ('does not improve' is NOT abating)."""
    for m in ABATING.finditer(sentence):
        if m.group(0).lower().startswith("no "):
            return True
        if not _NEG_BEFORE.search(sentence[max(0, m.start() - 30): m.start()]):
            return True
    return False


HEDGE = re.compile(r"\b(expected to|could|may|might|forecast\w*|projected|plans? to|aims? to|likely to|anticipate\w*|if)\b", re.I)


@dataclass
class Event:
    event_id: str
    event_type: str
    event_description: str
    involved_entities: list[str]
    event_date: str | None
    date_precision: str  # day | month | quarter | unknown
    publication_date: str | None
    document_id: str
    chunk_id: str
    supporting_text: str
    polarity: str  # active | abating
    extraction_confidence: float
    method: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EventExtraction:
    """An event plus the sentence-level context needed for relation extraction (not persisted)."""
    event: Event
    sentence: str
    trigger: tuple[int, int]
    mentions: list[Mention] = field(default_factory=list)  # offsets relative to the sentence


def find_triggers(sentence: str) -> list[tuple[str, int, int]]:
    """Return at most one trigger per event type. A match nested inside a span of a higher-priority type is dropped."""
    seen: list[tuple[str, int, int]] = []     # every matched span (even ones not accepted) for containment tests
    accepted: dict[str, tuple[int, int]] = {}
    for t in PRIORITY:
        for rx in _RX[t]:
            for m in rx.finditer(sentence):
                s, e = m.span()
                nested = any(at != t and s >= a_s and e <= a_e for at, a_s, a_e in seen)
                seen.append((t, s, e))
                if not nested and t not in accepted:
                    accepted[t] = (s, e)
    return sorted(((t, s, e) for t, (s, e) in accepted.items()), key=lambda x: x[1])


def extract_events(document_id: str, publication_date: str | None, chunk_id: str, chunk_text: str,
                   chunk_mentions: list[Mention]) -> list[EventExtraction]:
    pub = to_date(publication_date)
    out: list[EventExtraction] = []
    for sent, s0, s1 in sentence_spans(chunk_text):
        triggers = find_triggers(sent)
        if not triggers:
            continue
        sm = [Mention(m.surface, m.entity_id, m.entity_type, m.start - s0, m.end - s0, m.method, m.confidence)
              for m in chunk_mentions if m.start >= s0 and m.end <= s1]
        ent_ids = sorted({m.entity_id for m in sm if m.entity_id})
        date_iso, precision = None, "unknown"
        for d in find_dates(sent, ref_date=pub):
            dd = to_date(d["iso"])
            if pub is None or dd <= pub + timedelta(days=1):  # forward-looking dates are not event dates
                date_iso, precision = d["iso"], d["precision"]
                break
        for etype, ts, te in triggers:
            polarity = "abating" if etype in PROBLEM_TYPES and is_abating(sent) else "active"
            hedged = bool(HEDGE.search(sent))
            conf = 0.5 + (0.15 if sm else 0) + (0.1 if len(ent_ids) >= 2 else 0) + (0.1 if date_iso else 0) \
                + (0.05 if te - ts > 12 else 0) - (0.1 if hedged else 0)
            eid = "EVT-" + hashlib.sha1(f"{document_id}|{sent}|{etype}".encode()).hexdigest()[:10]
            ev = Event(eid, etype, f"{LABEL[etype].capitalize()}: {sent[:220]}", ent_ids, date_iso, precision, publication_date,
                       document_id, chunk_id, sent, polarity, round(min(conf, 0.95), 2),
                       "rule-trigger" + (";hedged" if hedged else ""))
            out.append(EventExtraction(ev, sent, (ts, te), sm))
    return out
