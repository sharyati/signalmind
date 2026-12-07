"""Entity extraction: gazetteer + patterns (always available) + spaCy NER (used automatically when installed).

Every mention records the method that produced it so downstream code and the UI never overstate certainty."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from nlp.domain_lexicon import Lexicon, default_lexicon
from nlp.entity_resolution import EntityResolver

_MONEY = re.compile(r"(?:US\$|\$|₹|€|£)\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:billion|million|trillion|bn|m|crore|lakh))?", re.I)
_QTY = re.compile(r"\b\d[\d,]*(?:\.\d+)?\s?(?:%|(?:percent|per cent|nm|wafers|units|containers|TEU|tonnes|tons|weeks|months|days)\b)", re.I)
_ORG_SUFFIX = re.compile(r"\b((?:[A-Z][\w&'-]+\s){1,3}(?:Inc|Corp|Corporation|Ltd|Limited|Co|Company|GmbH|Holdings|Group|Semiconductors?|Technologies|Systems|Microsystems|Electronics|Logistics|Materials))\b\.?")

_SPACY_MAP = {"ORG": "Organization", "GPE": "Location", "LOC": "Location", "PERSON": "Person", "PRODUCT": "Product"}

_NLP = None
_NLP_TRIED = False


def get_spacy():
    """Return a loaded spaCy pipeline or None (not installed / model missing). Cached."""
    global _NLP, _NLP_TRIED
    if not _NLP_TRIED:
        _NLP_TRIED = True
        try:
            import spacy  # type: ignore
            _NLP = spacy.load("en_core_web_sm", disable=["lemmatizer"])
        except Exception:
            _NLP = None
    return _NLP


def spacy_available() -> bool:
    return get_spacy() is not None


@dataclass
class Mention:
    surface: str
    entity_id: str | None
    entity_type: str
    start: int
    end: int
    method: str
    confidence: float

    def to_dict(self) -> dict:
        return asdict(self)


class EntityExtractor:
    def __init__(self, resolver: EntityResolver | None = None, lexicon: Lexicon | None = None, use_spacy: bool = True):
        self.lex = lexicon or default_lexicon()
        self.resolver = resolver or EntityResolver(self.lex)
        self.use_spacy = use_spacy

    def extract(self, text: str) -> list[Mention]:
        mentions: list[Mention] = []
        taken: list[tuple[int, int]] = []

        def free(s, e):
            return not any(s < te and e > ts for ts, te in taken)

        for s, e, surf, eid in self.lex.find(text):
            etype = self.resolver.entities[eid]["entity_type"]
            conf = 0.95 if len(surf) > 4 or surf.isupper() else 0.85
            self.resolver.resolve(surf, etype, gazetteer_id=eid)
            mentions.append(Mention(surf, eid, etype, s, e, "gazetteer", conf)); taken.append((s, e))

        nlp = get_spacy() if self.use_spacy else None
        if nlp is not None:
            for ent in nlp(text[:200000]).ents:
                etype = _SPACY_MAP.get(ent.label_)
                if not etype or not free(ent.start_char, ent.end_char) or len(ent.text.strip()) < 3:
                    continue
                if etype == "Organization" and _ORG_SUFFIX.search(ent.text):
                    etype = "Company"
                eid = self.resolver.resolve(ent.text.strip(), etype, method="spacy-ner")
                mentions.append(Mention(ent.text.strip(), eid, etype, ent.start_char, ent.end_char, "spacy-ner", 0.7))
                taken.append((ent.start_char, ent.end_char))
        else:
            for m in _ORG_SUFFIX.finditer(text):
                if free(m.start(), m.end()):
                    surf = m.group(1).strip()
                    first = surf.split()[0]
                    if first.lower() in {"the", "a", "an", "this", "that", "its", "their", "our", "and", "but"}:
                        surf = " ".join(surf.split()[1:])
                    if len(surf.split()) < 2:
                        continue
                    eid = self.resolver.resolve(surf, "Company", method="rule-suffix")
                    mentions.append(Mention(surf, eid, "Company", m.start(), m.end(), "rule-suffix", 0.5))
                    taken.append((m.start(), m.end()))
        mentions.sort(key=lambda x: x.start)
        return mentions

    @staticmethod
    def extract_quantities(text: str) -> list[dict]:
        out = [{"type": "Money", "surface": m.group(0), "start": m.start()} for m in _MONEY.finditer(text)]
        out += [{"type": "Quantity", "surface": m.group(0), "start": m.start()} for m in _QTY.finditer(text)]
        return sorted(out, key=lambda x: x["start"])
