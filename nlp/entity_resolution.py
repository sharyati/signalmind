"""Conservative entity resolution.

Rules (in order):
 1. Gazetteer alias -> canonical entity (TSMC == Taiwan Semiconductor Manufacturing Company).
 2. Otherwise normalise the surface (lower-case, strip legal suffixes / punctuation); two surfaces merge only when
    their normalised forms are IDENTICAL and the types agree, or when one is exactly the initialism of the other
    (same type) and the initialism has >= 3 letters.
 Nothing is merged on fuzzy string similarity, so 'Helix Microsystems' and 'Helix Biotech' stay separate."""
from __future__ import annotations

import re

from nlp.domain_lexicon import Lexicon, default_lexicon, make_entity_id

_SUFFIX = re.compile(r"\b(inc|incorporated|corp|corporation|ltd|limited|co|company|llc|plc|gmbh|ag|sa|group|holdings?)\b\.?", re.I)


def normalize_surface(s: str) -> str:
    s = re.sub(r"[^\w\s&-]", " ", s.lower())
    s = _SUFFIX.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def initialism(s: str) -> str:
    return "".join(w[0] for w in normalize_surface(s).split() if w).upper()


class EntityResolver:
    def __init__(self, lexicon: Lexicon | None = None):
        self.lex = lexicon or default_lexicon()
        self.entities: dict[str, dict] = {eid: {**e, "aliases": set(e["aliases"]), "method": "gazetteer"}
                                          for eid, e in self.lex.by_id.items()}
        self._norm_index: dict[tuple[str, str], str] = {}
        for eid, e in self.entities.items():
            self._norm_index[(e["entity_type"], normalize_surface(e["canonical_name"]))] = eid
            for al in e["aliases"]:
                self._norm_index[(e["entity_type"], normalize_surface(al))] = eid
        self.used: set[str] = set()

    def resolve(self, surface: str, entity_type: str, gazetteer_id: str | None = None, method: str = "rule") -> str:
        if gazetteer_id:
            self.entities[gazetteer_id]["aliases"].add(surface)
            self.used.add(gazetteer_id)
            return gazetteer_id
        norm = normalize_surface(surface)
        key = (entity_type, norm)
        if key in self._norm_index:
            eid = self._norm_index[key]
        else:
            eid = None
            if len(norm) >= 3 and " " not in norm:  # candidate initialism, e.g. "tsmc"
                for (t, n), cand in self._norm_index.items():
                    if t == entity_type and " " in n and initialism(n).lower() == norm and len(norm) >= 3:
                        eid = cand
                        break
            if eid is None:
                eid = make_entity_id(entity_type, surface)
                self.entities.setdefault(eid, {"entity_id": eid, "canonical_name": surface.strip(), "entity_type": entity_type,
                                               "aliases": {surface.strip()}, "description": "", "method": method})
            self._norm_index[key] = eid
        self.entities[eid]["aliases"].add(surface.strip())
        self.used.add(eid)
        return eid

    def export(self, only_used: bool = True) -> list[dict]:
        rows = []
        for eid, e in self.entities.items():
            if only_used and eid not in self.used:
                continue
            rows.append({**e, "aliases": sorted(e["aliases"])})
        return rows
