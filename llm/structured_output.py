"""Parse + validate JSON from small local models, which often wrap JSON in prose or code fences."""
from __future__ import annotations

import json
import re


def extract_json(text: str) -> dict | None:
    if not text:
        return None
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    for cand in (t, t[t.find("{"): t.rfind("}") + 1] if "{" in t else ""):
        try:
            obj = json.loads(cand)
            return obj if isinstance(obj, dict) else None
        except (json.JSONDecodeError, ValueError):
            continue
    return None


def validate_keys(obj: dict | None, required: dict[str, type]) -> bool:
    return bool(obj) and all(isinstance(obj.get(k), t) and obj.get(k) not in ("", None) for k, t in required.items())
