"""Non-LLM generation. Everything produced here is explicitly labelled as extractive / template based."""
from __future__ import annotations

from nlp.text_cleaning import split_sentences
from retrieval.citation_manager import content_tokens

LABEL = "Extractive summary (no LLM used)"
TEMPLATE_LABEL = "Template (non-LLM)"


def extractive_answer(question: str, evidence: list[tuple[str, str, str]], max_sentences: int = 4) -> str:
    """Pick the sentences that share most content words with the question; keep the evidence marker on each."""
    q = set(content_tokens(question))
    cands = []
    for label, _meta, text in evidence:
        for i, s in enumerate(split_sentences(text)):
            overlap = len(q & set(content_tokens(s)))
            if overlap:
                cands.append((overlap, -int(label[1:]), -i, label, s))
    cands.sort(reverse=True)
    picked, seen = [], set()
    for _, _, _, label, s in cands:
        key = s.lower()[:80]
        if key in seen:
            continue
        seen.add(key); picked.append((label, s))
        if len(picked) >= max_sentences:
            break
    if not picked:
        return ""
    return " ".join(f"{s} [{label}]" for label, s in picked)
