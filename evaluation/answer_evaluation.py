"""Deterministic answer-quality checks (no LLM judge). 'Faithfulness' here is a LEXICAL proxy: the share of answer sentences
whose content words are >= 50% present in the passage they cite. It catches invented content, not subtle misreadings -
use the human-review form for that."""
from __future__ import annotations

import re

from nlp.text_cleaning import split_sentences
from retrieval.citation_manager import CitationManager, content_tokens


def evaluate_answer(answer: dict, expected_keys_docs: set[str], phrases: list[str], answerable: bool, cm: CitationManager,
                    to_canonical: dict[str, str]) -> dict:
    refused = not answer["sufficient_evidence"]
    if not answerable:
        return {"correct_refusal": float(refused), "citation_coverage": float("nan"), "citation_validity": float("nan"), "citation_correctness": float("nan"),
                "completeness": float("nan"), "faithfulness": float("nan"), "unsupported_claim_rate": float("nan"), "false_refusal": float("nan")}
    if refused:
        return {"correct_refusal": float("nan"), "citation_coverage": 0.0, "citation_validity": float("nan"), "citation_correctness": float("nan"),
                "completeness": 0.0, "faithfulness": float("nan"), "unsupported_claim_rate": float("nan"), "false_refusal": 1.0}
    sents = split_sentences(answer["text"])
    cites = {c["label"]: c for c in answer["citations"]}
    covered = supported = 0
    for s in sents:
        marks = [m for m in CitationManager.markers(s) if m in cites]
        if marks:
            covered += 1
            toks = set(content_tokens(re.sub(r"\[C\d+\]", "", s)))
            cited = set(content_tokens(" ".join(cites[m]["excerpt"] for m in marks)))
            if toks and len(toks & cited) / len(toks) >= 0.5:
                supported += 1
    valid = [cm.is_valid(cm.build(c["label"], c["chunk_id"], c["excerpt"])) for c in answer["citations"] if cm.build(c["label"], c["chunk_id"], c["excerpt"])]
    relevant_cites = [to_canonical.get(c["document_id"], c["document_id"]) in expected_keys_docs for c in answer["citations"]]
    text = answer["text"].lower()
    n = max(1, len(sents))
    return {"correct_refusal": float("nan"), "citation_coverage": covered / n, "citation_validity": sum(valid) / len(valid) if valid else float("nan"),
            "citation_correctness": sum(relevant_cites) / len(relevant_cites) if relevant_cites else float("nan"),
            "completeness": sum(p.lower() in text for p in phrases) / len(phrases) if phrases else float("nan"),
            "faithfulness": supported / n, "unsupported_claim_rate": 1 - supported / n, "false_refusal": 0.0}
