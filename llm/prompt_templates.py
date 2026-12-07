"""Prompt templates. All of them force evidence-grounded answers with [C#] markers that map to stored chunks."""
from __future__ import annotations

GROUNDING_RULES = (
    "You are a careful research analyst. Use ONLY the numbered evidence passages supplied. "
    "Cite every factual sentence with its passage marker, e.g. [C2]. Never cite a marker that was not supplied. "
    "If the evidence does not answer the question, reply exactly: INSUFFICIENT EVIDENCE. "
    "Do not invent companies, numbers, dates or causes. Do not state that something caused something else unless a passage "
    "explicitly says so; otherwise describe it as 'reported alongside' or 'associated with'. "
    "Mention when passages disagree. Keep the answer under 180 words.")

SYSTEM_ANSWER = GROUNDING_RULES


def evidence_block(evidence: list[tuple[str, str, str]]) -> str:
    return "\n\n".join(f"[{label}] ({meta})\n{text}" for label, meta, text in evidence)


def answer_prompt(question: str, evidence: list[tuple[str, str, str]], graph_facts: list[str]) -> str:
    facts = "\n".join(f"- {f}" for f in graph_facts[:12]) or "- (none)"
    return (f"QUESTION: {question}\n\nEVIDENCE PASSAGES:\n{evidence_block(evidence)}\n\n"
            f"KNOWLEDGE-GRAPH FACTS (each is a relationship extracted from the passages above, not an inference):\n{facts}\n\n"
            "Write the answer now.")


SYSTEM_HYPOTHESIS = (
    "You write cautious research hypotheses for analysts. A hypothesis is NOT a prediction or a verified fact. "
    "Respond with JSON only: {\"title\": str (max 14 words), \"description\": str (max 90 words)}. "
    "Use only the entities and statements in the evidence JSON. Use hedged wording (suggests, may, reported). "
    "Never claim causation unless the evidence says 'causal_link_reported': true.")


def hypothesis_prompt(payload_json: str) -> str:
    return f"EVIDENCE JSON:\n{payload_json}\n\nReturn the JSON object."


SYSTEM_VERIFY = (
    "You verify claims against evidence. For each claim answer SUPPORTED, PARTIAL or UNSUPPORTED using only the passages. "
    "Respond as JSON: {\"verdicts\": [{\"claim\": str, \"verdict\": str, \"reason\": str}]}.")

SYSTEM_SYNTHESIS = (
    "Summarise how the evidence passages relate to each other for an analyst. Cite passages as [C#]. "
    "Separate agreement from disagreement. Do not speculate beyond the passages. Max 150 words.")
