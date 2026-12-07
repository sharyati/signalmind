"""40-question benchmark built on the synthetic corpus. Ground truth comes from the generator's ground_truth.json (document tags),
not from any model: expected documents are defined by explicit tag selectors, expected evidence by literal phrases.
Syndicated copies (dup_of) are never 'expected'; retrieving a copy counts as retrieving its original."""
from __future__ import annotations

import json
from pathlib import Path


def load_truth(sample_dir: str | Path) -> dict:
    return json.loads((Path(sample_dir) / "ground_truth.json").read_text())


def _sel(truth: dict, all_=(), any_=(), keys=None, month=None) -> list[str]:
    out = []
    for d in truth["docs"]:
        if d["dup_of"]:
            continue
        if keys is not None:
            if d["key"] in keys:
                out.append(d["key"])
            continue
        t = set(d["tags"])
        if all_ and not set(all_) <= t:
            continue
        if any_ and not (set(any_) & t):
            continue
        if month and not d["date"].startswith(month):
            continue
        out.append(d["key"])
    return out


# (id, type, question, selector kwargs, evidence phrases)
SPEC = [
    ("F01", "factual", "What caused the production halt at NovaFab Foundry's Hsinchu fab?", dict(keys=["s1_02"]), ["equipment outage"]),
    ("F02", "factual", "When did the equipment outage occur at NovaFab's Hsinchu fab?", dict(keys=["s1_02"]), ["3 february"]),
    ("F03", "factual", "What export controls did the Trade Control Authority announce on 1 April?", dict(keys=["s3_01"]), ["export licence requirements"]),
    ("F04", "factual", "Which company announced a new fab in Arizona?", dict(keys=["s4_01"]), ["new fab in arizona"]),
    ("F05", "factual", "How much will Helix Microsystems invest in its Dresden facility?", dict(keys=["s4_02"]), ["$4 billion"]),
    ("F06", "factual", "How much did gallium prices surge according to Tessera Materials?", dict(keys=["s3_04"]), ["45 percent"]),
    ("F07", "factual", "What happened at the Rotterdam port on 2 March?", dict(keys=["s2_01"]), ["strike at the rotterdam port"]),
    ("F08", "factual", "How much did Lumen Assembly cut production at its Penang plant in May?", dict(keys=["s1_15"]), ["20 percent"]),
    ("M01", "multi-document", "Which reports describe microcontroller lead times lengthening?", dict(keys=["s1_04", "s1_06", "s1_02"]), ["lead times"]),
    ("M02", "multi-document", "Which reports mention price increases for microcontrollers or power management chips?", dict(keys=["s1_07", "s1_10", "s1_11", "s1_16"]), ["price"]),
    ("M03", "multi-document", "Which companies reported product delays because of the chip shortage?", dict(keys=["s1_05", "s1_06", "s1_08", "s1_10", "s1_15", "s1_16"]), ["delay"]),
    ("M04", "multi-document", "What reports describe port congestion or container shortages affecting shipping?", dict(keys=["s2_01", "s2_02", "s2_03", "s2_04", "s2_05", "s2_08"]), ["congestion"]),
    ("M05", "multi-document", "Which documents discuss freight rate increases or surcharges?", dict(keys=["s2_02", "s2_04", "s2_07", "s2_09"]), ["freight rates"]),
    ("M06", "multi-document", "What new chip fabrication investments were announced this year?", dict(all_=["s4", "expansion"]), ["fab"]),
    ("M07", "multi-document", "Which reports discuss gallium export controls and their effects?", dict(all_=["s3", "gallium"]), ["gallium"]),
    ("M08", "multi-document", "Which sources reported on Ardent Motors production problems?", dict(keys=["s1_05", "s1_08", "s1_14", "s1_16"]), ["ardent"]),
    ("E01", "entity-relationship", "Which company supplies gallium to Aurelia Semiconductor and Helix Microsystems?", dict(keys=["s3_02"]), ["tessera"]),
    ("E02", "entity-relationship", "What does Kestrel Industrial rely on NovaFab Foundry for?", dict(keys=["s1_06"]), ["microcontrollers from novafab"]),
    ("E03", "entity-relationship", "Which companies are connected to NovaFab Foundry's output problems?", dict(all_=["novafab"], any_=["outage", "shortage"]), ["novafab"]),
    ("E04", "entity-relationship", "Which firm will supply alternative microcontrollers to Ardent Motors?", dict(keys=["s1_14", "s4_05"]), ["helix"]),
    ("E05", "entity-relationship", "Which company assembles Zephyr Devices' handsets in Penang?", dict(keys=["s1_10"]), ["lumen assembly"]),
    ("E06", "entity-relationship", "Who supplies assembled boards to Zephyr Devices?", dict(keys=["s0_05"]), ["assembled boards"]),
    ("T01", "temporal", "How did microcontroller lead times change between February and June?", dict(keys=["s1_04", "s1_18"]), ["lead times"]),
    ("T02", "temporal", "How did Rotterdam port congestion develop from March to June?", dict(keys=["s2_01", "s2_02", "s2_08", "s2_10"]), ["rotterdam"]),
    ("T03", "temporal", "When did NovaFab restore full output?", dict(keys=["s4_08", "s1_17"]), ["full"]),
    ("T04", "temporal", "What happened to gallium export licensing in June?", dict(keys=["s3_06", "s3_07"]), ["gallium"]),
    ("T05", "temporal", "What did analysts report about power management chips in March?", dict(keys=["s1_07"]), ["power management chips"]),
    ("X01", "cross-document", "Which industries might be affected if microcontroller shortages continue?", dict(keys=["s1_03", "s1_08", "s1_16", "s1_07"]), ["automotive"]),
    ("X02", "cross-document", "How did shipping disruption affect the microcontroller shortage?", dict(keys=["s2_06", "s2_07", "s2_03"]), ["shipping"]),
    ("X03", "cross-document", "How are export controls on gallium connected to costs for power chips?", dict(keys=["s3_03", "s3_02", "s3_04"]), ["gallium"]),
    ("X04", "cross-document", "What links the NovaFab outage to delays at Zephyr Devices and Lumen Assembly?", dict(keys=["s1_02", "s1_10", "s1_15"]), ["zephyr"]),
    ("X05", "cross-document", "Why are Lumen Assembly's Penang lines behind schedule?", dict(keys=["s2_07", "s1_15", "s1_10"]), ["penang"]),
    ("C01", "contradiction", "Is there evidence that the microcontroller shortage is easing?", dict(keys=["s1_17", "s4_06", "s1_18", "s1_13", "s1_09"]), ["easing"]),
    ("C02", "contradiction", "Which documents say inventories are adequate or that there is no broad shortage?", dict(keys=["s1_09", "s1_13"]), ["inventories"]),
    ("C03", "contradiction", "Does any source say new fab investment will not relieve the shortage soon?", dict(keys=["s4_04", "s4_07"]), ["not"]),
    ("C04", "contradiction", "Is Rotterdam port congestion getting better?", dict(keys=["s2_10"]), ["easing"]),
    ("U01", "unanswerable", "What was Aurelia Semiconductor's revenue in Brazil in 2024?", dict(keys=[]), []),
    ("U02", "unanswerable", "Which lithography vendor announced layoffs in Osaka?", dict(keys=[]), []),
    ("U03", "unanswerable", "What did Nvidia say about its next-generation GPU launch date?", dict(keys=[]), []),
    ("U04", "unanswerable", "How many employees does Tessera Materials have in Chile?", dict(keys=[]), []),
]


def build_benchmark(truth: dict) -> list[dict]:
    return [{"id": i, "type": t, "question": q, "expected_doc_keys": _sel(truth, **kw), "evidence_phrases": ph, "answerable": t != "unanswerable"}
            for i, t, q, kw, ph in SPEC]
