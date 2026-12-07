"""Domain gazetteer for semiconductor / electronics supply-chain text.

Two groups:
  * REAL names (TSMC, Samsung, ASML, ...) so that documents the user uploads are understood.
  * FICTIONAL names used only by the synthetic demo corpus (NovaFab, Aurelia, ...). The demo corpus never
    attributes invented events to real companies.
Everything is conservative: an alias only matches as a whole word/phrase."""
from __future__ import annotations

import re

from knowledge_graph.graph_schema import ENTITY_TYPES


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def make_entity_id(entity_type: str, canonical: str) -> str:
    return f"{entity_type.lower()}:{slugify(canonical)}"


# (canonical name, type, [aliases], description)
_E: list[tuple[str, str, list[str], str]] = [
    # ---- fictional companies (synthetic corpus) ----
    ("NovaFab Foundry", "Company", ["NovaFab Foundry", "NovaFab"], "Fictional contract chip foundry (synthetic corpus)"),
    ("Aurelia Semiconductor", "Company", ["Aurelia Semiconductor", "Aurelia"], "Fictional chip maker (synthetic corpus)"),
    ("Helix Microsystems", "Company", ["Helix Microsystems", "Helix"], "Fictional chip maker (synthetic corpus)"),
    ("Meridian Components", "Company", ["Meridian Components", "Meridian"], "Fictional component distributor (synthetic corpus)"),
    ("Ardent Motors", "Company", ["Ardent Motors", "Ardent"], "Fictional carmaker (synthetic corpus)"),
    ("Zephyr Devices", "Company", ["Zephyr Devices", "Zephyr"], "Fictional consumer-electronics maker (synthetic corpus)"),
    ("Kestrel Industrial", "Company", ["Kestrel Industrial", "Kestrel"], "Fictional industrial-automation firm (synthetic corpus)"),
    ("Lumen Assembly", "Company", ["Lumen Assembly"], "Fictional electronics assembler (synthetic corpus)"),
    ("BlueHarbor Logistics", "Company", ["BlueHarbor Logistics", "BlueHarbor"], "Fictional logistics firm (synthetic corpus)"),
    ("Corvane Shipping Lines", "Company", ["Corvane Shipping Lines", "Corvane"], "Fictional container carrier (synthetic corpus)"),
    ("Tessera Materials", "Company", ["Tessera Materials", "Tessera"], "Fictional specialty-materials supplier (synthetic corpus)"),
    ("Orion Lithography Systems", "Company", ["Orion Lithography Systems", "Orion Lithography"], "Fictional equipment maker (synthetic corpus)"),
    ("Global Semiconductor Trade Alliance", "Organization", ["Global Semiconductor Trade Alliance", "GSTA"], "Fictional trade body (synthetic corpus)"),
    ("Trade Control Authority", "Organization", ["Trade Control Authority"], "Fictional export-control regulator (synthetic corpus)"),
    ("Port Operators Council", "Organization", ["Port Operators Council"], "Fictional port body (synthetic corpus)"),
    # ---- real companies / organisations (for uploaded real documents) ----
    ("TSMC", "Company", ["Taiwan Semiconductor Manufacturing Company", "Taiwan Semiconductor Manufacturing Co", "TSMC"], "Taiwan-based contract chipmaker"),
    ("Samsung Electronics", "Company", ["Samsung Electronics", "Samsung"], ""),
    ("Intel", "Company", ["Intel Corporation", "Intel"], ""),
    ("GlobalFoundries", "Company", ["GlobalFoundries", "GF"], ""),
    ("ASML", "Company", ["ASML"], "Lithography equipment maker"),
    ("Nvidia", "Company", ["Nvidia", "NVIDIA"], ""),
    ("AMD", "Company", ["Advanced Micro Devices", "AMD"], ""),
    ("Qualcomm", "Company", ["Qualcomm"], ""),
    ("Micron Technology", "Company", ["Micron Technology", "Micron"], ""),
    ("SK hynix", "Company", ["SK hynix", "SK Hynix"], ""),
    ("Infineon Technologies", "Company", ["Infineon Technologies", "Infineon"], ""),
    ("NXP Semiconductors", "Company", ["NXP Semiconductors", "NXP"], ""),
    ("STMicroelectronics", "Company", ["STMicroelectronics", "STMicro"], ""),
    ("Texas Instruments", "Company", ["Texas Instruments"], ""),
    ("Foxconn", "Company", ["Foxconn", "Hon Hai Precision Industry", "Hon Hai"], ""),
    ("Apple", "Company", ["Apple Inc", "Apple"], ""),
    ("Maersk", "Company", ["Maersk", "A.P. Moller-Maersk"], ""),
    ("Tata Electronics", "Company", ["Tata Electronics"], ""),
    ("Toyota", "Company", ["Toyota Motor", "Toyota"], ""),
    ("Semiconductor Industry Association", "Organization", ["Semiconductor Industry Association", "SIA"], ""),
    ("US Department of Commerce", "Organization", ["U.S. Department of Commerce", "US Department of Commerce", "Department of Commerce"], ""),
    ("European Commission", "Organization", ["European Commission"], ""),
    ("Bureau of Industry and Security", "Organization", ["Bureau of Industry and Security", "BIS"], ""),
    # ---- locations ----
    ("Taiwan", "Location", ["Taiwan"], ""), ("Hsinchu", "Location", ["Hsinchu"], ""),
    ("South Korea", "Location", ["South Korea"], ""), ("Japan", "Location", ["Japan"], ""),
    ("China", "Location", ["China"], ""), ("Shenzhen", "Location", ["Shenzhen"], ""), ("Shanghai", "Location", ["Shanghai"], ""),
    ("Penang", "Location", ["Penang"], ""), ("Malaysia", "Location", ["Malaysia"], ""), ("Singapore", "Location", ["Singapore"], ""),
    ("Rotterdam", "Location", ["Rotterdam"], ""), ("Long Beach", "Location", ["Long Beach"], ""),
    ("Arizona", "Location", ["Arizona"], ""), ("Dresden", "Location", ["Dresden"], ""), ("Germany", "Location", ["Germany"], ""),
    ("India", "Location", ["India"], ""), ("Dholera", "Location", ["Dholera"], ""), ("Gujarat", "Location", ["Gujarat"], ""),
    ("Southeast Asia", "Location", ["Southeast Asia", "South-East Asia"], ""), ("Europe", "Location", ["Europe"], ""),
    ("North America", "Location", ["North America"], ""), ("East Asia", "Location", ["East Asia"], ""),
    ("Strait of Malacca", "Location", ["Strait of Malacca", "Malacca Strait"], ""), ("Suez Canal", "Location", ["Suez Canal"], ""),
    ("Red Sea", "Location", ["Red Sea"], ""), ("United States", "Location", ["United States", "U.S.", "US"], ""),
    # ---- components ----
    ("Microcontroller", "Component", ["microcontroller", "microcontroller unit", "MCU"], "Embedded controller chip"),
    ("Power management IC", "Component", ["power management IC", "power management chip", "power management integrated circuit", "PMIC"], ""),
    ("Memory chip", "Component", ["memory chip", "DRAM", "NAND flash", "NAND"], ""),
    ("Analog chip", "Component", ["analog chip", "analog IC", "analog semiconductor"], ""),
    ("Legacy chip", "Component", ["legacy chip", "mature-node chip", "mature node chip"], ""),
    ("Automotive-grade chip", "Component", ["automotive-grade chip", "automotive chip", "automotive semiconductor"], ""),
    ("GPU", "Component", ["GPU", "graphics processor", "graphics processing unit"], ""),
    ("Sensor", "Component", ["image sensor", "sensor"], ""),
    ("Capacitor", "Component", ["capacitor", "MLCC"], ""),
    ("Substrate", "Component", ["ABF substrate", "package substrate", "substrate"], ""),
    ("Silicon wafer", "Component", ["silicon wafer", "wafer"], ""),
    ("Connector", "Component", ["connector"], ""),
    ("Display driver IC", "Component", ["display driver", "display driver IC", "DDIC"], ""),
    # ---- materials ----
    ("Gallium", "Material", ["gallium"], ""), ("Germanium", "Material", ["germanium"], ""),
    ("Neon gas", "Material", ["neon gas", "neon"], ""), ("Photoresist", "Material", ["photoresist"], ""),
    ("Rare earths", "Material", ["rare earth", "rare earths"], ""), ("Copper", "Material", ["copper"], ""),
    ("Silicon carbide", "Material", ["silicon carbide", "SiC"], ""), ("Lithium", "Material", ["lithium"], ""),
    # ---- technologies / processes ----
    ("EUV lithography", "Technology", ["EUV lithography", "EUV"], ""),
    ("Lithography", "Technology", ["lithography"], ""),
    ("Wafer fabrication", "Technology", ["wafer fabrication", "chip fabrication", "wafer production", "semiconductor manufacturing"], ""),
    ("Advanced packaging", "Technology", ["advanced packaging", "chip packaging", "CoWoS"], ""),
    ("Assembly and test", "Technology", ["assembly and test", "OSAT"], ""),
    ("Gallium nitride", "Technology", ["gallium nitride", "GaN"], ""),
    ("Chiplet", "Technology", ["chiplet"], ""),
    # ---- products ----
    ("Smartphone", "Product", ["smartphone", "handset"], ""), ("Laptop", "Product", ["laptop", "notebook PC"], ""),
    ("Electric vehicle", "Product", ["electric vehicle", "EV"], ""), ("Server", "Product", ["server"], ""),
    ("Industrial controller", "Product", ["industrial controller", "programmable logic controller", "PLC"], ""),
    ("Infotainment system", "Product", ["infotainment system", "infotainment"], ""), ("Wearable", "Product", ["wearable"], ""),
    ("Home appliance", "Product", ["home appliance", "appliance"], ""),
    # ---- industries ----
    ("Automotive industry", "Industry", ["automotive industry", "automotive sector", "automakers", "automaker", "carmakers", "carmaker", "automotive"], ""),
    ("Consumer electronics", "Industry", ["consumer electronics"], ""),
    ("Industrial automation", "Industry", ["industrial automation", "factory automation"], ""),
    ("Telecommunications", "Industry", ["telecommunications", "telecom"], ""),
    ("Data centers", "Industry", ["data center", "data centre", "data centers", "data centres"], ""),
    ("Medical devices", "Industry", ["medical device", "medical devices"], ""),
    ("Aerospace", "Industry", ["aerospace"], ""),
    ("Logistics", "Industry", ["logistics sector", "freight sector", "shipping industry"], ""),
]

# case-insensitive types (common nouns); proper nouns (Company/Organization/Location) stay case-sensitive
_CASE_INSENSITIVE = {"Component", "Material", "Technology", "Product", "Industry"}
_SHORT_UPPER = re.compile(r"^[A-Z0-9][A-Z0-9.&-]{1,6}$")  # acronyms must match exactly


class Lexicon:
    def __init__(self, entries=None):
        self.entries = entries or _E
        self.by_id: dict[str, dict] = {}
        self._alias_rx: list[tuple[re.Pattern, str]] = []
        for name, etype, aliases, desc in self.entries:
            assert etype in ENTITY_TYPES, etype
            eid = make_entity_id(etype, name)
            self.by_id[eid] = {"entity_id": eid, "canonical_name": name, "entity_type": etype,
                               "aliases": sorted(set(aliases) | {name}), "description": desc}
            for al in sorted(set(aliases) | {name}, key=len, reverse=True):
                flags = 0
                if etype in _CASE_INSENSITIVE and not _SHORT_UPPER.match(al):
                    flags = re.I
                body = re.escape(al)
                if etype in _CASE_INSENSITIVE and not al.endswith("s") and len(al) > 2:
                    body += r"(?:s|es)?" if not _SHORT_UPPER.match(al) else r"s?"
                self._alias_rx.append((re.compile(r"(?<![\w-])" + body + r"(?![\w-])", flags), eid))

    def find(self, text: str) -> list[tuple[int, int, str, str]]:
        """All non-overlapping gazetteer matches: (start, end, surface, entity_id); longest match wins."""
        cands = []
        for rx, eid in self._alias_rx:
            for m in rx.finditer(text):
                cands.append((m.start(), m.end(), m.group(0), eid))
        cands.sort(key=lambda c: (c[0], -(c[1] - c[0])))
        out, last_end = [], -1
        for c in cands:
            if c[0] >= last_end:
                out.append(c); last_end = c[1]
            elif c[1] - c[0] > out[-1][1] - out[-1][0] and c[0] == out[-1][0]:
                out[-1] = c; last_end = c[1]
        return out


_DEFAULT: Lexicon | None = None


def default_lexicon() -> Lexicon:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Lexicon()
    return _DEFAULT
