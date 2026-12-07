"""Generate the SYNTHETIC demonstration corpus (55 documents) + ground_truth.json.

Everything here is fictional: companies (NovaFab, Aurelia, Helix, ...), events and quotes are invented, even though
some place names are real. Each file carries `synthetic: true` front matter and a `synthetic://` URL.
The corpus is internally consistent (one timeline, 26 weeks, five storylines) and deliberately contains:
  * an escalating shortage storyline plus a logistics storyline that interacts with it,
  * counter-evidence (easing / adequate inventories / new capacity),
  * syndicated near-duplicate copies of one wire story (to test de-duplication in trend analysis),
  * stable 'noise' documents.
Usage: python scripts/generate_sample_data.py --out data/sample_corpus [--n 40] [--seed 42]"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SOURCES = {
    "PIW": ("Pacific Industry Wire", "wire"), "CTD": ("Continental Tech Daily", "news"),
    "MTR": ("Meridian Trade Review", "news"), "HFW": ("Harbor & Freight Weekly", "trade_press"),
    "SLR": ("Silicon Ledger Research", "analyst"), "GSTA": ("GSTA Bulletin", "trade_association"),
    "CFD": ("Corporate Filings Desk", "press_release"), "TCA": ("Trade Control Authority Notices", "government"),
}
CATEGORY = {"s0": "market_context", "s1": "chip_shortage", "s2": "logistics", "s3": "export_controls", "s4": "capacity_investment"}

# (key, date, source, title, tags, body)
DOCS: list[tuple[str, str, str, str, str, str]] = [
 # ---- S0: stable background / noise ----
 ("s0_01", "2026-01-14", "CFD", "Zephyr Devices posts steady quarter", "s0 zephyr",
  "Zephyr Devices reported steady quarterly revenue on 13 January, supported by smartphone demand in North America and Europe. The company said component supply remained stable heading into its spring launches. Zephyr added that it would continue to invest in wearable development."),
 ("s0_02", "2026-01-28", "GSTA", "GSTA publishes annual market outlook", "s0 gsta outlook",
  "The Global Semiconductor Trade Alliance projected moderate growth in worldwide chip demand for 2026 in its annual outlook published on 27 January. GSTA said demand for automotive-grade chips and data center processors would lead growth. The alliance noted that wafer starts across East Asia were running near planned levels."),
 ("s0_03", "2026-02-24", "CTD", "Kestrel Industrial opens training centre", "s0 kestrel",
  "Kestrel Industrial opened a technician training centre in Germany on 23 February. The industrial automation firm said the facility would train 400 engineers a year on programmable logic controller maintenance. Kestrel plans to invest in two further centres in Southeast Asia."),
 ("s0_04", "2026-03-17", "SLR", "Memory pricing outlook remains calm", "s0 memory",
  "Silicon Ledger Research said DRAM and NAND flash contract pricing was broadly flat in the first quarter. Analysts noted that memory chip inventories at distributors were comfortable and demand from laptop makers was steady. The firm does not see memory chips as a source of supply pressure this year."),
 ("s0_05", "2026-04-21", "CFD", "Lumen Assembly hires 600 workers in Penang", "s0 lumen penang",
  "Lumen Assembly said on 20 April it would hire 600 workers at its Penang site to support assembly and test lines for consumer devices. The company supplies assembled boards to Zephyr Devices and several other customers. Lumen Assembly described its order book as healthy."),
 ("s0_06", "2026-05-12", "PIW", "Aurelia posts first-quarter results", "s0 aurelia results",
  "Aurelia Semiconductor reported first-quarter revenue growth of 6 percent on 11 May, helped by demand for analog chips and power management chips. The company manufactures analog chips at its facilities in Arizona and Singapore. Aurelia's chief executive said utilization rates remained healthy."),
 ("s0_07", "2026-06-10", "CTD", "Consumer electronics shipments steady", "s0 consumer",
  "Smartphone and laptop shipments were flat year on year in the second quarter, according to preliminary figures cited by Continental Tech Daily. Zephyr Devices and other makers reported stable demand across Europe and North America. No major supply concerns were raised by retailers."),
 ("s0_08", "2026-03-05", "MTR", "Data center demand boosts server orders", "s0 helix datacenter",
  "Server makers reported strong orders from data center operators during February. Helix Microsystems said demand for its memory controllers and GPU interface chips rose, and that it would invest in additional test lines. Telecommunications equipment orders were stable."),
 # ---- S1: microcontroller shortage after the NovaFab outage ----
 ("s1_01", "2026-01-13", "PIW", "NovaFab expects stable utilization", "s1 novafab capacity",
  "NovaFab Foundry said on 12 January that capacity utilization at its Hsinchu fab was about 92 percent. The foundry manufactures microcontrollers and power management chips for automotive and industrial customers. NovaFab said it did not anticipate disruption to its first-quarter output."),
 ("s1_02", "2026-02-06", "CFD", "NovaFab discloses equipment outage at Hsinchu fab", "s1 novafab outage mcu delay",
  "An equipment outage on 3 February halted production on two lines at NovaFab Foundry's Hsinchu fab in Taiwan, the company disclosed on 6 February. NovaFab said wafer output for microcontrollers would be cut by roughly 18 percent while repairs continue. NovaFab warned that customers should expect delays to deliveries of automotive microcontrollers through March."),
 ("s1_03", "2026-02-10", "SLR", "Analysts assess the NovaFab outage", "s1 novafab outage mcu pmic analyst",
  "Silicon Ledger Research estimated that the NovaFab Foundry outage could remove 3 percent of global mature-node chip supply for the quarter. The outage is expected to hit automotive and industrial automation customers first. Analysts said microcontrollers and power management chips were most exposed, and that the impact would depend on how quickly repairs are completed."),
 ("s1_04", "2026-02-19", "MTR", "Distributors report longer lead times for microcontrollers", "s1 meridian mcu pmic delay shortage",
  "Meridian Components said on 18 February that lead times for microcontrollers had stretched from 14 weeks to 22 weeks following the NovaFab outage. The distributor said it was allocating scarce power management chips to long-standing customers. Meridian warned of a possible microcontroller shortage if repairs at Hsinchu run beyond March."),
 ("s1_05", "2026-02-26", "CTD", "Ardent Motors warns of production risk", "s1 ardent mcu shortage delay",
  "Ardent Motors warned on 25 February that the microcontroller shortage could delay production of its electric vehicle range. The carmaker, which uses automotive-grade microcontrollers in its battery management systems, said it was seeking alternative suppliers. Ardent said the shortage was already affecting its parts planning."),
 ("s1_06", "2026-03-04", "PIW", "Kestrel Industrial extends controller lead times", "s1 kestrel novafab mcu shortage delay",
  "Kestrel Industrial said on 3 March that delivery delays for its industrial controllers had extended to ten weeks because of a shortage of microcontrollers. Kestrel relies on microcontrollers from NovaFab Foundry for its controller line. The company said it had begun redesigning two products to use alternative chips."),
 ("s1_07", "2026-03-12", "SLR", "Shortage spreads to power management chips", "s1 novafab pmic price shortage",
  "Silicon Ledger Research reported that the shortage of power management chips widened in the first half of March as NovaFab Foundry prioritised microcontroller orders. Spot prices rose 25 percent for power management chips between 1 March and 11 March. The firm said supply is tight, squeezing consumer electronics and industrial automation makers."),
 ("s1_08", "2026-03-18", "PIW", "Automakers cut output as chip shortage bites", "s1 ardent zephyr novafab mcu shortage wire",
  "Several automakers cut production this month because of a shortage of microcontrollers traced to the NovaFab Foundry outage in Taiwan. Ardent Motors said on 16 March that it idled one electric vehicle line at its plant in Germany for a week. The shortage is hitting the automotive industry hardest, according to industry executives, and Zephyr Devices said smartphone assembly could face delays if supply does not improve."),
 ("s1_09", "2026-03-25", "MTR", "Distributor says microcontroller inventories adequate", "s1 meridian mcu easing",
  "Meridian Components said on 24 March that its microcontroller inventories were adequate for most customers and that it saw no signs of a broad shortage outside the automotive sector. The distributor said lead times for non-automotive microcontrollers remained near 14 weeks."),
 ("s1_10", "2026-04-08", "CFD", "Zephyr Devices delays flagship smartphone launch", "s1 zephyr lumen pmic shortage delay price",
  "Zephyr Devices announced on 7 April that it was delaying its flagship smartphone launch by six weeks because of a shortage of power management chips. Lumen Assembly, which assembles Zephyr's handsets in Penang, said component delays had reduced its line utilization. Zephyr said component prices rose 12 percent in the quarter."),
 ("s1_11", "2026-04-14", "MTR", "Microcontroller prices climb", "s1 meridian mcu pmic price shortage",
  "Meridian Components raised list prices for automotive microcontrollers by 15 percent on 13 April, citing the continuing shortage. Price increases for power management chips averaged 30 percent since February, the distributor said. Meridian said the cost increases were being passed on to automotive and industrial customers."),
 ("s1_12", "2026-04-22", "SLR", "Shortage deepens even as NovaFab output recovers", "s1 novafab mcu shortage recovery",
  "NovaFab Foundry said on 21 April that repairs at its Hsinchu fab were complete and that production was ramping up on both lines. Silicon Ledger Research said output was still below pre-outage levels and that the microcontroller shortage would persist into the third quarter. The firm said wafer starts at NovaFab had recovered to about 85 percent of normal."),
 ("s1_13", "2026-04-29", "SLR", "Outage impact may be overstated, analysts say", "s1 kestrel mcu easing",
  "Kestrel Industrial said on 28 April that inventories would cover about twelve weeks of demand and that it expected no significant delays to shipments of industrial controllers. Silicon Ledger Research said some customers had been overstating shortages to secure allocation, and that supply constraints might ease by the end of the second quarter."),
 ("s1_14", "2026-05-06", "PIW", "Ardent halts electric vehicle assembly", "s1 ardent helix mcu shortage",
  "Ardent Motors halted production at its German electric vehicle plant for ten days beginning 28 April because of a shortage of microcontrollers. The carmaker said the production halt would reduce second-quarter deliveries. Ardent said it had signed a supply agreement with Helix Microsystems for alternative microcontrollers."),
 ("s1_15", "2026-05-13", "CTD", "Zephyr and Lumen cut smartphone output", "s1 lumen zephyr pmic shortage penang",
  "Lumen Assembly cut production at its Penang plant by 20 percent in the week of 4 May as a shortage of power management chips persisted. Zephyr Devices said shipments of its new smartphone would be delayed into the third quarter. Consumer electronics makers across Southeast Asia reported similar delays."),
 ("s1_16", "2026-05-20", "SLR", "Shortage now affects three sectors", "s1 ardent zephyr kestrel mcu pmic shortage price",
  "Silicon Ledger Research said the shortage of microcontrollers and power management chips was now affecting the automotive industry, consumer electronics and industrial automation. Delays at Ardent Motors, Zephyr Devices and Kestrel Industrial had pushed combined production losses beyond the firm's earlier estimates. The analysts said price increases for mature-node chips averaged 28 percent year to date."),
 ("s1_17", "2026-06-03", "GSTA", "Alliance sees microcontroller shortage easing", "s1 gsta novafab mcu easing",
  "The Global Semiconductor Trade Alliance said on 2 June that the microcontroller shortage was easing as NovaFab Foundry returned to full output and customers rebuilt inventories. GSTA expects lead times to normalise by the fourth quarter, although automotive-grade parts may remain constrained. The alliance said delays at automakers should gradually decline."),
 ("s1_18", "2026-06-17", "MTR", "Microcontroller lead times begin to fall", "s1 meridian mcu easing price",
  "Meridian Components said on 16 June that lead times for microcontrollers had fallen from 30 weeks to 24 weeks, the first improvement since February. The distributor said price increases had slowed but remained elevated. Meridian cautioned that a shortage of automotive-grade parts would persist."),
 # ---- S2: shipping / logistics disruption ----
 ("s2_01", "2026-03-03", "HFW", "Port strike hits Rotterdam", "s2 rotterdam container",
  "A strike at the Rotterdam port began on 2 March and Port Operators Council said container handling had slowed sharply. Corvane Shipping Lines warned of berthing delays for vessels carrying electronics from East Asia. BlueHarbor Logistics said it was rerouting some cargo through other European terminals."),
 ("s2_02", "2026-03-10", "HFW", "Port congestion spreads at Rotterdam", "s2 rotterdam freight",
  "Port congestion at Rotterdam worsened on 9 March, with container dwell times doubling. BlueHarbor Logistics said shipping delays were affecting deliveries of electronic components to manufacturers in Germany. Freight rates on Asia to Europe routes rose 18 percent in a week."),
 ("s2_03", "2026-03-24", "MTR", "Container shortage in Southeast Asia", "s2 container lumen penang malacca",
  "A container shortage in Southeast Asia is slowing exports of assembled electronics from Penang and Singapore, Corvane Shipping Lines said on 23 March. Lumen Assembly said outbound shipments from Penang were delayed by up to five days. The Port Operators Council said it expected congestion to persist through April."),
 ("s2_04", "2026-04-07", "HFW", "Freight rates surge on Asia-Europe routes", "s2 rotterdam freight container",
  "Freight rates between East Asia and Europe jumped 35 percent in March, BlueHarbor Logistics reported on 6 April. The company said port congestion at Rotterdam and a container shortage in Southeast Asia were the main drivers. Component distributors are adding surcharges to cover higher logistics costs."),
 ("s2_05", "2026-04-20", "PIW", "Blockage in the Strait of Malacca reroutes ships", "s2 malacca",
  "A vessel blockage in the Strait of Malacca on 18 April forced Corvane Shipping Lines to reroute container ships, adding three days to Asia to Europe transit. BlueHarbor Logistics said the disruption would add to existing port congestion at Rotterdam. The shipping disruption comes as electronics makers already face component delays."),
 ("s2_06", "2026-04-28", "SLR", "Logistics compounds the component shortage", "s2 s1 rotterdam malacca penang mcu shortage",
  "Silicon Ledger Research said shipping disruption was compounding the microcontroller shortage, because delayed deliveries to Penang assemblers extended effective lead times by two to three weeks. The firm said Rotterdam port congestion and the Strait of Malacca blockage were affecting electronics supply chains across Europe and Southeast Asia."),
 ("s2_07", "2026-05-04", "HFW", "Shipping delays push assemblers behind schedule", "s2 lumen kestrel meridian penang",
  "Shipping delays for component deliveries pushed Lumen Assembly behind schedule on two production lines at its Penang plant, the company said on 3 May. Meridian Components said freight surcharges had raised delivered costs for microcontrollers by 6 percent. Kestrel Industrial said inbound shipments from Southeast Asia were arriving up to two weeks late."),
 ("s2_08", "2026-05-11", "MTR", "Rotterdam congestion remains severe", "s2 rotterdam",
  "Port congestion at Rotterdam remained severe on 10 May, with container dwell times above eight days, according to the Port Operators Council. The council said a backlog of about 40,000 containers was building. BlueHarbor Logistics said the port congestion was affecting automotive and consumer electronics supply chains."),
 ("s2_09", "2026-05-25", "PIW", "Carriers add peak surcharges", "s2 freight malacca rotterdam",
  "Corvane Shipping Lines announced new peak surcharges on 22 May for Asia to Europe routes, citing port congestion and the Strait of Malacca blockage. BlueHarbor Logistics said freight rates rose 42 percent since February."),
 ("s2_10", "2026-06-08", "HFW", "Rotterdam congestion eases as strike ends", "s2 rotterdam easing",
  "Port Operators Council said congestion at Rotterdam was easing on 7 June as the strike ended and extra shifts cleared the container backlog. BlueHarbor Logistics said dwell times had normalised, and that shipping delays were declining."),
 ("s2_11", "2026-06-15", "MTR", "Freight rates retreat from peak", "s2 freight container lumen penang easing",
  "Freight rates on Asia to Europe routes fell 12 percent in the first half of June, Corvane Shipping Lines said on 14 June. The carrier said the container shortage in Southeast Asia was easing, though Lumen Assembly said some shipments from Penang were still delayed."),
 # ---- S3: export controls on gallium / germanium ----
 ("s3_01", "2026-04-02", "TCA", "Export licensing introduced for gallium and germanium", "s3 export gallium tessera",
  "The Trade Control Authority announced on 1 April that export licence requirements would apply to gallium and germanium shipments from 15 April. The authority said the measures were intended to protect domestic supply. Tessera Materials, a major gallium producer, said it was reviewing the impact of the export controls on customers in Europe and North America."),
 ("s3_02", "2026-04-16", "PIW", "Tessera warns of tight gallium supply", "s3 gallium tessera aurelia helix price",
  "Tessera Materials warned on 15 April that gallium supply would be tight as customers rush to secure shipments ahead of the licence requirements. Tessera said gallium prices rose 20 percent in two weeks. The company supplies gallium to Aurelia Semiconductor and Helix Microsystems."),
 ("s3_03", "2026-04-30", "SLR", "Gallium nitride chips face cost pressure", "s3 gallium aurelia tessera export price",
  "Silicon Ledger Research said the export controls on gallium could raise costs for gallium nitride power chips used in electric vehicles and data centers. Aurelia Semiconductor relies on gallium from Tessera Materials for its power chips made in Arizona. The firm said price increases of 10 to 15 percent were possible if licensing delays persist."),
 ("s3_04", "2026-05-14", "MTR", "Gallium prices surge", "s3 gallium tessera export price",
  "Gallium prices surged 45 percent since the start of April as the export licensing requirement slowed shipments, Tessera Materials said on 13 May. Tessera said licensing backlogs at the Trade Control Authority were delaying some orders."),
 ("s3_05", "2026-05-27", "TCA", "Authority clarifies licensing process", "s3 export gallium",
  "The Trade Control Authority said on 26 May that it had processed 60 percent of pending gallium export licence applications. The authority said it would add staff to reduce licensing delays."),
 ("s3_06", "2026-06-09", "GSTA", "Alliance urges predictable export rules", "s3 export gallium gsta",
  "The Global Semiconductor Trade Alliance urged the Trade Control Authority on 8 June to provide predictable export restrictions for critical materials. GSTA said uncertainty over gallium and germanium export controls was prompting chip makers to build inventory, which adds to supply tightness."),
 ("s3_07", "2026-06-23", "TCA", "Authority eases licensing for long-term gallium contracts", "s3 export gallium tessera easing",
  "The Trade Control Authority announced on 22 June that it would ease export licence requirements for long-term gallium supply contracts. Tessera Materials said gallium prices had stabilised after the announcement and that shipments to Europe were resuming."),
 # ---- S4: capacity expansion / investment (mitigating evidence) ----
 ("s4_01", "2026-01-20", "CFD", "Aurelia plans new Arizona fab", "s4 aurelia expansion",
  "Aurelia Semiconductor announced on 19 January a new fab in Arizona with planned investment of $12 billion. Aurelia Semiconductor said the fab will produce power management chips and microcontrollers for automotive customers. Aurelia expects the fab to begin production in 2028."),
 ("s4_02", "2026-02-17", "PIW", "Helix invests in Dresden expansion", "s4 helix expansion",
  "Helix Microsystems said on 16 February that it would invest $4 billion to expand its wafer fabrication facility in Dresden, Germany. The company manufactures microcontrollers for industrial and automotive customers. Helix said the expansion would add mature-node output from 2027."),
 ("s4_03", "2026-03-31", "CTD", "Orion Lithography delivers tools to two fabs", "s4 orion expansion",
  "Orion Lithography Systems said on 30 March that it had delivered lithography tools to two fabs in Taiwan and South Korea, supporting capacity expansion for mature and advanced nodes. The company said demand for EUV lithography equipment remained strong."),
 ("s4_04", "2026-04-28", "CFD", "Aurelia breaks ground in Arizona", "s4 aurelia expansion",
  "Aurelia Semiconductor held a groundbreaking ceremony for its Arizona fab on 27 April. The company said it would invest in a second packaging line and hire 1,200 engineers. Aurelia said the fab is not expected to relieve current shortages before 2028."),
 ("s4_05", "2026-05-19", "MTR", "Helix ramps microcontroller output in Dresden", "s4 helix ardent expansion",
  "Helix Microsystems said on 18 May that it was ramping up microcontroller production at its Dresden fab to supply automotive customers, including Ardent Motors. Helix expects output of mature-node microcontrollers to rise 20 percent by the fourth quarter."),
 ("s4_06", "2026-06-02", "GSTA", "New capacity should ease supply by the fourth quarter", "s4 gsta helix novafab mcu easing",
  "GSTA said new capacity from Helix Microsystems and the recovery at NovaFab Foundry should ease the microcontroller shortage by the fourth quarter of 2026. The alliance said investment in mature-node fabs had reached record levels."),
 ("s4_07", "2026-06-22", "SLR", "Investment alone will not fix the shortage", "s4 novafab expansion",
  "Silicon Ledger Research said new fab investment announced this year would not relieve the shortage before 2027, because construction takes years. The firm said near-term supply depends on NovaFab Foundry's recovery and on easing of shipping delays."),
 ("s4_08", "2026-06-29", "PIW", "NovaFab restores full output", "s4 novafab easing recovery",
  "NovaFab Foundry said on 28 June that wafer starts at its Hsinchu fab had returned to full capacity after the February outage. The foundry said it was prioritising automotive microcontroller orders to rebuild customer inventories."),
]

# syndicated near-duplicate copies of s1_08 (same wire story, different outlet/headline, tiny edits)
DUPES = [
 ("s1_08b", "2026-03-18", "CTD", "Chip shortage forces automakers to cut output", lambda b: b + " (Syndicated from Pacific Industry Wire.)"),
 ("s1_08c", "2026-03-19", "MTR", "Carmakers curb production amid microcontroller shortage", lambda b: b.replace("this month", "in March")),
 ("s1_08d", "2026-03-20", "HFW", "Chip shortage bites carmakers", lambda b: b.replace("according to industry executives", "executives said")),
]


def _render(key, date, src, title, tags, body) -> str:
    name, stype = SOURCES[src]
    storyline = next((t for t in tags.split() if t in CATEGORY), "s0")
    return (f"---\ntitle: {title}\nsource: SYNTHETIC · {name}\nsource_type: {stype}\ndate: {date}\n"
            f"category: {CATEGORY[storyline]}\nauthor: Synthetic Desk\nsynthetic: true\nurl: synthetic://signalmind-demo/{key}\n---\n\n"
            f"# {title}\n\n{body}\n")


def all_docs() -> list[dict]:
    docs = [dict(key=k, date=d, src=s, title=t, tags=tg, body=b, dup_of=None) for k, d, s, t, tg, b in DOCS]
    base = next(d for d in docs if d["key"] == "s1_08")
    for k, d, s, t, fn in DUPES:
        docs.append(dict(key=k, date=d, src=s, title=t, tags=base["tags"] + " dup", body=fn(base["body"]), dup_of="s1_08"))
    return sorted(docs, key=lambda x: (x["date"], x["key"]))


def generate(out_dir: str | Path, n_docs: int | None = None, seed: int = 42) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for old in list(out.glob("*.md")) + list(out.glob("ground_truth.json")):
        old.unlink()
    docs = all_docs()
    if n_docs and 0 < n_docs < len(docs):
        keep = {d["key"] for d in random.Random(seed).sample(docs, n_docs)}
        docs = [d for d in docs if d["key"] in keep]
    truth = []
    for d in docs:
        (out / f"{d['key']}.md").write_text(_render(d["key"], d["date"], d["src"], d["title"], d["tags"], d["body"]), encoding="utf-8")
        truth.append({"key": d["key"], "title": d["title"], "date": d["date"], "source": SOURCES[d["src"]][0],
                      "source_type": SOURCES[d["src"]][1], "tags": d["tags"].split(), "dup_of": d["dup_of"]})
    (out / "ground_truth.json").write_text(json.dumps({"synthetic": True, "n_docs": len(truth), "seed": seed, "docs": truth}, indent=2))
    return {"n_docs": len(truth), "out_dir": str(out)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "sample_corpus"))
    ap.add_argument("--n", type=int, default=0, help="subset size (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    print(generate(a.out, a.n or None, a.seed))
