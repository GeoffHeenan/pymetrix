"""Build the text plugin's example data in src/pymetrix_text/datasets (run from the repository's root).

    python packages/pymetrix-text/scripts/make_example_corpus.py

Everything is written for the plugin, from templates with a fixed seed: no central bank's text, no published word list
(docs/design/text-plugin.md, section 10). The results are committed; tests/test_text_example.py checks that this script
gives the same files.

``fictional_mpc.jsonl``: the Bank of Meridia, a fictional central bank, 2015-2026. Sixty policy statements, five a
year, and twenty press conferences (in February and September, 2016-2025), each an opening statement and three
questions with their answers. Fields: id, date, event (the meeting: a statement and its press conference share it),
kind ("statement" or "press conference"), role ("statement", "opening", "question", "answer"), speaker, outlet,
decision ("cut", "hold", "raise"), rate (Bank Rate after the decision, per cent), style (an answer's: "direct" or
"evasive") and text. Its known properties, which the tests check:

- a policy cycle: cuts 2015-2020 (an emergency cut in 2020), rises from late 2021 to 2023, holds, then cuts from 2025;
  statements that raise Bank Rate use more of the hawkish list's words, those that cut more of the dovish list's;
- jargon planted in 2022: the statements of that year use more of the jargon list's entries than any other year's;
- a known mix of sentences about the past (what inflation, growth and unemployment did) and the future (the outlook
  and guidance);
- "direct" answers take up the question's words, "evasive" ones do not, so direct answers are more similar to their
  questions;
- abbreviations, initials, numbers with decimals and a list, for the sentence splitter.

``hawkish_dovish.csv`` and ``jargon.csv``: small word lists written for the example (term, category; the jargon list's
categories are ten broad topics of central-bank jargon, from monetary policy to financial stability). Not published
lists.

``fictional_mpc_macro.parquet``: the Bank of Meridia's economy, monthly, 2015-2026 (simulated from 2014, for the first statement's look back): Bank Rate (from the decisions),
CPI inflation, the unemployment rate and the 10-year government bond yield, which jumps in a statement's month by
0.1 times the statement's net hawkish tone (as the dictionary measures it with negation=3), so that a regression of
the yield's change on tone finds it.
"""

from __future__ import annotations

import csv
import json
import random
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "src" / "pymetrix_text" / "datasets"
SEED = 20261208
LICENSE = "simulated by pymetrix (BSD-3-Clause); a fictional central bank's economy, written for pymetrix-text; no real data"

HAWKISH = ["tighten*", "tightening", "raise*", "rising", "inflationary pressure*", "upside risk*", "overheating",
           "restrictive", "price pressure*", "vigilant", "persistent inflation", "strong demand", "higher bank rate"]
DOVISH = ["accommodat*", "ease", "easing", "cut*", "lower*", "downside risk*", "slack", "support* the recovery",
          "stimul*", "weak demand", "subdued", "spare capacity", "reduce* bank rate"]
JARGON = {
    "monetary policy": ["forward guidance", "neutral rate", "quantitative easing", "quantitative tightening",
                        "asset purchase*", "policy transmission"],
    "inflation": ["core inflation", "inflation expectations", "second-round effects", "base effects", "disinflation"],
    "output, production and supply side": ["output gap", "potential output", "supply shock*", "total factor productivity"],
    "private demand": ["household consumption", "business investment", "precautionary saving*"],
    "fiscal policy": ["fiscal stance", "automatic stabilisers", "structural balance"],
    "open economy": ["terms of trade", "exchange rate pass-through", "current account"],
    "labour market": ["unit labour costs", "participation rate", "labour hoarding", "equilibrium unemployment"],
    "financial markets": ["term premium", "term premia", "credit spread*", "risk premia"],
    "financial stability and macroprudential policy": ["macroprudential", "countercyclical capital buffer",
                                                       "systemic risk"],
    "other": ["balance sheet", "transmission mechanism"],
}

# the decisions, five meetings a year: (change in Bank Rate, basis points); Bank Rate starts at 3.00 per cent
DECISIONS = {
    2015: [0, -25, 0, -25, 0], 2016: [0, -25, 0, 0, -25], 2017: [0, 0, -25, 0, 0], 2018: [0, -25, 0, 0, 0],
    2019: [0, 0, -25, 0, -25], 2020: [0, -50, 0, 0, 0], 2021: [0, 0, 0, 0, 25], 2022: [50, 50, 75, 50, 50],
    2023: [25, 25, 0, 0, 0], 2024: [0, 0, 0, 0, 0], 2025: [0, -25, 0, -25, 0], 2026: [0, -25, 0, 0, 0],
}
DAYS = [(2, 5), (4, 30), (7, 2), (9, 17), (11, 5)]  # (month, day) of each year's meetings, moved a little each year
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
JOURNALISTS = [("Ilse Varga", "The Meridian Times"), ("Tomas Reyl", "Meridia Daily"), ("Anya Coll", "Port Asten Post"),
               ("Oren Mallet", "Meridian Business Radio"), ("Lise Arno", "The Harbour Review")]
GOVERNORS = [(2015, "Governor Petra Lindqvar"), (2021, "Governor Mateus Orrin")]
# what each question asks about, with words a direct answer takes up
TOPICS = {
    "inflation": ("Why has inflation stayed above the target for so long, and when will it come back down?",
                  "Inflation has stayed above the target for longer than we expected because energy and food prices "
                  "kept rising. We expect inflation to come back down towards the target over the next two years as "
                  "those prices stop rising."),
    "labour": ("How worried are you about wage growth in a labour market this tight?",
               "Wage growth has been strong because the labour market is tight, with more vacancies than people looking "
               "for work. We are watching wage growth closely, and a labour market this tight could keep wages rising."),
    "housing": ("What do higher mortgage rates mean for house prices and for households with large mortgages?",
                "Higher mortgage rates are already cooling house prices. Households with large mortgages will pay more "
                "when their fixed rates end, and we have looked carefully at what that means for their spending."),
    "currency": ("Has the fall in the meridian against the dollar changed your view of import prices?",
                 "The fall in the meridian against the dollar raises import prices, and we have included that in our "
                 "view: import prices will add a little to inflation next year."),
    "guidance": ("Should markets expect further moves in Bank Rate this year, or is this the last one?",
                 "Markets should not expect us to commit to further moves in Bank Rate this year. Each move depends on "
                 "the data, and this need not be the last one."),
}
EVASIVE = ["We look at a wide range of indicators, and I would not want to pre-empt the Committee's future decisions.",
           "That is a question the Committee will consider carefully at its next meeting, with all the evidence then.",
           "I think the statement sets out our assessment, and I have nothing to add to it today.",
           "Our job is to meet the target, and we will do what is necessary to meet it."]


def _meetings() -> list[tuple[date, int]]:
    out = []
    for year, changes in DECISIONS.items():
        for (month, day), change in zip(DAYS, changes):
            out.append((date(year, month, min(28, day + (year % 3))), change))
    return out


def _macro(meetings: list[tuple[date, int]]) -> pd.DataFrame:
    """Monthly Bank Rate, inflation, unemployment and the 10-year yield (before the tone's jumps)."""
    rng = np.random.default_rng(SEED)
    months = pd.period_range("2014-01", "2026-12", freq="M")
    rate = []
    level = 3.0
    changes = {pd.Period(d, "M"): c for d, c in meetings}
    for m in months:
        level += changes.get(m, 0) / 100
        rate.append(round(level, 2))
    t = np.arange(len(months)) - 12  # months from January 2015
    # inflation: low and falling to 2020, a surge in 2021-2023, then back towards the target
    base = 1.6 - 0.4 * np.exp(-((t - 66) / 14.0) ** 2) + 7.5 * np.exp(-((t - 96) / 12.0) ** 2) + 0.4 * (t > 108)
    inflation = np.round(base + rng.normal(0, 0.15, len(t)), 1)
    unemployment = np.round(5.2 - 0.012 * t + 1.6 * np.exp(-((t - 64) / 6.0) ** 2) + 0.4 * (t > 115) + rng.normal(0, 0.08, len(t)), 1)
    yield_10y = 1.1 + 0.7 * np.asarray(rate) + 0.15 * inflation + np.cumsum(rng.normal(0, 0.05, len(t)))
    return pd.DataFrame({"bank_rate": rate, "inflation": inflation, "unemployment": unemployment,
                         "yield_10y": np.round(yield_10y, 3)}, index=months)


def _long(d: date) -> str:
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def _governor(d: date) -> str:
    return [g for y, g in GOVERNORS if d.year >= y][-1]


def _statement(rng: random.Random, d: date, change: int, rate: float, macro: pd.DataFrame, cycle: str) -> str:
    prev = pd.Period(d, "M") - 1
    infl, unemp = float(macro.loc[prev, "inflation"]), float(macro.loc[prev, "unemployment"])
    before = float(macro.loc[prev - 2, "inflation"])
    votes = rng.choice(["unanimously", "by a majority of 7-2", "by a majority of 8-1", "unanimously"])
    if change > 0:
        decision = f"raise Bank Rate by {change} basis points to {rate:.2f} per cent"
    elif change < 0:
        decision = f"reduce Bank Rate by {-change} basis points to {rate:.2f} per cent"
    else:
        decision = f"maintain Bank Rate at {rate:.2f} per cent"
    s = [f"At its meeting ending on {_long(d)}, the Monetary Policy Committee (MPC) of the Bank of Meridia voted {votes} "
         f"to {decision}."]
    if votes != "unanimously":
        s.append(rng.choice(["Mr. A. Kestrel and Ms. B. Ortolan preferred a different decision.",
                             "Dr. C. Halloran preferred to leave Bank Rate unchanged.",
                             "Ms. B. Ortolan voted for a larger change, e.g. one of 50 basis points."])
                 if votes == "by a majority of 7-2" or rng.random() < 0.5 else
                 "One member, Dr. C. Halloran, preferred a different decision.")
    direction = "rose" if infl > before + 0.05 else "fell" if infl < before - 0.05 else "was unchanged"
    s.append(f"Twelve-month CPI inflation {direction} to {infl:.1f} per cent in {MONTHS[prev.month - 1]}, "
             f"{'above' if infl > 2.2 else 'below' if infl < 1.8 else 'close to'} the 2 per cent target.")
    s.append(f"The unemployment rate {'edged up' if unemp > 5 else 'was low'} at {unemp:.1f} per cent, and GDP "
             f"{rng.choice(['grew modestly', 'grew a little faster', 'was broadly flat'])} in the most recent quarter.")
    if rng.random() < 0.3:
        s.append("Growth in the U.S. economy has slowed, and global demand has weakened since the last meeting.")
    if cycle == "tightening":
        s += rng.sample([
            "Inflationary pressures remain strong, and the Committee judges that further tightening may be needed.",
            "Price pressures in services have proved persistent, and the risks to inflation are to the upside.",
            "The Committee will remain vigilant, and policy will need to stay restrictive for some time.",
            "Strong demand and a tight labour market point to persistent inflation.",
            "The Committee expects to raise Bank Rate further if inflationary pressures do not ease."], 3)
        s.append("There is no case to ease policy while inflation remains this far above the target.")
    elif cycle == "easing":
        s += rng.sample([
            "Demand remains subdued, and there is spare capacity in the economy.",
            "The Committee judges that a more accommodative stance will support the recovery.",
            "The risks to growth are to the downside, and slack in the labour market has widened.",
            "Lower Bank Rate will stimulate spending and help bring inflation back to the target.",
            "Weak demand abroad weighs on exports, and the outlook calls for easing."], 3)
        s.append("The Committee does not need to tighten policy while inflation is below the target.")
    else:
        s += rng.sample([
            "The Committee judges that the current stance of policy is appropriate.",
            "The risks around the outlook are broadly balanced.",
            "Inflation is expected to remain close to the target over the forecast period.",
            "The Committee will continue to monitor developments closely."], 2)
    year = d.year + 1 if d.month < 9 else d.year + 2
    s.append(f"The Committee expects inflation to {'return to' if abs(infl - 2) > 0.5 else 'remain near'} the target "
             f"by {year}, and it will set policy to make sure that it does.")
    jargon = [
        "The output gap is estimated to have closed, and potential output has grown more slowly since the supply shocks.",
        "Second-round effects on wages, together with unit labour costs and inflation expectations, matter for core "
        "inflation.",
        "Quantitative tightening of the balance sheet is expected to raise the term premium a little, and credit spreads "
        "have widened.",
        "The fiscal stance, the terms of trade and exchange rate pass-through all affect the transmission mechanism.",
        "The neutral rate is uncertain, and forward guidance has a smaller role when the policy transmission is slow.",
        "Macroprudential policy, including the countercyclical capital buffer, guards against systemic risk.",
    ]
    if d.year == 2022:
        s += rng.sample(jargon, 4)
    elif rng.random() < 0.4:
        s.append(rng.choice(jargon))
    if rng.random() < 0.25:
        s.append("The Committee will look in particular at:\n- services inflation;\n- wage settlements; and\n- the "
                 "exchange rate.")
    s.append(f"The minutes of the meeting will be published on {_long(d + timedelta(days=14))}.")
    return " ".join(s[:-2]) + ("\n\n" if rng.random() < 0.5 else " ") + " ".join(s[-2:])


def _cycle(d: date, change: int) -> str:
    if change > 0 or (2022 <= d.year <= 2023 and change == 0 and d < date(2023, 7, 1)):
        return "tightening"
    if change < 0 or d.year <= 2019:
        return "easing"
    return "holding"


def documents() -> tuple[list[dict], pd.DataFrame]:
    rng = random.Random(SEED)
    meetings = _meetings()
    macro = _macro(meetings)
    docs = []
    rate = 3.0
    for d, change in meetings:
        rate = round(rate + change / 100, 2)
        event = f"meeting {d.isoformat()}"
        decision = "raise" if change > 0 else "cut" if change < 0 else "hold"
        common = {"date": d.isoformat(), "event": event, "outlet": "", "decision": decision, "rate": rate, "style": ""}
        docs.append({"id": f"statement-{d.isoformat()}", **common, "kind": "statement", "role": "statement",
                     "speaker": "Monetary Policy Committee", "text": _statement(rng, d, change, rate, macro, _cycle(d, change))})
        if d.month not in (2, 9) or not (2016 <= d.year <= 2025):
            continue
        governor = _governor(d)
        pc = {**common, "kind": "press conference"}
        verb = {"raise": "raised", "cut": "reduced", "hold": "held"}[decision]
        opening = (f"Good afternoon. Today the Committee {verb} Bank Rate{' to' if decision != 'hold' else ' at'} "
                   f"{rate:.2f} per cent. Inflation is {'well above' if macro.loc[pd.Period(d, 'M') - 1, 'inflation'] > 3 else 'close to'} "
                   "the 2 per cent target. We will set policy to bring inflation back to the target and keep it there. "
                   "I am happy to take your questions.")
        docs.append({"id": f"pc-{d.isoformat()}-opening", **pc, "role": "opening", "speaker": governor, "text": opening})
        topics = rng.sample(sorted(TOPICS), 3)
        styles = rng.sample(["direct", "direct", "evasive"], 3)
        people = rng.sample(JOURNALISTS, 3)
        for k, (topic, style, (who, outlet)) in enumerate(zip(topics, styles, people), 1):
            question, direct = TOPICS[topic]
            docs.append({"id": f"pc-{d.isoformat()}-q{k}", **pc, "role": "question", "speaker": who, "outlet": outlet,
                         "text": f"{who}, {outlet}. Thank you, Governor. {question}"})
            answer = direct if style == "direct" else rng.choice(EVASIVE)
            docs.append({"id": f"pc-{d.isoformat()}-a{k}", **pc, "role": "answer", "speaker": governor, "style": style,
                         "text": f"Thank you, {who.split()[0]}. {answer}"})
    return docs, macro


def _net_hawkish(text: str) -> float:
    """Net hawkish tone as the example dictionary measures it (negation=3), for the yield's jumps."""
    from pymetrix_text.dictionary import Dictionary, match_document

    words = Dictionary({"hawkish": HAWKISH, "dovish": DOVISH})
    counts, _, _ = match_document(text, words.matcher(), "en", 3, {"hawkish": "dovish", "dovish": "hawkish"})
    a, b = counts.get("hawkish", 0), counts.get("dovish", 0)
    return (a - b) / (a + b) if a + b else 0.0


def main(out: Path = OUT) -> None:
    from pymetrix import Dataset
    from pymetrix.metadata import DatasetMeta, Variable

    out.mkdir(parents=True, exist_ok=True)
    docs, macro = documents()
    with (out / "fictional_mpc.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    with (out / "hawkish_dovish.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["term", "category"])
        w.writerows([[t, "hawkish"] for t in HAWKISH] + [[t, "dovish"] for t in DOVISH])
    with (out / "jargon.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["term", "category"])
        w.writerows([[t, topic] for topic, terms in JARGON.items() for t in terms])
    jumps = pd.Series(0.0, index=macro.index)
    for doc in docs:
        if doc["role"] == "statement":
            jumps[pd.Period(doc["date"], "M")] += 0.1 * _net_hawkish(doc["text"])
    macro = macro.assign(yield_10y=np.round(macro["yield_10y"] + jumps.cumsum(), 3)).loc["2015-01":]
    macro.index.name = "time"
    variables = {"bank_rate": Variable("bank_rate", "Bank Rate", "Bank Rate at the end of the month", "per cent"),
                 "inflation": Variable("inflation", "CPI inflation", "twelve-month CPI inflation", "per cent"),
                 "unemployment": Variable("unemployment", "Unemployment rate", "the unemployment rate", "per cent"),
                 "yield_10y": Variable("yield_10y", "10-year yield", "10-year government bond yield", "per cent")}
    Dataset.from_frame(macro, variables=variables, meta=DatasetMeta(
        title="The Bank of Meridia's economy (fictional)", license=LICENSE,
        description="Simulated monthly data for the text plugin's example corpus")).write(str(out / "fictional_mpc_macro.parquet"))


if __name__ == "__main__":
    main()
