"""Check 5 of the multivariate filter's design note (docs/design/multivariate-filter.md, section 9, and section 15):
the real-time study for HP, Hamilton, an unobserved-components model and the multivariate filter, on real GDP's
vintages for the United States (ALFRED) and the euro area (the ECB), the revision statistics side by side.

Read by ``test_mvf_real_time.py`` and by ``scripts/make_real_time_fixtures.py report``. The data are the committed
fixtures in ``fixtures/real_time`` (made by that script); ``meta.json`` says whether they are real or synthetic
stand-ins. A documented example, not a pass/fail test of which method is better: the ranking is an empirical question.

- **Quarterly**, on ``ly = 100*log(gdp)``, ends 1995Q1 onward (the euro area's from 2001, when the ECB's Real-Time
  Database starts; ``first_end``): HP (lambda 1600), Hamilton (h = 8, p = 4), a smooth
  trend with an AR(2) cycle (its variances estimated once on the latest data, then held), and Benes et al.'s quarterly
  multivariate filter on GDP, headline CPI inflation (year on year) and unemployment (``templates.mvf(variant=
  "quarterly")``, without capacity utilisation, the long-term expectations unobserved, held at Table 3's prior modes
  with ``g_ss`` and ``u_ss`` the latest data's averages and the steady-state prior's error sd(growth)/3, as the paper
  sets it);
- **Annual** (years averaged from complete quarters; a year's figure first out with its fourth quarter's), ends 1995
  onward: HP (lambda 100), Hamilton (h = 2, p = 2) and Blagrave et al.'s annual multivariate filter on GDP, CPI
  inflation and unemployment (``templates.mvf``, held at its priors' modes, with ``g_ss`` and ``u_ss`` the latest data's
  averages; only GDP is vintaged, the CPI and unemployment are the latest data).

Each method in real time (the vintages) and in quasi-real time (the latest data cut at each end): their difference is
what data revisions add to the method's own end-point revisions.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from pymetrix import HP, Dataset, Hamilton, real_time
from pymetrix.statespace import UnobservedComponents
from pymetrix.vintages import VintageTable

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "real_time"
COUNTRIES = {"us": "United States", "ea": "euro area"}
FIRST_END = "1995Q1"  # unless the vintages start later (meta.json's "first end": the euro area's, from 2001)


def meta(country: str) -> dict:
    return json.loads((FIXTURES / "meta.json").read_text(encoding="utf-8"))[country]


def first_end(country: str, annual: bool = False) -> str:
    """The first end of the study: 1995Q1, or the first quarter published after the first vintage the fixtures have
    (the euro area's 2000Q4); annual, that quarter's year (first published with its fourth quarter, so after the first
    vintage too), or later, so that every end has eight years of data (the latest CPI and unemployment rate may start
    later than GDP: the euro area's HICP in 1996), as the annual Hamilton filter needs more than six."""
    q = max(pd.Period(FIRST_END, freq="Q"), pd.Period(meta(country).get("first end", FIRST_END), freq="Q"))
    if not annual:
        return str(q)
    first_year = latest(country).dropna().index[0].year + (latest(country).dropna().index[0].quarter > 1)
    return str(max(q.year, first_year + 7))


def gdp_vintages(country: str) -> VintageTable:
    frame = pd.read_csv(FIXTURES / f"{country}_gdp.csv", index_col="period")
    frame.index = pd.PeriodIndex(frame.index, freq="Q")
    return VintageTable("gdp", frame, meta(country)["source"])


def latest(country: str) -> pd.DataFrame:
    frame = pd.read_csv(FIXTURES / f"{country}_latest.csv", index_col="period")
    frame.index = pd.PeriodIndex(frame.index, freq="Q")
    return frame


def annual_vintages(table: VintageTable) -> VintageTable:
    """A quarterly vintage table as annual averages: in each vintage, the years whose four quarters it has."""
    values = table.values
    years = values.index.asfreq("Y")
    mean = values.groupby(years).mean()
    complete = values.notna().groupby(years).sum() == 4
    return VintageTable(table.variable, mean.where(complete), table.source + " (annual averages)")


def _annual(frame: pd.DataFrame) -> pd.DataFrame:
    years = frame.index.asfreq("Y")
    counts = frame.notna().groupby(years).sum()
    return frame.groupby(years).mean().where(counts == 4).dropna(how="all")


@cache
def data(country: str) -> tuple[Dataset, VintageTable, Dataset, VintageTable]:
    """(quarterly data, quarterly GDP vintages, annual data, annual GDP vintages): the latest data with ``gdp`` from the
    latest vintage, ``ly`` = 100*log(gdp), and in the annual data the multivariate filter's observed series."""
    table = gdp_vintages(country)
    rest = latest(country)
    q = pd.DataFrame({"gdp": table.latest()}).join(rest, how="inner")
    quarterly = Dataset.from_frame(q).derive(ly="100*log(gdp)", obs_l_gdp="100*log(gdp)",
                                             obs_pi4="100*(cpi/cpi[-4] - 1)", obs_u="unrate")
    yearly = annual_vintages(table)
    a = pd.DataFrame({"gdp": yearly.latest()}).join(_annual(rest), how="inner").dropna()
    annual = Dataset.from_frame(a).derive(ly="100*log(gdp)", obs_l_gdp="100*log(gdp)", obs_pi="100*dlog(cpi)",
                                          obs_u="unrate")
    return quarterly, table, annual, yearly


def mvf_for(annual: Dataset):
    from pymetrix import templates

    frame = annual.frame
    growth = float(frame["obs_l_gdp"].diff().mean())
    return templates.mvf(g_ss=round(growth, 2), u_ss=round(float(frame["obs_u"].mean()), 2))


def mvf_quarterly_for(quarterly: Dataset):
    """Benes et al.'s filter without capacity utilisation, at Table 3's prior modes, with the steady states and the
    steady-state prior's error from the latest data (growth in percent a year)."""
    from pymetrix import templates

    frame = quarterly.frame
    growth = 4 * frame["obs_l_gdp"].diff().dropna()
    return templates.mvf(variant="quarterly", capacity=False, g_ss=round(float(growth.mean()), 2),
                         u_ss=round(float(frame["obs_u"].mean()), 2), ss_prior_sd=round(float(growth.std()) / 3, 2))


@cache
def studies(country: str, real: bool = True) -> dict[str, dict[str, object]]:
    """{"quarterly": {label: RealTimeEstimates}, "annual": {...}}: in real time (``real``) or quasi-real time."""
    quarterly, table, annual, yearly = data(country)
    qv = {"gdp": table} if real else None
    av = {"gdp": yearly} if real else None
    q_ends = (first_end(country), str(quarterly.frame.index[-1]))
    a_ends = (first_end(country, annual=True), str(annual.frame.index[-1]))
    uc = UnobservedComponents("ly", trend="smooth trend", cycle=2, irregular=False)
    return {
        "quarterly": {
            "HP (1600)": real_time(HP(1600), quarterly, q_ends, vintages=qv, variable="ly", label="HP (1600)"),
            "Hamilton (8, 4)": real_time(Hamilton(h=8, p=4), quarterly, q_ends, vintages=qv, variable="ly",
                                         label="Hamilton (8, 4)"),
            "UC (smooth trend, AR(2))": real_time(uc, quarterly, q_ends, vintages=qv, label="UC (smooth trend, AR(2))"),
            "MVF (quarterly)": real_time(mvf_quarterly_for(quarterly), quarterly, q_ends, vintages=qv,
                                         label="MVF (quarterly)"),
        },
        "annual": {
            "HP (100)": real_time(HP(100), annual, a_ends, vintages=av, variable="ly", label="HP (100)"),
            "Hamilton (2, 2)": real_time(Hamilton(h=2, p=2), annual, a_ends, vintages=av, variable="ly",
                                         label="Hamilton (2, 2)"),
            "MVF (annual)": real_time(mvf_for(annual), annual, a_ends, vintages=av, label="MVF (annual)"),
        },
    }


ROWS = ["ends", "mean revision", "standard deviation of revisions", "RMS revision", "correlation", "noise to signal",
        "noise to signal (RMS)", "opposite signs"]


def table(country: str, real: bool = True) -> dict[str, pd.DataFrame]:
    """The revision statistics side by side, a column per method, for each frequency."""
    out = {}
    for freq, by in studies(country, real).items():
        first, *others = by.values()
        out[freq] = first.compare(*others).to_frame().loc[ROWS]
    return out


def markdown(country: str) -> str:
    m = meta(country)
    lines = [f"### {COUNTRIES[country]}" + (" (synthetic stand-in data)" if m["synthetic"] else ""), "",
             f"Data: {m['source']}; retrieved {m['retrieved']}."]
    for real in (True, False):
        for freq, frame in table(country, real).items():
            lines += ["", f"{freq.capitalize()}, {'real time' if real else 'quasi-real time'}:", "",
                      "| statistic | " + " | ".join(frame.columns) + " |",
                      "| --- |" + " --- |" * len(frame.columns)]
            for name, row in frame.iterrows():
                cells = [f"{int(v)}" if name == "ends" else f"{v:.2f}" for v in row.to_numpy(float)]
                lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def first_release_day(table: VintageTable, end: str) -> str:
    return str(table.first_release_dates()[pd.Period(end, freq=table.periods.freqstr)].date())


__all__ = ["COUNTRIES", "FIXTURES", "ROWS", "annual_vintages", "data", "first_end", "first_release_day", "markdown", "meta", "mvf_for",
           "mvf_quarterly_for", "studies", "table"]

if __name__ == "__main__":  # pragma: no cover
    np.set_printoptions(precision=3)
    for c in COUNTRIES:
        print(markdown(c))
