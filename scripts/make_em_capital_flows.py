"""Build the em_capital_flows example dataset (src/pymetrix/datasets) from the IMF's SDMX service (run from the repository root).

    python scripts/make_em_capital_flows.py

It reads two IMF datasets through pymetrix's own SDMX connector, the same addresses File → Load from connector… writes:

    Dataset.read("sdmx://IMF/IMF.RES,WEO/*.NGDPD.A?startPeriod=2000&entity=COUNTRY")      # GDP, current US dollars
    Dataset.read("sdmx://IMF/IMF.STA,BOP/<countries>.L_NIL_T.D_F+P_F3+P_F5+O_F.USD.Q"
                 "?startPeriod=2000-Q1&entity=COUNTRY")                                        # gross capital inflows
    Dataset.read("sdmx://IMF/IMF.STA,BOP/<countries>.A_NFA_T.D_F+P_F+O_F.USD.Q"
                 "?startPeriod=2000-Q1&entity=COUNTRY")                                        # gross capital outflows

The countries: the 20 largest emerging market and developing economies (the WEO's group: every economy it does not
class as advanced) by 2019 GDP in US dollars whose four gross inflow series are complete from 2008Q1 to the last
quarter given below. The data go back to 2000Q1 where the IMF has them (the surge rules need years of history before
a quarter can be judged), so the panel is balanced from 2008Q1 only. Each country's data are its unbroken run of quarters up to the last
(Malaysia's from 2002Q1; China's from 2007Q1, its portfolio debt being missing in 2006; India's from 2008Q1), blank
before; totals over the countries should start in 2008Q1. Gross inflows are non-residents' net incurrence of liabilities (BPM6 financial account,
liabilities side): direct investment, portfolio debt, portfolio equity and investment fund shares, and other
investment (loans, deposits, trade credit); financial derivatives are left out, as is usual for gross inflows. sdr is
the part of other investment that is the IMF's SDR allocations (August 2009 and August 2021), official, not a market
flow; a quarter the IMF leaves blank is taken as none (India's, Pakistan's and Peru's 2009 allocations are blank).
Gross outflows are residents' net acquisition of financial assets abroad (assets side): direct investment, portfolio
investment (debt and equity together: one or the other is missing in some years for India, Turkey and Ukraine) and
other investment; reserve assets and derivatives are left out, so inflows less outflows are net non-reserve flows.
The outflows have their own unbroken runs (China's from 2005Q1, Pakistan's from 2002Q3), complete from 2008Q1.

Changes from the published data (stated, as the IMF's terms ask): flows and GDP in US dollars millions (the IMF
publishes units); annual GDP repeated in each quarter of its year; the latest WEO year's GDP is its estimate. The
result is committed, so the package and its demo need no network. Needs the network to api.imf.org.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pymetrix import Dataset
from pymetrix.metadata import DatasetMeta, Variable

OUT = Path(__file__).resolve().parents[1] / "src" / "pymetrix" / "datasets" / "em_capital_flows.parquet"
FIRST, BALANCED, LAST = "2000Q1", "2008Q1", "2026Q2"  # the data from FIRST; complete from BALANCED
HOW_MANY = 20
# The WEO's advanced economies (April 2023 onwards: 41); every other economy is an emerging market or developing one
ADVANCED = set("AND AUS AUT BEL CAN CHE CYP CZE DEU DNK ESP EST FIN FRA GBR GRC HKG HRV IRL ISL ISR ITA JPN KOR LTU LUX "
               "LVA MAC MLT NLD NOR NZL PRI PRT SGP SMR SVK SVN SWE TWN USA".split())
TYPES = {"D_F": ("fdi", "Direct investment"), "P_F3": ("pdebt", "Portfolio investment, debt securities"),
         "P_F5": ("pequity", "Portfolio investment, equity and investment fund shares"),
         "O_F": ("other", "Other investment (loans, deposits, trade credit and other)")}
OUT_TYPES = {"D_F": ("fdi_out", "Direct investment"), "P_F": ("portfolio_out", "Portfolio investment (debt and equity)"),
             "O_F": ("other_out", "Other investment (loans, deposits, trade credit and other)")}
SDR = "O_F12_S1N"  # other investment liabilities: SDR allocations (2009Q3, 2021Q3), part of O_F
BOP = "https://data.imf.org (IMF.STA:BOP, Balance of Payments, BPM6)"
WEO = "https://www.imf.org/en/Publications/WEO (IMF.RES:WEO, World Economic Outlook)"


def main() -> None:
    weo = Dataset.read("sdmx://IMF/IMF.RES,WEO/*.NGDPD.A?startPeriod=2000&entity=COUNTRY")
    gdp = weo.frame.iloc[:, 0].unstack("COUNTRY")  # years x countries, US dollars
    weo_vintage = next(iter(weo.variables.values())).vintage
    gdp.index = gdp.index.astype(int) if not isinstance(gdp.index, pd.PeriodIndex) else gdp.index.year
    size = gdp.loc[2019].dropna()
    size = size[[c for c in size.index if len(c) == 3 and c.isalpha() and c.isupper() and c not in ADVANCED]]
    ranked = list(size.sort_values(ascending=False).index[:40])

    key = "+".join(ranked) + ".L_NIL_T." + "+".join(TYPES) + ".USD.Q"
    bop = Dataset.read(f"sdmx://IMF/IMF.STA,BOP/{key}?startPeriod=2000-Q1&entity=COUNTRY")
    bop_vintage = next(iter(bop.variables.values())).vintage
    flows = bop.frame.rename(columns={code.lower(): name for code, (name, _) in TYPES.items()})  # d_f -> fdi ...
    quarters = pd.period_range(FIRST, LAST, freq="Q")
    balanced = pd.period_range(BALANCED, LAST, freq="Q")
    chosen = []
    for country in ranked:
        if country not in flows.index.get_level_values(0):
            continue
        own = flows.loc[country].reindex(balanced)[[v[0] for v in TYPES.values()]]
        if own.notna().all().all() and country in gdp.columns:
            chosen.append(country)
        if len(chosen) == HOW_MANY:
            break
    print("countries:", " ".join(chosen))
    sdr_read = Dataset.read(f"sdmx://IMF/IMF.STA,BOP/{'+'.join(sorted(chosen))}.L_NIL_T.{SDR}.USD.Q?startPeriod=2000-Q1&entity=COUNTRY")
    sdr = sdr_read.frame.iloc[:, 0].unstack(0)  # quarters x countries
    out_read = Dataset.read(f"sdmx://IMF/IMF.STA,BOP/{'+'.join(sorted(chosen))}.A_NFA_T.{'+'.join(OUT_TYPES)}.USD.Q"
                            "?startPeriod=2000-Q1&entity=COUNTRY")
    outflows = out_read.frame.rename(columns={code.lower(): name for code, (name, _) in OUT_TYPES.items()})

    pieces = []
    for country in sorted(chosen):
        own = flows.loc[country].reindex(quarters)[[v[0] for v in TYPES.values()]] / 1e6
        gaps = own.index[own.isna().any(axis=1)]
        if len(gaps):  # each country's unbroken run up to LAST (China's 2006 gap: from 2007Q1), as filters need
            own.loc[: gaps[-1]] = np.nan
        own["sdr"] = sdr.get(country, pd.Series(dtype=float)).reindex(quarters).fillna(0.0).to_numpy() / 1e6
        own.loc[own["fdi"].isna(), "sdr"] = np.nan
        out = outflows.loc[country].reindex(quarters)[[v[0] for v in OUT_TYPES.values()]] / 1e6
        assert out.loc[BALANCED:].notna().all().all(), country
        gaps = out.index[out.isna().any(axis=1)]
        if len(gaps):  # the outflows' own unbroken run
            out.loc[: gaps[-1]] = np.nan
        own = own.join(out)
        own["gdp"] = [gdp.loc[q.year, country] / 1e6 for q in quarters]
        own.insert(0, "country", country)
        own.insert(1, "time", quarters)
        pieces.append(own)
    frame = pd.concat(pieces, ignore_index=True)
    assert np.isfinite(frame["gdp"]).all()

    retrieved = bop_vintage.retrieved.date().isoformat() if bop_vintage and bop_vintage.retrieved else ""
    released = bop_vintage.released.isoformat() if bop_vintage and bop_vintage.released else ""
    weo_released = weo_vintage.released.isoformat() if weo_vintage and weo_vintage.released else ""
    variables = {}
    for code, (name, label) in TYPES.items():
        variables[name] = Variable(name, label=f"Gross inflows: {label} (net incurrence of liabilities)", units="US dollars, millions",
                                   measure="flow", source=f"IMF, Balance of Payments (BPM6): {BOP}",
                                   source_key=f"IMF.STA,BOP/*.L_NIL_T.{code}.USD.Q")
    variables["sdr"] = Variable("sdr", label="SDR allocations (in other investment; the IMF's allocations of 2009Q3 and 2021Q3)",
                                units="US dollars, millions", measure="flow", source=f"IMF, Balance of Payments (BPM6): {BOP}",
                                source_key=f"IMF.STA,BOP/*.L_NIL_T.{SDR}.USD.Q")
    for code, (name, label) in OUT_TYPES.items():
        variables[name] = Variable(name, label=f"Gross outflows: {label} (net acquisition of financial assets)", units="US dollars, millions",
                                   measure="flow", source=f"IMF, Balance of Payments (BPM6): {BOP}",
                                   source_key=f"IMF.STA,BOP/*.A_NFA_T.{code}.USD.Q")
    variables["gdp"] = Variable("gdp", label="GDP, current prices, of the quarter's year (annual, repeated in each quarter)",
                                units="US dollars, millions", measure="flow", source=f"IMF, World Economic Outlook: {WEO}",
                                source_key="IMF.RES,WEO/*.NGDPD.A")
    description = (
        f"Gross capital inflows to and outflows from {len(chosen)} emerging market economies, quarterly, {FIRST}-{LAST} (complete from {BALANCED}): direct investment fdi, "
        "portfolio debt pdebt, portfolio equity pequity and other investment other (non-residents' net incurrence of "
        "liabilities, BPM6), the SDR allocations within other investment sdr (blank taken as zero), gross outflows (residents' net acquisition of financial assets abroad, "
        "reserves and derivatives left out) fdi_out, portfolio_out and other_out, and annual GDP gdp, all in US dollars millions. The 20 largest emerging market and developing "
        f"economies (WEO group) by 2019 US dollar GDP with all four series complete from {BALANCED}; earlier quarters are kept where the IMF has them "
        "unbroken up to the last (inflows: Malaysia from 2002Q1, China 2007Q1, India 2008Q1; outflows: China from 2005Q1, "
        "Pakistan 2002Q3), missing before. "
        "A snapshot of the IMF's data, read through the SDMX connector "
        f"(sdmx://IMF/IMF.STA,BOP/...L_NIL_T.D_F+P_F3+P_F5+O_F+O_F12_S1N.USD.Q, ...A_NFA_T.D_F+P_F+O_F.USD.Q and "
        f"sdmx://IMF/IMF.RES,WEO/...NGDPD.A) on {retrieved}; "
        f"BOP data as updated {released}, WEO of {weo_released} (its latest year's GDP is an estimate). Changes: units to "
        "millions, annual GDP repeated in each quarter, SDR allocations the IMF leaves blank taken as zero, the countries and quarters above kept. scripts/make_em_capital_flows.py "
        "builds it.")
    license = ("Source: International Monetary Fund, Balance of Payments and International Investment Position Statistics "
               "(BOP) and World Economic Outlook database (WEO), https://data.imf.org. Redistributed under the IMF's terms "
               "for data (https://www.imf.org/en/About/copyright-and-terms: users may download, extract, copy, publish and "
               "distribute data with attribution; the changes are stated in the description). Not endorsed by the IMF. "
               "For commercial reuse of IMF data, the IMF asks users to request permission (copyright@imf.org).")
    data = Dataset.from_frame(frame, entity="country", time="time", freq="Q", variables=variables,
                              meta=DatasetMeta(title=f"Gross capital flows of emerging markets, {FIRST}-{LAST} (IMF)",
                                               description=description, license=license,
                                               extra={"retrieved": retrieved, "bop_updated": released, "weo_released": weo_released,
                                                      "countries": sorted(chosen)}))
    data.write(str(OUT))
    print(f"{OUT.name}: {len(frame)} rows, {OUT.stat().st_size} bytes")


if __name__ == "__main__":
    main()
