"""Demo projects: a session built step by step from the app's own commands, ready to explore.

    s = pymetrix.demo("forecast_round")      # File > Open demo project in the app
    s.script()                               # every step as Python
    demos()                                  # the names

Each demo runs the same commands as its course material, so its history, generated script, views and
provenance are those of a real session, and it can be saved, reopened and replayed like any project.
"""

from __future__ import annotations

from typing import Any

from .errors import NotFoundError

__all__ = ["demo", "demos", "headline", "missing", "needs", "title"]

_DEMOS = {
    "forecast_round": "Lab 3: a quarterly VAR forecast round with judgement (sample_macro, 2025Q1-2026Q4).",
    "consumption": "Lecture 1: a consumption function, its diagnostics and a dynamic version (sample_macro).",
    "nk_estimation": "A New Keynesian model estimated on (simulated) data: posterior mode, Metropolis-Hastings, identification "
                     "and the contribution of each observed series.",
    "policy_and_nonlinear": "The zero lower bound (OccBin), optimal policy under commitment and discretion, the best simple rule, "
                            "a parameter sweep, and a growth model at second order.",
    "capital_inflows": "Surveillance of capital flows to 20 emerging markets (IMF balance of payments, 2000Q1-2026Q2): "
                       "how many of four published surge rules flag each country, and how many of their mirror images flag a sudden "
                       "stop, in gross inflows and in net flows; a heatmap of each country's inflows against its own history, by "
                       "region, and one of the group's inflows by type.",
}

_HEADLINES = {  # the windows the app opens with a demo, the last on top, each on the view that shows the work; a note
    "forecast_round": ((("var", "Summary"), ("forecast_round", "Graph")),
                       "the round's fan chart is open (the VAR behind it); its Judgement view shows the adjustment"),
    "consumption": ((("static", "Summary"), ("dynamic", "Summary")),
                    "the dynamic consumption function is open (the static one behind it); see its Diagnostics"),
    "nk_estimation": ((("estimated", "Summary"), ("posterior", "Summary")),
                      "the posterior is open (the mode behind it); identification and contributions are in Objects"),
    "policy_and_nonlinear": ((("commitment", "Graph"), ("zlb_episode", "Graph")),
                             "the zero-lower-bound episode is open (optimal policy behind it); the rest is in Objects"),
    "capital_inflows": ((("inflows_heatmap", "Graph"), ("stops_heatmap", "Graph"), ("surges_heatmap", "Graph")),
                        ("the surge heatmap is open: how many of four published rules flag a surge of gross inflows (sudden "
                         "stops and the inflows heatmap behind it; net flows and inflows by type in Objects); Latest shows "
                         "where each country stands now")),
}

_TITLES = {  # each demo's name for people (the Start window's Demos task); the id is what code uses
    "forecast_round": "Forecast round",
    "consumption": "Consumption function",
    "nk_estimation": "New Keynesian estimation",
    "policy_and_nonlinear": "Policy at the lower bound",
    "capital_inflows": "Capital inflows to emerging markets",
}

_NEEDS = {  # the dialogs (pymetrix.commands names) each demo's steps run: missing() checks they can be had
    "forecast_round": ("LoadExample", "GenerateSeries", "FitVAR", "Forecast", "MakeRound", "AdjustRound"),
    "consumption": ("LoadExample", "FitEquation"),
    "nk_estimation": ("LoadTemplate", "EstimateModel", "RunMCMC", "CheckIdentification", "DataContributions"),
    "policy_and_nonlinear": ("LoadTemplate", "OccasionallyBinding", "SolveOptimalPolicy", "OptimalSimpleRule",
                             "ParameterSweep", "SolveSecondOrder"),
    "capital_inflows": ("LoadExample", "GenerateSeries", "ToWide", "MakeSurveillanceHeatmap", "AggregateEntities", "Filter"),
}

_NK_DATA = '''nk_truth = nk.solve().simulate(120, nk.shock_sd, seed=11)
nk_truth.index = pd.period_range("1995Q1", periods=120, freq="Q", name="time")
data = nk.measurement.apply(Dataset.from_frame(nk_truth))'''

_EM = {"Latin America": "ARG BRA CHL COL MEX PER", "Asia": "CHN IDN IND MYS PAK PHL THA",
       "Europe, Middle East and Africa": "HUN KAZ POL ROU TUR UKR ZAF"}  # the 20 of em_capital_flows, by region
_IMF_LIVE = f'''# The data are a snapshot of the IMF's balance of payments (BPM6) and WEO GDP, installed with pymetrix so this demo
# opens without the network (Dataset.example("em_capital_flows").meta says when it was read). Read live, as
# scripts/make_em_capital_flows.py does (File > Load from connector..., provider sdmx):
#   bop = Dataset.read("sdmx://IMF/IMF.STA,BOP/{'+'.join(sorted(' '.join(_EM.values()).split()))}.L_NIL_T.D_F+P_F3+P_F5+O_F+O_F12_S1N.USD.Q?startPeriod=2000-Q1&entity=COUNTRY")
#   out = Dataset.read("sdmx://IMF/IMF.STA,BOP/{'+'.join(sorted(' '.join(_EM.values()).split()))}.A_NFA_T.D_F+P_F+O_F.USD.Q?startPeriod=2000-Q1&entity=COUNTRY")
#   gdp = Dataset.read("sdmx://IMF/IMF.RES,WEO/{'+'.join(sorted(' '.join(_EM.values()).split()))}.NGDPD.A?startPeriod=2000&entity=COUNTRY")'''
_Z_AGAINST = ("2008Q4", "2019Q4")  # the reference span of the z-scores: the first full 4-quarter sum to the eve of COVID
_GHOSH_CLUSTERS = '''# Ghosh, Qureshi, Kim and Zalduendo's cluster rule: each country's flows (standardised) in three k-means clusters
# (surges, normal flows, outflows); a reading in the cluster with the highest centre is a surge, in the lowest a stop.
# For gross inflows and for net flows. A step in code: the k-means dialog clusters one dataset at a time and shows its
# clusters rather than adding them as a series
from pymetrix import kmeans
flags = {}
for series, prefix in (("inflows", ""), ("net_gdp", "net_")):
    top, bottom = [], []
    for country, own in flows[series].dropna().groupby(level="country"):
        km = kmeans(own.droplevel("country").to_frame(), [series], k=3)
        top.append((km.labels == km.centres[series].idxmax()).astype(float).rename(country))
        bottom.append((km.labels == km.centres[series].idxmin()).astype(float).rename(country))
    for name, x in ((f"{prefix}ghosh_clusters", top), (f"{prefix}ghosh_clusters_stop", bottom)):
        flags[name] = pd.concat(x, axis=1).stack().swaplevel().rename_axis(["country", "time"]).reindex(flows.frame.index)
flows = flows.with_series(**flags)'''
_SURGES_FROM = "2007Q1"  # the surge heatmap's first column: Forbes-Warnock's rule needs 27 quarters of history (from 2000Q1)


def demos() -> dict[str, str]:
    """The demo projects: name -> what it shows."""
    return dict(_DEMOS)


def headline(name: str) -> tuple[tuple[tuple[str, str], ...], str]:
    """What a demo shows first: its result windows, as (object, view) pairs to open in order (the last on top), and a
    note on what is open and where to go next. Nothing for an unknown demo."""
    return _HEADLINES.get(name, ((), ""))


def title(name: str) -> str:
    """A demo's title for people ("Forecast round"); a demo without one (a plugin's) is called by its id."""
    return _TITLES.get(name, name)


def needs(name: str) -> tuple[str, ...]:
    """The dialogs a demo's steps run (their ``pymetrix.commands`` names); nothing for an unknown demo."""
    return _NEEDS.get(name, ())


def missing(name: str) -> dict[str, str]:
    """What a demo needs that this installation cannot give: dialog name -> why (a plugin's install line, from the
    name's own message), empty when the demo can be opened. Checked by importing each dialog as the demo's steps do,
    so a plugin is found however it was installed; nothing is run."""
    from . import commands

    out = {}
    for dialog in needs(name):
        try:
            getattr(commands, dialog)
        except AttributeError as exc:  # a plugin's dialog without the plugin: its message says how to install it
            out[dialog] = str(exc)
    return out


def demo(name: str = "forecast_round") -> Any:
    """A new session with the demo's steps already run."""
    from .commands import AdjustRound, FitEquation, FitVAR, Forecast, GenerateSeries, LoadExample, MakeRound, Session

    if name not in _DEMOS:
        raise NotFoundError(f"no demo {name!r}; demos: {', '.join(_DEMOS)}")
    s = Session()
    s.demo = name
    if name in ("nk_estimation", "policy_and_nonlinear"):
        _models(s, name)
        s.dirty = False  # as opened: nothing changed yet
        return s
    if name == "capital_inflows":
        _capital_inflows(s)
        s.dirty = False
        return s
    s.run(LoadExample())
    if name == "forecast_round":
        for series, formula in (("ly", "log(y)"), ("lc", "log(c)"), ("li", "log(i)")):
            s.run(GenerateSeries(series, formula))
        s.run(FitVAR("ly, lc, li", lags="2"))
        s.run(Forecast("var", "2025Q1", "2026Q4", name="fc"))
        s.run(MakeRound("fc", "2024Q4 round"))
        s.run(AdjustRound("forecast_round", "ly", "2025Q1=-0.004, 2025Q2=-0.002", "port strike cuts output in early 2025"))
    else:
        s.run(FitEquation("c ~ y", name="static"))
        s.run(FitEquation("c ~ y + c[-1]", name="dynamic"))
    s.dirty = False  # as opened: nothing changed yet
    return s


def _models(s: Any, name: str) -> None:
    """The modelling demos: each step a dialog command (data simulated by a typed step), as in the app."""
    from .commands import (CheckIdentification, DataContributions, EstimateModel, LoadTemplate, OccasionallyBinding,  # pymetrix-macro's
                           OptimalSimpleRule, ParameterSweep, RunMCMC, SolveOptimalPolicy, SolveSecondOrder)

    if name == "nk_estimation":
        s.run(LoadTemplate("new_keynesian", name="nk"))
        s.run_code(_NK_DATA)
        s.run(EstimateModel("nk", estimate="kappa, rho, sd_ei",
                            priors="kappa=Gamma(0.15, 0.05); rho=Beta(0.7, 0.1); sd_ei=InvGamma1(0.2, inf)", name="estimated"))
        s.run(RunMCMC("estimated", draws=1000, chains=2, seed=1, name="posterior"))
        s.run(CheckIdentification("estimated"))
        s.run(DataContributions("estimated", horizon=8))
        return
    s.run(LoadTemplate("new_keynesian", params="lower_bound=0", name="nk_zlb"))
    s.run(OccasionallyBinding("nk_zlb", "ey[1:4]=-2.5", periods=20, anticipated=True, name="zlb_episode"))
    s.run(LoadTemplate("new_keynesian", name="nk"))
    s.run(SolveOptimalPolicy("nk", "i", "pi=1, y=0.25", kind="commitment", name="commitment"))
    s.run(SolveOptimalPolicy("nk", "i", "pi=1, y=0.25", kind="discretion", name="discretion"))
    s.run(OptimalSimpleRule("nk", "phi_pi, phi_y", "pi=1, y=0.25", lower="phi_pi=1.01, phi_y=0", upper="phi_pi=10, phi_y=5"))
    # output's response to a cost-push shock doubles across phi_pi; to a demand shock it barely moves (see the help)
    s.run(ParameterSweep("nk", "phi_pi", "1.2, 1.5, 2, 3", what="irf", periods=12, response="y", shock="epi"))
    s.run(LoadTemplate("rbc", name="rbc"))
    s.run(SolveSecondOrder("rbc", name="rbc_second"))


def _capital_inflows(s: Any) -> None:
    """Gross capital inflows to emerging markets: each step a dialog command, on the IMF snapshot.

    Inflows are non-residents' net incurrence of liabilities (direct, portfolio debt, portfolio equity and other
    investment), less the IMF's SDR allocations of 2009 and 2021, which sit in other investment but are official, not
    market flows: foreigners' flows. Net flows are inflows less residents' outflows (their net acquisition of direct,
    portfolio and other investment abroad), reserves and derivatives left out: positive when more comes in than goes
    out. Both as 4-quarter sums, % of GDP. Gross inflows show what foreigners do; net flows, the financing the
    economy gets on balance, which residents' outflows can offset (a surge of inflows matched by outflows adds little).

    The surge heatmap counts, for each country and quarter, how many of four published rules flag a surge, each
    applied to the country's own data from 2000 (or its first unbroken quarter):

    - Forbes and Warnock (2012, "Capital flow waves", Journal of International Economics 88(2)): the year-on-year
      change in the 4-quarter sum of inflows (US dollars) more than two standard deviations above its mean over the
      last 20 quarters (the quarter itself included). Their episodes also take in the quarters either side above one
      standard deviation; this flags only the core quarters;
    - Ghosh, Qureshi, Kim and Zalduendo (2014, "Surges", Journal of International Economics 92(2); IMF Working Paper
      12/22), two rules: inflows as % of GDP in the top 30% of both the country's own readings and those of all 20
      countries (threshold); and in the highest of three k-means clusters of the country's own readings (clusters:
      surges, normal flows and outflows). They use net flows, annually, less official loans to government and
      exceptional financing; this applies their rules to gross flows less SDR allocations, quarterly. Both use the
      whole sample, so a quarter's flags can change as later data arrive;
    - Hamilton's regression filter (2018, Review of Economics and Statistics 100(5)): inflows as % of GDP more than one
      standard deviation (the country's) above the filter's trend, the part of the reading that could not be
      predicted two years earlier. Hamilton proposes the filter, not this rule, which is the one the HP-filter
      literature uses (a deviation from trend of more than one standard deviation).

    The same four rules are applied to net flows, Ghosh et al.'s own measure (the change rule on net flows is close to
    the one Calvo, Izquierdo and Mejia (2004) use for sudden stops, which Forbes and Warnock adapted to gross flows).

    The count is 0 to 4, blank until all four rules can be applied. Agreement is evidence, not proof: the rules share
    the data (the two of Ghosh et al. most of all), and a country with a short history has few readings to be unusual
    against.

    The sudden-stop heatmap counts the same rules read at the other end: Forbes and Warnock's stops (the change more
    than two standard deviations below its mean); Ghosh et al.'s outflows (the bottom 30% of both distributions, and
    the lowest of the three clusters); and the Hamilton cycle more than one standard deviation below trend. Gross
    inflows measure foreigners' flows, so these are stops in foreign financing (Forbes and Warnock's "stops"), not
    the falls in net flows of the sudden-stop literature that follows Calvo: the net-flow heatmaps show those.

    The two inflow heatmaps colour each reading by its z-score against the same series' own 2008Q4-2019Q4 mean and
    standard deviation: +2 is two of that period's standard deviations above its average, a level, not a change (as
    the surge rules' are), and not a probability (flows are fat-tailed). The heatmap counts higher as worse, so red
    marks a surge of inflows (the risk of overheating and credit booms) and blue a fall towards a sudden stop (the risk
    of a financing squeeze); both ends are watched. Totals over the 20 start in 2008, the first year all 20 report.
    """
    from .commands import AggregateEntities, Filter, GenerateSeries, LoadExample, MakeSurveillanceHeatmap, ToWide

    s.run_code(_IMF_LIVE)
    s.run(LoadExample("em_capital_flows", name="flows"))
    s.run(GenerateSeries("other", "other - sdr", data="flows", replace=True))  # SDR allocations out
    s.run(AggregateEntities("flows", by="time", how="sum", name="em"))
    s.run(GenerateSeries("total", "fdi + pdebt + pequity + other", data="flows"))
    s.run(GenerateSeries("inflows", "100*movsum(total, 4)/gdp", data="flows"))
    s.run(GenerateSeries("net", "total - fdi_out - portfolio_out - other_out", data="flows"))  # net non-reserve flows
    s.run(GenerateSeries("net_gdp", "100*movsum(net, 4)/gdp", data="flows"))
    s.run(ToWide("flows", "inflows", name="by_country"))
    groups = "; ".join(f"{region}: {' '.join(f'inflows_{c}' for c in members.split())}" for region, members in _EM.items())
    rows = ", ".join(f"inflows_{c}" for members in _EM.values() for c in members.split())
    start, end = _Z_AGAINST
    s.run(MakeSurveillanceHeatmap(rows, data="by_country", normalise="zscore", groups=groups, order="group", reference_start=start,
                                  reference_end=end, start=start, name="inflows_heatmap",
                                  title=f"Gross capital inflows, 4-quarter sum, % of GDP: z-score against each country's {start}-{end}"))
    s.run(GenerateSeries("{x}_gdp", "100*movsum({x}, 4)/gdp", data="em", for_each="fdi pdebt pequity other", start=start))
    s.run(GenerateSeries("total_gdp", "fdi_gdp + pdebt_gdp + pequity_gdp + other_gdp", data="em"))
    s.run(MakeSurveillanceHeatmap("total_gdp, fdi_gdp, pdebt_gdp, pequity_gdp, other_gdp", data="em", normalise="zscore",
                                  reference_start=start, reference_end=end, start=start, name="types_heatmap",
                                  title=f"Gross inflows to the 20 by type, 4-quarter sum, % of their GDP: z-score against {start}-{end}"))
    # four published surge rules, each a 0/1 series per country (see the docstring), their mirror images for sudden
    # stops, and how many agree; for gross inflows (inflows, of total) and net flows (net_gdp, of net)
    for prefix, level, flow in (("", "inflows", "total"), ("net_", "net_gdp", "net")):
        s.run(GenerateSeries(f"{prefix}change", f"movsum({flow}, 4) - movsum({flow}, 4)[-4]", data="flows"))
        s.run(GenerateSeries(f"{prefix}forbes_warnock", f"movzscore({prefix}change, 20) > 2", data="flows"))
        s.run(GenerateSeries(f"{prefix}forbes_warnock_stop", f"movzscore({prefix}change, 20) < -2", data="flows"))
        s.run(GenerateSeries(f"{prefix}ghosh_threshold", f"(rank({level}, country) > 0.7*count({level}, country)) and "
                                                          f"(rank({level}) > 0.7*count({level}))", data="flows"))
        s.run(GenerateSeries(f"{prefix}ghosh_threshold_stop", f"(rank({level}, country) <= 0.3*count({level}, country)) and "
                                                               f"(rank({level}) <= 0.3*count({level}))", data="flows"))
        s.run(Filter(level, data="flows", method="Hamilton"))
        s.run(GenerateSeries(f"{prefix}hamilton", f"{level}_cycle > sd({level}_cycle, country)", data="flows"))
        s.run(GenerateSeries(f"{prefix}hamilton_stop", f"{level}_cycle < -sd({level}_cycle, country)", data="flows"))
    s.run_code(_GHOSH_CLUSTERS)
    for prefix in ("", "net_"):
        for what, end in (("surges", ""), ("stops", "_stop")):
            rules = " + ".join(f"{prefix}{rule}{end}" for rule in ("forbes_warnock", "ghosh_threshold", "ghosh_clusters", "hamilton"))
            s.run(GenerateSeries(f"{prefix}{what}", rules, data="flows"))
    s.run(ToWide("flows", "surges, stops, net_surges, net_stops", name="counts"))
    for what, title in (("net_stops", "Sudden stops of net capital flows"), ("net_surges", "Surges of net capital flows"),
                        ("stops", "Sudden stops of gross capital inflows"), ("surges", "Surges of gross capital inflows")):
        groups = "; ".join(f"{region}: {' '.join(f'{what}_{c}' for c in members.split())}" for region, members in _EM.items())
        rows = ", ".join(f"{what}_{c}" for members in _EM.values() for c in members.split())
        s.run(MakeSurveillanceHeatmap(rows, data="counts", normalise="level", thresholds="0.5, 1.5, 2.5, 3.5", groups=groups,
                                      order="group", composite="none", start=_SURGES_FROM, name=f"{what}_heatmap",
                                      title=f"{title}: how many of four published rules flag one (0 to 4)"))
