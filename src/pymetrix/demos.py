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
    "capital_inflows": "Surveillance of gross capital inflows to 20 emerging markets (IMF balance of payments, 2008Q1-2026Q2): "
                       "a heatmap of each country's inflows against its own history, by region, and one of the group's "
                       "inflows by type.",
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
    "capital_inflows": ((("types_heatmap", "Graph"), ("inflows_heatmap", "Graph")),
                        "the countries' inflows heatmap is open (inflows by type behind it); Latest shows where each stands now"),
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
    "capital_inflows": ("LoadExample", "GenerateSeries", "ToWide", "MakeSurveillanceHeatmap", "AggregateEntities"),
}

_NK_DATA = '''nk_truth = nk.solve().simulate(120, nk.shock_sd, seed=11)
nk_truth.index = pd.period_range("1995Q1", periods=120, freq="Q", name="time")
data = nk.measurement.apply(Dataset.from_frame(nk_truth))'''

_EM = {"Latin America": "ARG BRA CHL COL MEX PER", "Asia": "CHN IDN IND MYS PAK PHL THA",
       "Europe, Middle East and Africa": "HUN KAZ POL ROU TUR UKR ZAF"}  # the 20 of em_capital_flows, by region
_IMF_LIVE = f'''# The data are a snapshot of the IMF's balance of payments (BPM6) and WEO GDP, installed with pymetrix so this demo
# opens without the network (Dataset.example("em_capital_flows").meta says when it was read). Read live, as
# scripts/make_em_capital_flows.py does (File > Load from connector..., provider sdmx):
#   bop = Dataset.read("sdmx://IMF/IMF.STA,BOP/{'+'.join(sorted(' '.join(_EM.values()).split()))}.L_NIL_T.D_F+P_F3+P_F5+O_F.USD.Q?startPeriod=2008-Q1&entity=COUNTRY")
#   gdp = Dataset.read("sdmx://IMF/IMF.RES,WEO/{'+'.join(sorted(' '.join(_EM.values()).split()))}.NGDPD.A?startPeriod=2008&entity=COUNTRY")'''
_Z_AGAINST = ("2008Q4", "2019Q4")  # the reference span of the z-scores: the first full 4-quarter sum to the eve of COVID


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
    investment) summed over four quarters, as a percentage of GDP. The heatmaps colour each reading by its z-score
    against the same series' own 2008Q4-2019Q4 mean and standard deviation: +2 is two of that period's standard
    deviations above its average, a level, not a change (as Forbes and Warnock's surges and stops are), and not a
    probability (flows are fat-tailed). The heatmap counts higher as worse, so red marks a surge of inflows (the risk of
    overheating and credit booms) and blue a fall towards a sudden stop (the risk of a financing squeeze); both ends are
    watched. Gross inflows are foreigners' flows only: residents' outflows, and so net flows, are not shown.
    """
    from .commands import AggregateEntities, GenerateSeries, LoadExample, MakeSurveillanceHeatmap, ToWide

    s.run_code(_IMF_LIVE)
    s.run(LoadExample("em_capital_flows", name="flows"))
    s.run(GenerateSeries("inflows", "100*movsum(fdi + pdebt + pequity + other, 4)/gdp", data="flows"))
    s.run(ToWide("flows", "inflows", name="by_country"))
    groups = "; ".join(f"{region}: {' '.join(f'inflows_{c}' for c in members.split())}" for region, members in _EM.items())
    rows = ", ".join(f"inflows_{c}" for members in _EM.values() for c in members.split())
    start, end = _Z_AGAINST
    s.run(MakeSurveillanceHeatmap(rows, data="by_country", normalise="zscore", groups=groups, order="group", reference_start=start,
                                  reference_end=end, start=start, name="inflows_heatmap",
                                  title=f"Gross capital inflows, 4-quarter sum, % of GDP: z-score against each country's {start}-{end}"))
    s.run(AggregateEntities("flows", by="time", how="sum", name="em"))
    s.run(GenerateSeries("{x}_gdp", "100*movsum({x}, 4)/gdp", data="em", for_each="fdi pdebt pequity other"))
    s.run(GenerateSeries("total_gdp", "fdi_gdp + pdebt_gdp + pequity_gdp + other_gdp", data="em"))
    s.run(MakeSurveillanceHeatmap("total_gdp, fdi_gdp, pdebt_gdp, pequity_gdp, other_gdp", data="em", normalise="zscore",
                                  reference_start=start, reference_end=end, start=start, name="types_heatmap",
                                  title=f"Gross inflows to the 20 by type, 4-quarter sum, % of their GDP: z-score against {start}-{end}"))
