"""The multivariate filter for potential output, ``templates.mvf``: the annual model of Blagrave, Garcia-Saltos, Laxton
and Zhang (2015, IMF Working Paper 15/79; "Blagrave", page numbers the paper's). Its defaults against the paper's
Tables B1 and B2; its equations 10-11, consensus forecasts as observations of the model's expectations, on synthetic
data (the real ones are proprietary); the validation checks of docs/design/multivariate-filter.md, section 9: (1) the Hodrick-Prescott
filter as an exact special case, and (2) recovery from data simulated from the template (the smoothed variables'
standard errors cover the truth as often as they should; the posterior mode recovers the parameters); the model file
that ships with it, written in IRIS's syntax and read back; and the template in the app's Template model dialog."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, Scenario, read_iris, templates
from pymetrix.errors import NotFoundError, SpecificationError
from pymetrix.filters import hp_trend

TRUE = {"theta": 0.1, "phi": 0.6, "lambda_": 0.25, "beta": 0.25, "tau1": 0.2, "tau2": 0.2, "sd_e_pi": 1.0}


@pytest.fixture(scope="module")
def mvf():
    return templates.mvf()


def simulate(template, years: int = 40, seed: int = 20261206) -> tuple[pd.DataFrame, Dataset]:
    """The model's variables and its observed series over ``years`` years from 1980, every shock drawn at its size."""
    rng = np.random.default_rng(seed)
    periods = pd.period_range("1980", periods=years, freq="Y", name="time")
    span = (str(periods[0]), str(periods[-1]))
    shocks = {s: {str(p): v for p, v in zip(periods, rng.normal(0, sd, years))} for s, sd in template.shock_sd.items()}
    truth = template.solve().solve(None, span, Scenario(set=shocks, unanticipated=list(shocks))).frame.loc[span[0]:span[1]]
    observed = {m.observable: truth[m.text.split("=")[1].strip()] for m in template.measurement.measurements}
    return truth, Dataset.from_frame(pd.DataFrame(observed))


def test_the_defaults_are_blagraves_priors_and_calibration(mvf):
    """Table B1 (p. 24): the priors of the estimated parameters, the same for every country (tau1 and tau2: 0.1-0.3, the
    middle taken); Table B2 (p. 25): tau3 = tau4 = 0.1 and the shock sizes, advanced economies (the middle of each range)
    and emerging markets."""
    values = mvf.model.parameters.values()
    assert {k: values[k] for k in ("beta", "lambda_", "phi", "theta", "tau1", "tau2", "tau3", "tau4")} == {
        "beta": 0.25, "lambda_": 0.25, "phi": 0.6, "theta": 0.1, "tau1": 0.2, "tau2": 0.2, "tau3": 0.1, "tau4": 0.1}
    for name in ("beta", "lambda_", "phi", "theta", "tau1", "tau2"):  # labelled, bounded, with a prior at Table B1's value
        spec = mvf.model.spec(name)
        assert "Table B1" in spec.label and spec.prior is not None and spec.prior.mean == pytest.approx(values[name])
        assert spec.bounds[0] == 0
    assert mvf.model.spec("lambda_").bounds == (0, 0.5)  # a unique solution of the Phillips curve
    advanced = {"e_y_gap": (0.8, 1.0), "e_l_gdp_bar": (0.1, 0.4), "e_g_bar": (0.2, 0.4), "e_u_gap": (0.3, 0.5),
                "e_u_bar": (0.1, 0.3), "e_g_u_bar": (0.1, 0.2)}
    for shock, (low, high) in advanced.items():
        assert mvf.shock_sd[shock] == pytest.approx((low + high) / 2)
    emerging = templates.mvf(emerging=True).shock_sd
    assert {k: emerging[k] for k in advanced} == {"e_y_gap": 1.0, "e_l_gdp_bar": 0.5, "e_g_bar": 0.5, "e_u_gap": 0.8,
                                                  "e_u_bar": 0.3, "e_g_u_bar": 0.3}
    # what the paper estimates is what estimate() frees; the other shock sizes are calibrated, as Table B2's
    assert mvf.estimated == ("theta", "phi", "lambda_", "beta", "tau1", "tau2", "sd_e_pi")
    assert mvf.growth and mvf.measurement.observables == ("obs_l_gdp", "obs_pi", "obs_u")


def test_the_balanced_growth_path(mvf):
    """Gaps zero; potential output and GDP grow by g_ss a year (100*log); unemployment and the NAIRU at u_ss."""
    m = templates.mvf(g_ss=1.8, u_ss=6.5)
    assert m.check().ok
    ss = m.steady_state()
    assert {k: ss[k] for k in ("y_gap", "u_gap", "g_u_bar")} == pytest.approx({"y_gap": 0, "u_gap": 0, "g_u_bar": 0}, abs=1e-9)
    assert {k: ss[k] for k in ("g_bar", "u_bar", "u")} == pytest.approx({"g_bar": 1.8, "u_bar": 6.5, "u": 6.5}, abs=1e-9)
    assert ss.growth == pytest.approx({"l_gdp": 1.8, "l_gdp_bar": 1.8}, abs=1e-9)
    assert "pi" in ss.undetermined  # a unit root: the Phillips curve's coefficients on inflation sum to one


def test_the_blocks_and_the_variants():
    """inflation=False and unemployment=False leave out equation 5 and equations 6-9 (the steps of Blagrave's Figure 2)."""
    output = templates.mvf(inflation=False, unemployment=False)
    assert set(output.model.endogenous) == {"l_gdp", "l_gdp_bar", "g_bar", "y_gap"}
    assert output.measurement.observables == ("obs_l_gdp",) and output.estimated == ("theta", "phi")
    assert templates.mvf(unemployment=False).measurement.observables == ("obs_l_gdp", "obs_pi")
    assert "e_pi" not in templates.mvf(inflation=False).shocks
    with pytest.raises(SpecificationError, match="'quarterly'"):
        templates.mvf(variant="monthly")
    with pytest.raises(SpecificationError, match="omega belong to the quarterly variant"):
        templates.mvf(omega=0.5)
    with pytest.raises(SpecificationError, match="phi belong to the annual variant"):
        templates.mvf(variant="quarterly", phi=0.5)
    with pytest.raises(SpecificationError, match="consensus belong to the annual variant"):
        templates.mvf(variant="quarterly", consensus="growth")
    with pytest.raises(NotFoundError, match="mvf_annual, mvf_quarterly"):
        templates.model_file("mvf_monthly")


def test_consensus_forecasts_observe_the_models_expectations():
    """Blagrave's equations 10-11 (pp. 8-9): the consensus forecast made in year t of year t + j is an observation of the
    model's expectation in year t, E_t x(t+j), with an error whose size is estimated. The expectations are variables
    defined by leads, so the rational-expectations solution makes them exactly the expectations: after a shock in year 0,
    the response of growth_e<j> in year h is that of growth in year h + j (nothing more is learnt after year 0)."""
    m = templates.mvf(consensus="both")
    assert m.measurement.observables == ("obs_l_gdp", "obs_pi", "obs_u", *(f"obs_growth_c{j}" for j in range(6)), "obs_pi_c0", "obs_pi_c1")
    assert m.estimated[-8:] == (*(f"sd_obs_growth_c{j}" for j in range(6)), "sd_obs_pi_c0", "sd_obs_pi_c1")
    assert m.model.spec("sd_obs_growth_c3").prior is not None and m.model.spec("sd_obs_pi_c1").bounds == (0, float("inf"))
    irf = m.solve().irf(20)
    names = list(irf.responses)
    for shock in ("e_y_gap", "e_g_bar", "e_pi"):
        s = list(irf.shocks).index(shock)
        growth = irf.values[:, names.index("growth"), s]
        for j in range(1, 6):
            np.testing.assert_allclose(irf.values[:-j, names.index(f"growth_e{j}"), s], growth[j:], rtol=0, atol=1e-10)
        np.testing.assert_allclose(irf.values[:-1, names.index("pi_e1"), s], irf.values[1:, names.index("pi"), s], rtol=0, atol=1e-10)
    assert templates.mvf(consensus="growth").measurement.observables[-1] == "obs_growth_c5"
    assert templates.mvf(consensus=["inflation"]).measurement.observables[-2:] == ("obs_pi_c0", "obs_pi_c1")
    with pytest.raises(SpecificationError, match="'growth', 'inflation' or 'both'"):
        templates.mvf(consensus="gdp")
    with pytest.raises(SpecificationError, match="inflation=True"):
        templates.mvf(consensus="inflation", inflation=False)


@pytest.mark.reference("templates", ref="the model's true expectations, simulated (50 samples of 40 years)",
                       what="the last year's output gap filtered with and without synthetic consensus forecasts (the true "
                            "expectations plus noise of 0.3); with errors made huge the forecasts change nothing",
                       tol="root mean square error lower with them; 1e-6 without their weight")
def test_consensus_forecasts_sharpen_the_end_of_the_sample():
    """With consensus forecasts that are the model's true expectations plus noise, the filtered gap in the last year,
    the one policy uses, is closer to the truth than without them (Blagrave et al.'s reason to add them, p. 8); with
    errors so large they carry no weight, the filter is the one without them. On synthetic data: the real series are
    proprietary (decision 2 of docs/design/multivariate-filter.md)."""
    plain, with_c = templates.mvf(), templates.mvf(consensus="both")
    noise = {f"obs_growth_c{j}": 0.3 for j in range(6)} | {"obs_pi_c0": 0.3, "obs_pi_c1": 0.3}
    sharp, vague = with_c.system(measurement_sd=noise), with_c.system(measurement_sd={k: 1e6 for k in noise})
    errors: dict[str, list[float]] = {"without": [], "with": []}
    for r in range(50):
        truth, data = simulate(with_c, 40, seed=500 + r)
        rng = np.random.default_rng(900 + r)
        frame = data.frame.drop(columns=list(noise)) if set(noise) <= set(data.frame.columns) else data.frame
        consensus = frame.assign(**{k: truth["growth" if k == "obs_growth_c0" else "pi" if k == "obs_pi_c0" else
                                              k.replace("obs_growth_c", "growth_e").replace("obs_pi_c", "pi_e")].to_numpy(float)
                                       + rng.normal(0, 0.3, len(frame)) for k in noise})
        without = plain.system().filter(Dataset.from_frame(frame))
        withcons = sharp.filter(Dataset.from_frame(consensus))
        errors["without"].append(float(without["y_gap"].iloc[-1] - truth["y_gap"].iloc[-1]))
        errors["with"].append(float(withcons["y_gap"].iloc[-1] - truth["y_gap"].iloc[-1]))
        if r == 0:
            weightless = vague.filter(Dataset.from_frame(consensus))
            np.testing.assert_allclose(weightless["y_gap"].to_numpy(float), without["y_gap"].to_numpy(float), rtol=0, atol=1e-6)
    rmse = {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in errors.items()}
    assert rmse["with"] < 0.9 * rmse["without"], rmse


@pytest.mark.reference("templates", ref="pymetrix.filters.hp_trend (the HP filter's normal equations, solved directly)",
                       what="smoothed potential output of the MVF with output alone, theta = phi = 0, no level shock, "
                            "against the HP trend with lambda = 1600 on 100*log GDP of sample_macro", tol="1e-8")
def test_check_1_the_hp_filter_is_a_special_case():
    """docs/design/multivariate-filter.md, section 9, check 1. Blagrave's equations 1-4 with theta = 0 (potential growth
    a random walk), phi = 0 (the gap white noise) and no level shock are the HP filter's state-space form: the second
    difference of potential is the growth shock, and lambda is the ratio of the gap's shock variance to the growth
    shock's (40^2 / 1^2 = 1600). The exact diffuse start (potential and its growth diffuse in the year before the data,
    the gap from its distribution) makes the smoothed potential the HP trend; with the first period's gap diffuse
    instead, the first periods would be off by about 0.1."""
    y = 100 * np.log(Dataset.example("sample_macro").frame["y"])
    hp = templates.mvf(inflation=False, unemployment=False, theta=0, phi=0,
                       shock_sd={"e_l_gdp_bar": 0.0, "e_g_bar": 1.0, "e_y_gap": 40.0})
    smoothed = hp.system().filter(Dataset.from_frame(pd.DataFrame({"obs_l_gdp": y})))
    trend = hp_trend(y.to_numpy(float), 1600)
    assert np.max(np.abs(smoothed["l_gdp_bar"].to_numpy(float) - trend)) < 1e-8
    assert np.max(np.abs(smoothed["y_gap"].to_numpy(float) - (y.to_numpy(float) - trend))) < 1e-8
    # and with annual data's usual lambda of 100 (a ratio of 10)
    annual = hp.system(shock_sd={"e_y_gap": 10.0}).filter(Dataset.from_frame(pd.DataFrame({"obs_l_gdp": y})))
    assert np.max(np.abs(annual["l_gdp_bar"].to_numpy(float) - hp_trend(y.to_numpy(float), 100))) < 1e-8


@pytest.mark.reference("templates", ref="the smoother's own variances at the true parameters (100 simulated samples of 40 years)",
                       what="share of years in which the truth is within 1.645 standard errors of the smoothed gap, "
                            "potential output and growth and the NAIRU", tol="0.87 to 0.93 (90% nominal)")
def test_check_2_the_standard_errors_cover_the_truth(mvf):
    """docs/design/multivariate-filter.md, section 9, check 2, filter uncertainty: at the parameters the data were
    simulated from, the 90% bands of filter(..., se=True) cover the true gap, potential output and growth and the NAIRU
    in about 90% of the years (91.2%, 91.2%, 90.3% and 90.4% when written)."""
    system = mvf.system()
    hits: dict[str, list[np.ndarray]] = {v: [] for v in ("y_gap", "l_gdp_bar", "g_bar", "u_bar")}
    for r in range(100):
        truth, data = simulate(mvf, 40, seed=100 + r)
        smoothed = system.filter(data, se=True)
        for v, h in hits.items():
            h.append(np.abs(smoothed[v].to_numpy(float) - truth[v].to_numpy(float)) <= 1.645 * smoothed[f"{v}_se"].to_numpy(float))
    coverage = {v: float(np.mean(h)) for v, h in hits.items()}
    assert all(0.87 <= c <= 0.93 for c in coverage.values()), coverage


def test_one_sample_estimated(mvf):
    """The posterior mode on one simulated sample of 60 years: what estimate() frees, each with a standard error, the
    truth within three of them; the smoothed gap and its band."""
    truth, data = simulate(mvf, 60, seed=1000)  # the first sample of the slow test below
    fit = mvf.estimate(data)
    assert fit.params.names == mvf.estimated and fit.method == "posterior mode" and fit.provenance.converged
    for name, value, se in zip(fit.params.names, fit.params.values, fit.params.se):
        assert np.isfinite(se) and abs(value - TRUE[name]) <= 3 * se, (name, value, se)
    smoothed = fit.system.filter(data, se=True)
    assert np.corrcoef(smoothed["y_gap"].to_numpy(float), truth["y_gap"].to_numpy(float))[0, 1] > 0.8
    assert (smoothed["y_gap_se"] > 0).all() and smoothed["y_gap_se"].iloc[-1] > smoothed["y_gap_se"].iloc[30]  # wider at the end
    assert {"g_bar_se", "u_bar_se", "pi_se"} <= set(smoothed.names) and "dl_gdp" in smoothed.names


@pytest.mark.slow  # some 4 to 5 minutes: 100 estimations
@pytest.mark.reference("templates", ref="the parameters the data were simulated from (100 samples of 60 years)",
                       what="share of samples in which each estimated parameter is within 1.645 standard errors of its "
                            "posterior mode; the smoothed gap's 90% band at the estimates", tol="0.8 or more")
def test_check_2_recovery_over_100_samples(mvf):
    """docs/design/multivariate-filter.md, section 9, check 2: the posterior mode recovers the parameters within their
    bands, and the smoothed gap's band at the estimated parameters still covers the truth about 90% of the time. The
    priors are centred at the truth (the template's defaults), so the bands cover it at least as often as nominal."""
    inside: dict[str, list[bool]] = {k: [] for k in TRUE}
    gap = []
    for r in range(100):
        truth, data = simulate(mvf, 60, seed=1000 + r)
        fit = mvf.estimate(data)
        for name, value, se in zip(fit.params.names, fit.params.values, fit.params.se):
            inside[name].append(bool(np.isfinite(se) and abs(value - TRUE[name]) <= 1.645 * se))
        smoothed = fit.system.filter(data, se=True)
        gap.append(np.mean(np.abs(smoothed["y_gap"].to_numpy(float) - truth["y_gap"].to_numpy(float))
                           <= 1.645 * smoothed["y_gap_se"].to_numpy(float)))
    coverage = {k: float(np.mean(v)) for k, v in inside.items()}
    assert all(c >= 0.8 for c in coverage.values()), coverage
    assert 0.8 <= float(np.mean(gap)) <= 0.95


TO_FILE = {"l_gdp": "L_GDP", "l_gdp_bar": "L_GDP_BAR", "y_gap": "L_GDP_GAP", "g_bar": "G", "pi": "PIE", "u": "UNR",
           "u_bar": "UNR_BAR", "u_gap": "UNR_GAP", "g_u_bar": "G_UNR_BAR"}
SHOCKS_TO_FILE = {"e_y_gap": "RES_Y", "e_l_gdp_bar": "RES_LGDP_BAR", "e_g_bar": "RES_G", "e_pi": "RES_PIE",
                  "e_u_gap": "RES_UNR_GAP", "e_u_bar": "RES_UNR_BAR", "e_g_u_bar": "RES_G_UNR_BAR"}


@pytest.mark.reference("templates", "read_iris", ref="the model written from Blagrave's equations 1-9 in IRIS's syntax (models/data/mvf_annual.model)",
                       what="impulse responses of every variable to every shock, shock sizes, the growth path, the smoothed "
                            "variables and their standard errors on simulated data", tol="1e-10 (responses), 1e-8 (smoothed)")
def test_the_model_file_reads_back_as_the_template(mvf):
    """models/data/mvf_annual.model is the same model with the paper's Table B2 shock names, written with the gap's
    definition and its dynamics as two equations, as the paper has them; read with read_iris it is the template."""
    read = read_iris(templates.model_file("mvf_annual"), growth=True)
    assert "Blagrave" in read.description and read.growth
    assert {SHOCKS_TO_FILE[s]: sd for s, sd in mvf.shock_sd.items()} == read.shock_sd
    mine, theirs = mvf.steady_state(), read.steady_state()
    assert {TO_FILE[k]: v for k, v in mine.growth.items()} == pytest.approx(theirs.growth, abs=1e-10)
    a, b = mvf.solve().irf(30), read.solve().irf(30)
    for v, w in TO_FILE.items():
        for s, t in SHOCKS_TO_FILE.items():
            np.testing.assert_allclose(a.values[:, list(a.responses).index(v), list(a.shocks).index(s)],
                                       b.values[:, list(b.responses).index(w), list(b.shocks).index(t)], rtol=0, atol=1e-10)
    _, data = simulate(mvf, 40)
    renamed = Dataset.from_frame(data.frame.rename(columns={"obs_l_gdp": "OBS_L_GDP", "obs_pi": "OBS_PIE", "obs_u": "OBS_UNR"}))
    one, other = mvf.system().filter(data, se=True), read.system().filter(renamed, se=True)
    for v, w in TO_FILE.items():
        if v == "pi":  # its level is undetermined in the steady state: the two start from different guesses
            continue
        np.testing.assert_allclose(one[v].to_numpy(float), other[w].to_numpy(float), rtol=0, atol=1e-8, err_msg=v)
        np.testing.assert_allclose(one[f"{v}_se"].to_numpy(float), other[f"{w}_se"].to_numpy(float), rtol=0, atol=1e-8, err_msg=v)


def test_in_the_template_model_dialog():
    from pymetrix.commands import LoadTemplate, Session

    s = Session()
    s.run(LoadTemplate("mvf", params="g_ss=1.8, u_ss=6.5, unemployment=0", name="mvf"))
    made = s.objects["mvf"]
    assert made.name == "mvf" and made.measurement.observables == ("obs_l_gdp", "obs_pi")
    assert made.model.parameters.values()["g_ss"] == 1.8
    assert "templates.mvf(" in s.history[-1].command.to_code()


def test_filtering_with_the_fits_system_in_typed_code_replays(tmp_path):
    """``fit.system.filter(...)`` typed in the Immediate window is recorded as that expression on ``fit``, not with the
    system written out by value (its arrays as ``array(...)``, which the script cannot run), so the script and a
    project saved from the session both give the same potential output again."""
    from pymetrix.commands import Session, load_project, save_project

    s = Session()
    s.run_code('data = Dataset.example("sample_open_economy")')
    s.run_code('annual = data.to_freq("Y", how="mean").derive(obs_pi="obs_l_cpi - obs_l_cpi[-1]")')
    s.run_code('fit = templates.mvf(unemployment=False, g_ss=3).estimate(annual)')
    s.run_code('potential = fit.system.filter(annual, se=True)')
    record = s.history[-1]
    assert type(record.command).__name__ == "Call" and record.code == "potential = fit.system.filter(annual, se=True)"
    assert "array(" not in s.script()
    namespace = dict(s.initial)
    exec(s.script(), namespace)
    pd.testing.assert_frame_equal(namespace["potential"].frame, s["potential"].frame)
    opened = load_project(save_project(s, tmp_path / "potential.pymx"), trust=False)
    opened.compute()  # the estimation is slow, so opening the project defers it (and the filter after it)
    pd.testing.assert_frame_equal(opened["potential"].frame, s["potential"].frame)
