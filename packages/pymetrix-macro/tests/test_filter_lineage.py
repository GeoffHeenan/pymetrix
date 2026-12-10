"""The MVF-to-QPM round keeps its dated sources and tunes (QA, 8 December 2026).

Dated inputs (a GDP vintage published on 12 February, a consensus vintage of 15 December updated on 20 February) go
through the annual multivariate filter, whose potential growth is a soft tune of the QPM's filter, a forecast from the
filtered state and a stored round. The filters' estimates keep the data's cutoff, release dates and fingerprint and the
tunes with their source; the forecast solution's provenance and ``.solved()`` carry them; the round comparison and a
report's Excel appendix attribute the 20 February change to the consensus update through the tune's source, while the
quarterly GDP release dates stay the same. The data are made here: the bundled QPM simulation, dated and given a
consensus release tape."""

from __future__ import annotations

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, ForecastRound, ForecastStore, Report, templates
from pymetrix.metadata import Vintage

FIRST, CONSENSUS = "2025-02-12", "2025-02-20"
GDP, C1 = "obs_l_gdp", "obs_growth_c1"
VARS = ["y_gap", "pi4", "rs", "g_bar"]


def dated(ds: Dataset, day: str, released: dict[str, str]) -> Dataset:
    """``ds`` as published on ``day``: each series with its release date and the request for that day."""
    variables = {n: replace(v, vintage=Vintage(date.fromisoformat(released[n]))) for n, v in ds.variables.items() if n in released}
    request = {"policy": "as_of", "date": day, "vintages": dict(released)}
    return Dataset(ds.frame, ds.axes, {**ds.variables, **variables}, ds.flags, replace(ds.meta, vintage=request))


@pytest.fixture(scope="module")
def inputs():
    """The quarterly data and the annual MVF data at each cutoff: the consensus for 2024 one year ahead is 2.4 as
    released on 15 December, and 2.7 after its update on 20 February; GDP and the rest were released on 12 February."""
    quarterly = Dataset.example("sample_open_economy")
    annual = quarterly.to_freq("Y", how="mean").derive(obs_pi="obs_l_cpi - obs_l_cpi[-1]").frame[[GDP, "obs_pi"]]
    out = {}
    for day, c1 in ((FIRST, 2.4), (CONSENSUS, 2.7)):
        frame = annual.copy()
        for j in range(6):
            frame[f"obs_growth_c{j}"] = np.nan  # horizons not observed
        frame.loc[pd.Period("2024", "Y"), ["obs_growth_c0", C1]] = [2.8, c1]
        released = {GDP: FIRST, "obs_pi": FIRST, "obs_growth_c0": "2024-12-15", C1: "2024-12-15" if day == FIRST else CONSENSUS}
        out[day] = (dated(quarterly, day, {n: FIRST for n in quarterly.names}), dated(Dataset.from_frame(frame), day, released))
    return out


@pytest.fixture(scope="module")
def models():
    mvf = templates.mvf(unemployment=False, g_ss=3, consensus="growth").system()
    qpm = templates.qpm()
    return mvf, qpm.system(), qpm.solve()


def run_round(inputs, models, day: str):
    quarterly, annual = inputs[day]
    mvf, system, sol = models
    potential = mvf.filter(annual, se=True)
    tune = (float(potential["g_bar"]["2024"]), float(potential["g_bar_se"]["2024"]))
    filtered = system.filter(quarterly, tunes={"g_bar": {"2024Q4": tune}}, tune_source={"g_bar": ("potential", potential)}, se=True)
    solution = sol.solve(filtered, ("2025Q1", "2025Q4"))
    rnd = ForecastRound.from_forecast(f"QPM {day}", solution.solved(), variables=VARS, data=filtered, made=day)
    return potential, filtered, solution, rnd


def test_the_filters_keep_the_datas_cutoff_release_dates_and_tunes(inputs, models):
    quarterly, annual = inputs[FIRST]
    potential, filtered, _, _ = run_round(inputs, models, FIRST)
    assert potential.meta.vintage == annual.meta.vintage and filtered.meta.vintage == quarterly.meta.vintage
    mvf_record = potential.meta.extra["lineage"]
    assert mvf_record["released"] == {GDP: FIRST, "obs_pi": FIRST, "obs_growth_c0": "2024-12-15", C1: "2024-12-15"}  # observed only
    assert mvf_record["data_end"] == "2024" and mvf_record["fingerprint"] and mvf_record["tunes"] == []
    record = filtered.meta.extra["lineage"]
    assert record["by"] == "StateSpaceSystem.filter" and record["released"][GDP] == FIRST
    (tune,) = record["tunes"]
    assert (tune["variable"], tune["period"]) == ("g_bar", "2024Q4")
    assert (tune["value"], tune["sd"]) == pytest.approx((potential["g_bar"]["2024"], potential["g_bar_se"]["2024"]))
    source = tune["source"]
    assert source["object"] == "potential" and source["series"] == ["g_bar", "g_bar_se"]
    assert source["vintage_request"] == annual.meta.vintage and source["released"][C1] == "2024-12-15"
    # the data contributions record the same, in their provenance
    _, system, _ = models
    moved = system.contributions(quarterly, tunes={"g_bar": {"2024Q4": (tune["value"], tune["sd"])}},
                                 tune_source={"g_bar": ("potential", potential)})
    assert moved.provenance.vintage_request == quarterly.meta.vintage
    assert moved.provenance.method["lineage"]["tunes"][0]["source"]["fingerprint"] == source["fingerprint"]
    with pytest.raises(Exception, match="tune_source: y_gap have no tunes"):
        system.filter(quarterly, tune_source={"y_gap": potential})


def test_an_estimated_models_filter_keeps_them():
    """``FittedModel.filter`` (the macro plugin's) is the state-space filter at the estimates: the same record."""
    nk = templates.new_keynesian()
    truth = pd.DataFrame(nk.solve().simulate(120, nk.shock_sd, seed=4))
    truth.index = pd.period_range("1990Q1", periods=len(truth), freq="Q", name="time")
    observed = nk.measurement.apply(Dataset.from_frame(truth))
    stamped = dated(observed, FIRST, {n: FIRST for n in observed.names})
    fit = nk.estimate(stamped, estimate=["rho"])
    out = fit.filter(tunes={"y": {"2010Q1": (0.5, 0.2)}}, tune_source={"y": ("judgement", stamped)})
    assert out.meta.vintage == stamped.meta.vintage
    assert out.meta.extra["lineage"]["released"] == {n: FIRST for n in fit.system._read(stamped)}
    assert out.meta.extra["lineage"]["tunes"][0]["source"]["object"] == "judgement"


def test_the_solution_and_its_forecast_span_keep_the_provenance(inputs, models):
    quarterly, _ = inputs[FIRST]
    _, _, solution, rnd = run_round(inputs, models, FIRST)
    prov = solution.provenance
    assert prov.vintage_request == quarterly.meta.vintage
    assert {k: str(v.released) for k, v in prov.data_vintages.items() if v is not None}[GDP] == FIRST
    record = prov.method["forecast"]
    assert record["periods"] == ["2025Q1", "2025Q4"] and record["data_end"] == "2024Q4" and record["inputs"] == {}
    assert record["data"]["vintage_request"] == quarterly.meta.vintage
    assert record["data"]["lineage"]["tunes"][0]["source"]["object"] == "potential"
    fc = solution.solved()
    assert isinstance(fc, Dataset) and fc.provenance is prov and str(fc.frame.index[0]) == "2025Q1"
    assert rnd.provenance.vintage_request == quarterly.meta.vintage  # not "policy: unknown"
    assert rnd.paths.loc["2025Q1", "y_gap"] == pytest.approx(1.534647, abs=1e-6)


def test_the_round_comparison_and_the_excel_appendix_trace_the_consensus_update(inputs, models, tmp_path):
    from openpyxl import load_workbook

    store = ForecastStore(tmp_path / "rounds")
    rounds = {}
    for day in (FIRST, CONSENSUS):
        rnd = run_round(inputs, models, day)[3]
        store.save(rnd)
        rounds[day] = store.load(rnd.name)  # as reopened from the store
    old, new = f"QPM {FIRST}", f"QPM {CONSENSUS}"
    assert rounds[FIRST].paths.loc["2025Q1", "y_gap"] == pytest.approx(1.534647, abs=1e-6)
    assert rounds[CONSENSUS].paths.loc["2025Q1", "y_gap"] == pytest.approx(1.525383, abs=1e-6)
    compare = store.compare(old, new, ["y_gap"])
    notes = "\n".join(compare.notes)
    assert "cannot tell" not in notes
    assert compare.notes[0] == "What changed: data, tunes (see changes())."
    assert f"tunes: g_bar 2024Q4 source: {C1} released: 2024-12-15 → {CONSENSUS}" in notes
    assert f"data: data asked for: as published on {FIRST} (historical vintage) → as published on {CONSENSUS}" in notes
    changes = {(r[0], r[1]): r[2:] for r in store.changes(old, new).rows}
    assert changes["tunes", "g_bar 2024Q4 source (fingerprint)"][0] != changes["tunes", "g_bar 2024Q4 source (fingerprint)"][1]
    unchanged = store.changes(old, new).notes[0]
    for item in (f"{GDP} released", "data filtered (fingerprint)", f"g_bar 2024Q4 source: {GDP} released", "g_bar 2024Q4 sd"):
        assert item in unchanged, item  # GDP was released on 12 February in both: only the consensus moved

    report = Report("QPM briefing", date=CONSENSUS)
    report.add(rounds[CONSENSUS], "QPM after the consensus update")
    report.add(compare)
    path = report.save(tmp_path / "briefing.xlsx")
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = [list(r) for sheet in book for r in sheet.values if sheet.title.endswith("Provenance")]
    finally:
        book.close()
    header = next(r for r in rows if r and r[0] == "result")
    row = dict(zip(header, next(r for r in rows if r and r[0] == "QPM after the consensus update")))
    assert row["data as of"] == f"Data as published on {CONSENSUS}: historical vintage"
    assert f"{GDP}: {FIRST}" in row["data vintages (release dates)"] and C1 not in row["data vintages (release dates)"]
    assert row["tune sources"].startswith(f"g_bar 2024Q4 from potential (data as published on {CONSENSUS}; ")
    assert f"{C1}: {CONSENSUS}" in row["tune sources"] and f"{GDP}: {FIRST}" in row["tune sources"]


def test_the_dialogs_record_the_tune_source_and_a_reopened_project_and_script_keep_it(inputs, tmp_path):
    from pymetrix.commands import (
        KalmanFilter,
        LoadTemplate,
        Session,
        StateSpaceForm,
        load_project,
        save_project,
    )

    quarterly, annual = inputs[CONSENSUS]
    s = Session()
    s.objects.update(data=quarterly, annual=annual)
    s.run(LoadTemplate("mvf", params="unemployment=0, g_ss=3", name="mvf"))
    s.run(StateSpaceForm("mvf", name="mvf_system"))
    s.run(LoadTemplate("qpm", name="qpm"))
    s.run(StateSpaceForm("qpm", name="system"))
    s.run(KalmanFilter("mvf_system", data="annual", se=True, name="potential"))
    s.run(KalmanFilter("system", data="data", tunes="g_bar[2024Q4]=3.18", tune_sd="g_bar=0.4", tune_source="g_bar=potential",
                       name="filtered"))
    record = s["filtered"].meta.extra["lineage"]
    source = record["tunes"][0]["source"]
    assert source["object"] == "potential" and source["released"] == {GDP: FIRST, "obs_pi": FIRST}  # what the MVF read
    assert source["vintage_request"] == annual.meta.vintage and record["released"][GDP] == FIRST
    assert s["filtered"].meta.vintage == quarterly.meta.vintage and s["potential"].meta.vintage == annual.meta.vintage
    script = s.script()
    assert ("filtered = system.filter(data, tunes={'g_bar': {'2024Q4': 3.18}}, tune_sd={'g_bar': 0.4}, "
            "tune_source={'g_bar': ('potential', potential)})") in script
    namespace = {"data": quarterly, "annual": annual}
    exec(script, namespace)  # noqa: S102 - the generated code runs as plain Python and gives the same record
    assert namespace["filtered"].meta.extra["lineage"] == record
    reopened = load_project(save_project(s, tmp_path / "lineage.pymx"))
    assert reopened["filtered"].meta.extra["lineage"] == record and reopened["filtered"].meta.vintage == quarterly.meta.vintage
    assert KalmanFilter("system", tunes="g_bar[2024Q4]=3", tune_source="y_gap=potential").validate(s) == [
        "tune sources for y_gap, which have no tunes"]
    assert KalmanFilter("system", tunes="g_bar[2024Q4]=3", tune_source="g_bar=nothing").validate(s) == [
        "tune sources: no object named 'nothing'"]
