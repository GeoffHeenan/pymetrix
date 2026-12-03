"""Early-warning signals, the follow-ups (pymetrix.stats.signals): thresholds by entity (each country's own percentile,
Kaminsky, Lizondo and Reinhart 1998), the logit or probit early-warning model, and the out-of-sample evaluation
(Alessi and Detken 2011; Holopainen and Sarlin 2017).

Independent checks: the entity thresholds by hand on a tiny panel, and on the crisis panel against a brute-force
search with ``np.quantile`` per country; the percentile ranks against ``np.quantile`` at every percentile (ties
included); the model's coefficients against ``Equation(..., family=Logit()).fit(data, method=ML())``; the
out-of-sample evaluation against the in-sample functions run, period by period, on the data truncated at each
evaluation date (``event_windows`` on the events known by then, the rows whose window has passed); a hand-built
series where the look-ahead guard decides a signal; and the reduction to the in-sample figures when nothing is
re-estimated and scoring starts at the first period."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.errors import SpecificationError
from pymetrix.stats import signals as sg

NAMES = ["credit_gap", "dsr", "house_gap", "reserves", "spread"]


@pytest.fixture(scope="module")
def panel():
    return Dataset.example("crisis_panel")


def _tiny():
    """Two countries on very different scales, the same pattern: crises follow the two highest readings but one."""
    idx = pd.MultiIndex.from_tuples([(c, p) for c in ("A", "B") for p in pd.period_range("2000Q1", periods=6, freq="Q")],
                                    names=["country", "quarter"])
    x = pd.Series([1, 2, 3, 4, 5, 6, 10, 20, 30, 40, 50, 60], index=idx, dtype=float)
    y = pd.Series([0, 0, 0, 1, 1, 0] * 2, index=idx, dtype=float)
    return x, y


# -- thresholds by entity ------------------------------------------------------------------------------------------


@pytest.mark.reference("choose_threshold", ref="hand calculation on a two-country panel (Kaminsky, Lizondo and Reinhart 1998: each "
                       "country's threshold the same percentile of its own distribution)", what="entity thresholds, levels, counts",
                       tol="exact")
def test_entity_thresholds_by_hand():
    x, y = _tiny()
    # each country's median is 3.5 and 35 (linear interpolation), its 80th percentile 5 and 50; at the median the signals
    # are A: 4, 5, 6 and B: 40, 50, 60, so A = 4 (4, 5, 40, 50), B = 2 (6, 60), C = 0, D = 6: Youden 1 - 2/8 = 0.75; at the
    # 80th, A = 2 (5, 50), B = 2 (6, 60), C = 2, D = 6: Youden 0.5 - 0.25 = 0.25
    c = sg.choose_threshold(x, y, criterion="youden", threshold_by="entity", thresholds=[0.5, 0.8])
    assert c.threshold == 0.5 and c.threshold_by == "entity"
    assert c.levels.to_dict() == {"A": 3.5, "B": 35.0}
    assert (c.chosen["tp"], c.chosen["fp"], c.chosen["fn"], c.chosen["tn"]) == (4, 2, 0, 6)
    other = c.trade_off.set_index("threshold").loc[0.8]
    assert (other["tp"], other["fp"], other["fn"], other["tn"]) == (2, 2, 2, 6)
    assert c.chosen["Youden J"] == pytest.approx(0.75) and other["Youden J"] == pytest.approx(0.25)
    # one level for both countries cannot do as well: B's readings are all above A's
    pooled = sg.choose_threshold(x, y, criterion="youden")
    assert pooled.chosen["Youden J"] < 0.75
    # signalling when low: the same counts on the negated readings, at each country's own median
    low = sg.choose_threshold(-x, y, direction="below", criterion="youden", threshold_by="entity", thresholds=[0.2, 0.5])
    assert low.threshold == 0.5 and low.levels.to_dict() == {"A": -3.5, "B": -35.0}
    assert (low.chosen["tp"], low.chosen["fp"]) == (4, 2)
    cls = c.classification()
    assert (cls.tp, cls.fp, cls.fn, cls.tn) == (4, 2, 0, 6) and "percentile" in cls.label and "its threshold" in repr(cls)
    # labels given directly, for data without a panel index
    flat = sg.choose_threshold(x.to_numpy(), y.to_numpy(), criterion="youden", threshold_by="entity", thresholds=[0.5, 0.8],
                               entities=["A"] * 6 + ["B"] * 6)
    assert flat.threshold == 0.5 and flat.levels.to_dict() == {"A": 3.5, "B": 35.0}
    assert c.provenance.resolved["levels"] == {"A": 3.5, "B": 35.0} and c.provenance.method["threshold_by"] == "entity"
    with pytest.raises(SpecificationError, match="entities="):
        sg.choose_threshold(x.to_numpy(), y.to_numpy(), threshold_by="entity")
    with pytest.raises(SpecificationError, match="percentiles"):
        sg.choose_threshold(x, y, threshold_by="entity", thresholds=[5.0])


def test_percentile_ranks_signal_exactly_at_each_percentiles_level():
    rng = np.random.default_rng(4)
    ref = np.round(rng.normal(size=40), 1)  # with ties
    x = np.concatenate([ref, np.round(rng.normal(scale=1.5, size=60), 1)])  # some beyond the reference's range
    for way in ("above", "below"):
        r = sg._percentile_rank(x, ref, way)
        for p in np.linspace(0, 1, 101):
            level = np.quantile(ref, p)
            expected = x >= level if way == "above" else x <= level
            np.testing.assert_array_equal(sg._signal(r, p, way), expected, err_msg=f"{way} {p}")


@pytest.mark.reference("early_warning", ref="brute-force search with numpy.quantile per country (KLR 1998 percentile thresholds)",
                       what="entity percentile, levels, hit and false-alarm rates", tol="exact; 1e-12")
def test_entity_thresholds_on_the_crisis_panel_by_brute_force(panel):
    ew = sg.early_warning(panel, ["credit_gap", "reserves"], "crisis", horizon=8, post=4, mu=0.9, threshold_by="entity")
    w = sg.event_windows("crisis", horizon=8, post=4, data=panel)
    f = panel.frame
    keep = w["include"].to_numpy()
    y = w["target"].to_numpy()[keep]
    for name, way in (("credit_gap", "above"), ("reserves", "below")):
        x = f[name]
        best, best_value, best_counts = None, -np.inf, None
        for p in sg.PERCENTILES:  # every country's own p-th percentile of all its readings
            level = x.groupby(level=0).transform(lambda v, p=p: np.quantile(v.dropna(), p)).to_numpy()
            sig = (x.to_numpy() >= level if way == "above" else x.to_numpy() <= level)[keep]
            a, b = np.sum(sig & (y == 1)), np.sum(sig & (y == 0))
            c, d = np.sum(~sig & (y == 1)), np.sum(~sig & (y == 0))
            p1 = (a + c) / len(y)
            value = min(0.9 * p1, 0.1 * (1 - p1)) - (0.9 * c / (a + c) * p1 + 0.1 * b / (b + d) * (1 - p1))
            if value > best_value + 1e-15:
                best, best_value, best_counts = p, value, (a, b, c, d)
        row = ew.ranking.loc[name]
        assert row["threshold"] == best and row["direction"] == way
        a, b, c, d = best_counts
        assert row["hit rate"] == pytest.approx(a / (a + c), abs=1e-12) and row["false-alarm rate"] == pytest.approx(b / (b + d), abs=1e-12)
        levels = f[name].groupby(level=0).apply(lambda v, p=best: np.quantile(v.dropna(), p))
        np.testing.assert_allclose(ew.thresholds[name].levels.reindex(levels.index).to_numpy(), levels.to_numpy(), atol=1e-12)
    assert ew.threshold_by == "entity" and ew.scores is not None and "Thresholds by entity" in ew.table().notes[0]
    fig = ew.signal_plot("credit_gap", entity="C05")
    assert f"{ew.thresholds['credit_gap'].levels['C05']:g}" in fig.footnote
    with pytest.raises(SpecificationError, match="panel"):
        sg.early_warning(panel.frame.xs("C01"), ["credit_gap"], "crisis", threshold_by="entity")


# -- the early-warning model ---------------------------------------------------------------------------------------


@pytest.mark.reference("early_warning", ref="Equation(..., family=Logit() / Probit()).fit(data, method=ML()) on the same periods",
                       what="the model's coefficients and probability", tol="1e-8")
def test_the_model_is_the_binary_choice_fit(panel):
    from pymetrix import ML, Equation, Logit, Probit

    w = sg.event_windows("crisis", horizon=8, post=4, data=panel)
    data = panel.add_series("pre_crisis", w["target"].where(w["include"]))
    for model, family in (("logit", Logit()), ("probit", Probit())):
        ew = sg.early_warning(panel, ["credit_gap", "dsr"], "crisis", horizon=8, post=4, mu=0.9, model=model,
                              model_indicators=["credit_gap", "dsr", "house_gap"])
        fit = Equation("pre_crisis ~ credit_gap + dsr + house_gap", family=family).fit(data, method=ML())
        np.testing.assert_allclose(ew.model.to_numpy(), fit.params.values if hasattr(fit.params, "values") else fit.params, rtol=1e-8)
        name = f"{model} model"
        np.testing.assert_allclose(ew.data[name].to_numpy(), fit.predict(data).reindex(ew.data.index).to_numpy(), rtol=1e-8)
        assert name in ew.indicators and ew.ranking.loc[name, "direction"] == "above"
    assert ew.provenance.method["model_indicators"] == ["credit_gap", "dsr", "house_gap"]
    assert ew.model_table().rows


# -- out of sample -------------------------------------------------------------------------------------------------


def _q(values, start="2000Q1"):
    return pd.Series(values, index=pd.period_range(start, periods=len(values), freq="Q"), dtype=float)


@pytest.mark.reference("early_warning", ref="hand-built series: the look-ahead guard (an outcome known only once its window has passed)",
                       what="out-of-sample thresholds and signals", tol="exact")
def test_the_look_ahead_guard_decides_a_signal():
    # crises start in periods 12 and 22; horizon 2, so periods 10-11 and 20-21 are pre-crisis. The indicator is 5 before
    # the first crisis, 3 before the second, below 1 otherwise.
    n = 30
    x = np.round(np.linspace(0.05, 0.95, n) * 10 % 1, 2)
    x[[10, 11]] = 5.0
    x[[20, 21]] = 3.0
    e = np.zeros(n)
    e[[12, 22]] = 1
    data = pd.DataFrame({"x": x, "crisis": e}, index=pd.period_range("2000Q1", periods=n, freq="Q"))
    ew = sg.early_warning(data, ["x"], "crisis", horizon=2, direction="above", origins=(None, None))
    pred = ew.out_of_sample.predictions["x"]
    periods = data.index
    # the first crisis's pre-crisis periods (10, 11) are known as such only once their windows have passed: period 10's at 12,
    # so the first threshold is chosen with the data to 12 and period 13 is the first scored (with look-ahead, 11 would be)
    assert pred["scored"].iloc[0] == str(periods[13]) and ew.out_of_sample.first == str(periods[13])
    # period 21, scored with the data to 20: the pre-crisis reading of period 20 (3) is not yet known as one (its
    # window ends at 22), so the threshold is still 5 and the 3 of period 21 does not signal: a miss
    row = pred.loc[periods[21]]
    assert row["threshold"] == 5.0 and row["signal"] == 0
    # had the outcomes been used before their windows passed (the full sample's targets of every period to 20), the
    # threshold would be 3 and period 21 a hit
    w = sg.event_windows(data["crisis"], horizon=2)
    rows = (w.index <= periods[20]) & w["include"].to_numpy()
    peek = sg.choose_threshold(data.loc[rows, "x"], w.loc[rows, "target"], direction="above")
    assert peek.threshold == 3.0 and x[21] >= peek.threshold
    # and ours is what the in-sample functions give on the data as known at each date
    for t in range(13, n):
        known = data.iloc[:t]  # the data to period t - 1
        wk = sg.event_windows(known["crisis"], horizon=2)
        resolved = wk["include"].to_numpy() & (np.arange(t) <= t - 1 - 2)
        c = sg.choose_threshold(known.loc[resolved, "x"], wk.loc[resolved, "target"], direction="above")
        got = pred.loc[periods[t]]
        assert got["threshold"] == c.threshold and got["signal"] == float(x[t] >= c.threshold), t
    assert ew.out_of_sample.classifications["x"].fn >= 1


def _by_truncation(panel, name, way, t, lag, window=None, by="pooled", mu=0.9, post=4):
    """The threshold and signals for period ``t`` from the in-sample functions run on the data known at ``t - 1``:
    the events to then (their windows worked out afresh), the rows whose window has passed, each country's history."""
    f = panel.frame
    q = f.index.get_level_values(-1)
    known = f.loc[q <= t - 1]
    w = sg.event_windows(known["crisis"], horizon=lag, post=post)
    kq = known.index.get_level_values(-1)
    rows = w["include"].to_numpy() & (kq <= t - 1 - lag) & known[name].notna().to_numpy()
    if window:
        rows &= kq > t - 1 - lag - window
    x = known.loc[rows, name]
    if by == "pooled":
        c = sg.choose_threshold(x, w.loc[rows, "target"], direction=way, mu=mu)
        now = f.loc[q == t, name]
        return c.threshold, (now >= c.threshold) if way == "above" else (now <= c.threshold)
    ref_rows = (kq > t - 1 - window) if window else np.ones(len(known), bool)
    ref = known.loc[ref_rows, name]
    rank = lambda v: pd.Series(  # noqa: E731 - each value's percentile rank in its country's history
        np.concatenate([sg._percentile_rank(g.to_numpy(), ref.xs(c, level=0).to_numpy(), way) for c, g in v.groupby(level=0)]),
        index=pd.concat([g for _, g in v.groupby(level=0)]).index)
    c = sg.choose_threshold(rank(x).reindex(x.index), w.loc[rows, "target"], direction=way, mu=mu, thresholds=sg.PERCENTILES)
    now = rank(f.loc[q == t, name])
    return c.threshold, (now >= c.threshold) if way == "above" else (now <= c.threshold)


@pytest.mark.reference("early_warning", ref="the in-sample functions (event_windows, choose_threshold) run at each date on the crisis "
                       "panel truncated there (Alessi and Detken 2011; Holopainen and Sarlin 2017)",
                       what="out-of-sample thresholds and signals, recursive and rolling, pooled and by country", tol="exact")
def test_out_of_sample_is_the_in_sample_on_the_data_known_at_each_date(panel):
    lag = 8
    checks = [pd.Period(p, "Q") for p in ("1997Q3", "2004Q1", "2011Q2", "2018Q4")]
    for window, by in ((None, "pooled"), (24, "pooled"), (None, "entity"), (32, "entity")):
        ew = sg.early_warning(panel, ["credit_gap", "reserves"], "crisis", horizon=lag, post=4, mu=0.9,
                              direction={"credit_gap": "above", "reserves": "below"}, origins=("1997Q3", "2018Q4"), window=window,
                              threshold_by=by)
        oos = ew.out_of_sample
        assert oos.scheme == ("rolling" if window else "recursive") and oos.window == window
        for name, way in (("credit_gap", "above"), ("reserves", "below")):
            pred = oos.predictions[name]
            for t in checks:
                thr, sig = _by_truncation(panel, name, way, t, lag, window, by)
                got = pred.loc[pred["scored"] == str(t)]
                assert oos.thresholds.loc[str(t), name] == pytest.approx(thr, abs=1e-12), (window, by, name, t)
                expected = sig.reindex(got.index)
                np.testing.assert_array_equal(got["signal"].to_numpy(), expected.to_numpy().astype(float))
    m = ew.provenance.method["out_of_sample"]
    assert m == {"scheme": "rolling", "window": 32, "origins": ["1997Q3", "2018Q4"], "min_events": 1, "publication_lag": 8}


@pytest.mark.reference("early_warning", ref="the in-sample evaluation: scoring from the first period with the thresholds held at the "
                       "in-sample ones, nothing re-estimated", what="out-of-sample AUROC, rates, usefulness, events called", tol="1e-12")
def test_out_of_sample_reduces_to_in_sample_when_nothing_is_re_estimated(panel):
    ways = {"credit_gap": "above", "dsr": "above", "reserves": "below"}
    ins = sg.early_warning(panel, list(ways), "crisis", horizon=8, post=4, mu=0.9, direction=ways)
    fixed = {n: ins.thresholds[n].threshold for n in ways}
    ew = sg.early_warning(panel, list(ways), "crisis", horizon=8, post=4, mu=0.9, direction=ways, fixed_thresholds=fixed,
                          origins=(None, None))
    pd.testing.assert_frame_equal(ew.ranking, ins.ranking)  # fixed at the chosen thresholds: the in-sample figures unchanged
    comp = ew.out_of_sample.comparison
    for n in ways:
        r = ins.ranking.loc[n]
        c = comp.loc[n]
        assert c["out-of-sample AUROC"] == pytest.approx(r["AUROC"], abs=1e-12)
        assert c["out-of-sample AUROC lower"] == pytest.approx(r["AUROC lower"], abs=1e-12)
        assert c["out-of-sample hit rate"] == pytest.approx(r["hit rate"], abs=1e-12)
        assert c["out-of-sample false-alarm rate"] == pytest.approx(r["false-alarm rate"], abs=1e-12)
        assert c["out-of-sample relative usefulness"] == pytest.approx(r["relative usefulness"], abs=1e-12)
        assert c["out-of-sample share called"] == pytest.approx(r["share called"], abs=1e-12)
        assert c["observations"] == r["observations"] and c["first scored"] == "1990Q1"
    # re-estimated, the out-of-sample figures differ and start later: the first crisis must be known first
    est = sg.early_warning(panel, list(ways), "crisis", horizon=8, post=4, mu=0.9, direction=ways, origins=(None, None), min_events=3)
    assert est.out_of_sample.first > "1990Q1" and est.out_of_sample.min_events == 3
    with pytest.raises(SpecificationError, match="direction"):
        sg.early_warning(panel, ["dsr"], "crisis", fixed_thresholds={"dsr": 0.5}, origins=(None, None))


def test_out_of_sample_model_and_results(panel):
    from pymetrix import ML, Equation, Logit
    from pymetrix.views import sections

    ew = sg.early_warning(panel, NAMES, "crisis", horizon=8, post=4, mu=0.9, model="logit",
                          model_indicators=["credit_gap", "dsr", "house_gap"], origins="2000Q1")
    oos = ew.out_of_sample
    assert set(oos.comparison.index) == {*NAMES, "logit model"} and oos.first == "2000Q1" and oos.last == "2019Q4"
    comp = oos.comparison
    assert comp.loc["credit_gap", "out-of-sample AUROC"] < comp.loc["credit_gap", "in-sample AUROC"]  # in sample flatters
    assert comp.loc["spread", "out-of-sample relative usefulness"] < 0  # the noise is worse than ignoring it, out of sample
    roc = oos.rocs["credit_gap"]
    assert roc.lower < roc.auc < roc.upper and roc.method == "delong"
    # the model at 2008Q1 is the logit of the pre-crisis target on the periods known by 2007Q4 (window ended by then)
    w = sg.event_windows("crisis", horizon=8, post=4, data=panel)
    q = panel.frame.index.get_level_values(-1)
    known = w["target"].where(w["include"] & (q <= pd.Period("2007Q4", "Q") - 8))
    fit = Equation("pre ~ credit_gap + dsr + house_gap", family=Logit()).fit(panel.add_series("pre", known), method=ML())
    np.testing.assert_allclose(oos.coefficients.loc["2008Q1"].to_numpy(), np.asarray(fit.params.values if hasattr(fit.params, "values")
                                                                                       else fit.params, float), rtol=1e-8)
    titles = [t for t, _ in sections(ew)]
    assert {"Out of sample", "Thresholds over time", "Model"} <= set(titles) and titles[-1] == "Provenance"
    assert ew.out_of_sample_table().rows and ew.threshold_path_plot().panels and ew.compare_all().df == 5
    boot = sg.early_warning(panel, ["credit_gap"], "crisis", horizon=8, post=4, origins="2005Q1", method="bootstrap", resample="cluster",
                            draws=200, seed=3)
    again = sg.early_warning(panel, ["credit_gap"], "crisis", horizon=8, post=4, origins="2005Q1", method="bootstrap", resample="cluster",
                             draws=200, seed=3)
    assert boot.out_of_sample.rocs["credit_gap"].lower == again.out_of_sample.rocs["credit_gap"].lower  # seeded
    assert boot.provenance.seed == 3
    with pytest.raises(SpecificationError, match="origins="):
        sg.early_warning(panel, ["dsr"], "crisis", window=20)
    with pytest.raises(SpecificationError, match="no period could be scored"):
        sg.early_warning(panel, ["dsr"], "crisis", origins="1990Q1", min_events=100)
    with pytest.raises(SpecificationError, match="model"):
        sg.early_warning(panel, ["dsr"], "crisis", model="tobit")
    # no out-of-sample evaluation asked for: none made, and the result says how to get one
    plain = sg.early_warning(panel, ["dsr"], "crisis", horizon=8)
    assert plain.out_of_sample is None and "out_of_sample" not in plain.provenance.method
    with pytest.raises(SpecificationError, match="origins="):
        plain.out_of_sample_table()


def test_the_dialog_writes_the_new_options_only_when_set(panel):
    from pymetrix.commands import EvaluateEarlyWarning, Session

    s = Session()
    s.objects["panel"] = panel
    s.run(EvaluateEarlyWarning("credit_gap, dsr", "crisis", data="panel", post=4, mu=0.9, name="plain"))
    assert s.history[-1].code == ("plain = early_warning(panel, ['credit_gap', 'dsr'], 'crisis', post=4, mu=0.9)")
    s.run(EvaluateEarlyWarning("credit_gap, dsr", "crisis", data="panel", post=4, mu=0.9, threshold_by="entity", model="logit",
                               scheme="rolling", start="2000Q1", window=40, min_events=2, name="oos"))
    code = s.history[-1].code
    for part in ("threshold_by='entity'", "model='logit'", "origins=('2000Q1', None)", "window=40", "min_events=2"):
        assert part in code, part
    assert "model_indicators" not in code and s["oos"].out_of_sample.scheme == "rolling"
    s.run(EvaluateEarlyWarning("credit_gap, dsr", "crisis", data="panel", scheme="recursive", model="probit", model_indicators="credit_gap",
                               name="rec"))
    assert "origins=(None, None)" in s.history[-1].code and "model_indicators=['credit_gap']" in s.history[-1].code
    assert "window" not in s.history[-1].code
    ns = {**s.initial, "panel": panel}
    exec(s.script(), ns)  # noqa: S102 - the recorded script replays
    pd.testing.assert_frame_equal(ns["oos"].out_of_sample.comparison, s["oos"].out_of_sample.comparison)
    assert EvaluateEarlyWarning("credit_gap", "crisis", data="panel", model="logit", model_indicators="nothing").validate(s)
