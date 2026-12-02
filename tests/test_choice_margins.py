"""Margins at chosen values after the choice models (choice_margins) and discrete changes after the nested and mixed
logits: McFadden's probabilities and derivatives at a profile by hand (to 1e-10), no profile equal to clogit_effects,
discrete changes equal to clogit_effects' changes, contrasts as differences, the nested and mixed logits' derivatives at
a profile against central differences of their own predictive margins, every dissimilarity parameter 1 giving the
conditional logit's numbers, the mixed logit's predictive margins against its fitted probabilities, and the dialog."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import (Dataset, SpecificationError, choice_logit, choice_margins, clogit_effects, conditional_logit, mixed_logit,
                      nested_logit)


@pytest.fixture(scope="module")
def modes():
    from statsmodels.datasets import modechoice

    df = modechoice.load_pandas().data
    df["mode"] = df["mode"].map({1: "air", 2: "train", 3: "bus", 4: "car"})
    df["individual"] = df["individual"].astype(int)
    df["group"] = df["mode"].map({"air": "other", "car": "other", "train": "public", "bus": "public"})
    return Dataset.from_frame(df, entity=["individual", "mode"])


@pytest.fixture(scope="module")
def clogit(modes):
    return choice_logit(modes, "choice", ["gc", "ttme"], alternative_constants=True, case_variables=["hinc"])


ALTS = ["air", "bus", "car", "train"]


def _frame(t):
    return t.to_frame()


def _by_hand(fit, modes, gc=None, hinc=None, only=None):
    """P (case, alternative) with gc (of every alternative, or of ``only``) and hinc set."""
    f = modes.frame.reset_index().sort_values(["individual", "mode"])
    b = dict(zip(fit.names, fit.values))
    g = f["gc"].to_numpy(float).copy()
    if gc is not None:
        g = np.where(f["mode"] == only, gc, g) if only else np.full_like(g, gc)
    h = f["hinc"].to_numpy(float) if hinc is None else np.full(len(f), float(hinc))
    V = b["gc"] * g + b["ttme"] * f["ttme"].to_numpy(float)
    for a in ("bus", "car", "train"):
        V = V + (f["mode"] == a).to_numpy() * (b[a] + b[f"hinc:{a}"] * h)
    V = V.reshape(-1, 4)
    P = np.exp(V - V.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True), b


@pytest.mark.reference("choice_margins", ref="hand calculation",
                       what="probabilities and effects at a profile", tol="1e-10")
def test_at_a_profile_by_hand(clogit, modes):
    out = _frame(choice_margins(clogit, at={"gc": 50}, dydx=["gc"]))
    P, b = _by_hand(clogit, modes, gc=50)
    D = (b["gc"] * P[:, :, None] * (np.eye(4)[None] - P[:, None, :])).mean(0)
    for j, a in enumerate(ALTS):
        for k, c in enumerate(ALTS):
            assert out.loc[f"dP({a})/dgc({c}) @ gc=50", "effect"] == pytest.approx(D[j, k], abs=1e-10)
    pred = _frame(choice_margins(clogit, at={"hinc": [20, 40]}, predict=True))
    for h in (20, 40):
        P, _ = _by_hand(clogit, modes, hinc=h)
        assert np.allclose(pred.loc[[f"P({a}) @ hinc={h}" for a in ALTS], "margin"], P.mean(0), atol=1e-12)
    assert (pred["std err"] > 0).all()


def test_one_alternative_and_contrasts(clogit, modes):
    out = _frame(choice_margins(clogit, at={"gc": [50, 100]}, dydx=["gc"], alternative="car", contrast=True))
    assert len(out) == 12 and all("dgc(car)" in i for i in out.index)
    for gc in (50, 100):
        P, b = _by_hand(clogit, modes, gc=gc, only="car")
        D = (b["gc"] * P * ((np.arange(4) == 2)[None] - P[:, [2]])).mean(0)
        assert np.allclose(out.loc[[f"dP({a})/dgc(car) @ gc={gc}" for a in ALTS], "effect"], D, atol=1e-10)
    diff = out.loc[[f"dP({a})/dgc(car): (gc=100) - (gc=50)" for a in ALTS], "effect"].to_numpy()
    assert np.allclose(diff, out.loc[[f"dP({a})/dgc(car) @ gc=100" for a in ALTS], "effect"].to_numpy()
                       - out.loc[[f"dP({a})/dgc(car) @ gc=50" for a in ALTS], "effect"].to_numpy(), atol=1e-14)
    change = _frame(choice_margins(clogit, at={"hinc": 30}, change={"gc": (50, 100)}, dydx=[], alternative="car"))
    P0, _ = _by_hand(clogit, modes, gc=50, hinc=30, only="car")
    P1, _ = _by_hand(clogit, modes, gc=100, hinc=30, only="car")
    assert np.allclose(change.loc[[f"ΔP({a})/Δgc(car) @ hinc=30" for a in ALTS], "effect"], (P1 - P0).mean(0), atol=1e-12)


def test_without_profiles_it_is_clogit_effects(clogit):
    me = clogit_effects(clogit, changes={"gc": (50, 100), "hinc": 10})
    out = _frame(choice_margins(clogit, change={"gc": (50, 100), "hinc": 10}))
    for v, how in (("ttme", "derivative"), ("gc", "discrete change")):
        part = me.frame.xs((v, how), level=("variable", "measure"))
        s = "Δ" if how == "discrete change" else "d"
        for (p, k), row in part.iterrows():
            got = out.loc[f"{s}P({p})/{s}{v}({k})"]
            assert got["effect"] == pytest.approx(row["estimate"], abs=1e-12) and got["std err"] == pytest.approx(row["std err"], rel=1e-6)
    hinc = me.frame.xs(("hinc", "discrete change"), level=("variable", "measure"))["estimate"].droplevel("change in")
    assert np.allclose(out.loc[[f"ΔP({a})/Δhinc" for a in ALTS], "effect"], hinc[ALTS], atol=1e-12)
    means = _frame(choice_margins(clogit, atmeans=True, dydx=["gc"]))
    at_means = clogit_effects(clogit, at="mean").table("gc")
    assert np.allclose(means["effect"].to_numpy(), at_means.to_numpy().ravel(), atol=1e-12)


def test_nested_logit_against_its_own_predictions(modes):
    fit = nested_logit(modes, "choice", ["gc", "ttme"], nests="group", alternative_constants=True)
    h = 1e-4
    d = _frame(choice_margins(fit, at={"gc": 60}, dydx=["gc"], alternative="train"))
    hi = _frame(choice_margins(fit, at={"gc": 60 + h}, alternative="train", predict=True))["margin"].to_numpy()
    lo = _frame(choice_margins(fit, at={"gc": 60 - h}, alternative="train", predict=True))["margin"].to_numpy()
    assert np.allclose(d["effect"].to_numpy(), (hi - lo) / (2 * h), atol=1e-8)
    me = fit.marginal_effects(changes={"gc": (50, 100)})
    out = _frame(choice_margins(fit, change={"gc": (50, 100)}, dydx=[]))
    assert np.allclose(out["effect"].to_numpy(), me.table("gc", "discrete change").to_numpy().ravel(), atol=1e-12)
    assert "gc" in me.discrete and me.discrete["gc"] == "50 to 100"
    one = nested_logit(modes, "choice", ["gc", "ttme"], nests="group", alternative_constants=True, dissimilarity="one")
    cl = choice_logit(modes, "choice", ["gc", "ttme"], alternative_constants=True)
    a = _frame(choice_margins(one, at={"gc": [40, 80]}, change={"ttme": 5}))
    b = _frame(choice_margins(cl, at={"gc": [40, 80]}, change={"ttme": 5}))
    assert list(a.index) == list(b.index) and np.allclose(a["effect"], b["effect"], atol=1e-6)


@pytest.fixture(scope="module")
def mixed(modes):
    return mixed_logit(modes, "choice", ["gc", "ttme"], random={"ttme": "normal"}, alternative_constants=True, draws=50)


def test_mixed_logit_with_the_fit_draws(mixed):
    pred = _frame(choice_margins(mixed, predict=True))
    shares = mixed.probabilities.groupby(level="mode").sum() / mixed.cases
    assert np.allclose(pred["margin"].to_numpy(), shares[ALTS].to_numpy(), atol=1e-12)
    me = mixed.marginal_effects()
    out = _frame(choice_margins(mixed, dydx=["gc"]))
    assert np.allclose(out["effect"].to_numpy(), me.table("gc").to_numpy().ravel(), atol=1e-12)
    h = 1e-4
    d = _frame(choice_margins(mixed, at={"ttme": 20}, dydx=["ttme"], alternative="bus"))
    hi = _frame(choice_margins(mixed, at={"ttme": 20 + h}, alternative="bus", predict=True))["margin"].to_numpy()
    lo = _frame(choice_margins(mixed, at={"ttme": 20 - h}, alternative="bus", predict=True))["margin"].to_numpy()
    assert np.allclose(d["effect"].to_numpy(), (hi - lo) / (2 * h), atol=1e-8)
    assert (d["std err"] > 0).all()
    changes = mixed.marginal_effects(changes={"gc": (50, 100)}, dummy=True)
    out = _frame(choice_margins(mixed, change={"gc": (50, 100)}, dydx=[]))
    assert np.allclose(out["effect"].to_numpy(), changes.table("gc", "discrete change").to_numpy().ravel(), atol=1e-12)
    assert changes.provenance.spec["marginal_effects"]["changes"] == {"gc": (50, 100)}


def test_errors(clogit, modes, mixed):
    with pytest.raises(SpecificationError, match="no variable"):
        choice_margins(clogit, at={"price": 1})
    with pytest.raises(SpecificationError, match="not among"):
        choice_margins(clogit, alternative="ship")
    with pytest.raises(SpecificationError, match="contrast"):
        choice_margins(clogit, at={"gc": 1}, contrast=True)
    with pytest.raises(SpecificationError, match="predictive margins take no"):
        choice_margins(clogit, predict=True, change={"gc": 1})
    with pytest.raises(SpecificationError, match="at the means"):
        choice_margins(mixed, atmeans=True)
    panel = conditional_logit(Dataset.from_frame(modes.frame.reset_index(), entity=["individual", "mode"]), "choice", ["gc", "ttme"],
                              group="individual")
    with pytest.raises(SpecificationError, match="fixed effects"):
        choice_margins(panel)


def test_the_dialog_records_the_call_and_replays(modes, clogit):
    from pymetrix.commands import COMMANDS, Session

    s = Session()
    s.objects["modes"] = modes
    s.run(COMMANDS["FitChoiceLogit"].cls("choice", "gc, ttme", data="modes", alternative_constants=True, case_variables="hinc", name="cl"))
    s.run(COMMANDS["ChoiceMargins"].cls(fit="cl", values="gc: 50 100", alternative="car", dydx="gc", contrast=True))
    assert s.history[-1].code == "cmargins = choice_margins(cl, at={'gc': [50.0, 100.0]}, dydx=['gc'], alternative='car', contrast=True)"
    s.run(COMMANDS["ChoiceMargins"].cls(fit="cl", change="gc: 50 100, hinc: 10", name="dc"))
    assert s.history[-1].code == "dc = choice_margins(cl, change={'gc': (50.0, 100.0), 'hinc': 10.0})"
    s.run(COMMANDS["ChoiceMargins"].cls(fit="cl", kind="predictions", values="hinc: 20 40", name="pm"))
    assert COMMANDS["ChoiceMargins"].cls(fit="cl", kind="predictions", change="gc: 1").validate(s)
    assert COMMANDS["ChoiceMargins"].cls(fit="cl", contrast=True, values="gc: 1").validate(s)
    namespace = {"modes": modes}
    exec(s.script(), namespace)  # noqa: S102 - the generated script reproduces the margins
    for name in ("cmargins", "dc", "pm"):
        pd.testing.assert_frame_equal(namespace[name].to_frame(), s.objects[name].to_frame())
    direct = choice_margins(clogit, at={"gc": [50, 100]}, dydx=["gc"], alternative="car", contrast=True)
    pd.testing.assert_frame_equal(direct.to_frame(), s.objects["cmargins"].to_frame())
