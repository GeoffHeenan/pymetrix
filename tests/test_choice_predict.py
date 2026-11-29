"""Predictions for new choice data from the nested and mixed logits (predict), and the mixed logit's scrambled Halton
and Sobol draws: the estimation data give the fitted probabilities back (to 1e-12, with the fit's draws remade),
new data are checked against probabilities by hand, names and alternatives are checked, new pseudo-random draws
follow their seed, and the quasi-random draws are reproducible, uniform and leave the default unchanged."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, SpecificationError, choice_logit, mixed_logit, nested_logit
from pymetrix.mixed_logit import halton_draws, make_draws


@pytest.fixture(scope="module")
def modes():
    from statsmodels.datasets import modechoice

    df = modechoice.load_pandas().data
    df["mode"] = df["mode"].map({1: "air", 2: "train", 3: "bus", 4: "car"})
    df["individual"] = df["individual"].astype(int)
    df["group"] = df["mode"].map({"air": "other", "car": "other", "train": "public", "bus": "public"})
    return Dataset.from_frame(df, entity=["individual", "mode"])


def _new(modes, factor=1.3, drop_rows=("bus",), n=30):
    """The first ``n`` travellers with dearer travel, bus unavailable to the even ones, as new data without a choice."""
    f = modes.frame.reset_index()
    f = f.loc[f["individual"] <= n].copy()
    f["gc"] = f["gc"] * factor
    f = f.loc[~(f["mode"].isin(drop_rows) & (f["individual"] % 2 == 0))].drop(columns="choice")
    return Dataset.from_frame(f, entity=["individual", "mode"])


def test_nested_logit_predictions(modes):
    fit = nested_logit(modes, "choice", ["gc", "ttme"], nests="group", alternative_constants=True)
    same = fit.predict(modes)
    assert np.allclose(same.to_numpy(), fit.probabilities.reindex(same.index).to_numpy(), atol=1e-12)
    new = _new(modes)
    P = fit.predict(new)
    assert P.index.equals(new.frame.index) and np.allclose(P.groupby(level="individual").sum(), 1.0)
    # by hand: the RU2 nested logit with the estimated lambdas
    f = new.frame.reset_index()
    b = dict(zip(fit.names, fit.values))
    lam = fit.lambdas
    V = b["gc"] * f["gc"] + b["ttme"] * f["ttme"] + f["mode"].map({"air": 0.0, "bus": b["bus"], "car": b["car"], "train": b["train"]})
    nest = f["mode"].map(fit.nests)
    s = V / nest.map(lam)
    IV = np.log(np.exp(s).groupby([f["individual"], nest]).transform("sum"))
    top = nest.map(lam) * IV
    within = np.exp(s - IV)
    nests_case = pd.DataFrame({"i": f["individual"], "n": nest, "top": top}).drop_duplicates(["i", "n"])
    denom = f["individual"].map(np.exp(nests_case["top"]).groupby(nests_case["i"]).sum())
    assert np.allclose(P.to_numpy(), (within * np.exp(top) / denom).to_numpy(), atol=1e-12)
    one = nested_logit(modes, "choice", ["gc", "ttme"], nests="group", alternative_constants=True, dissimilarity="one")
    cl = choice_logit(modes, "choice", ["gc", "ttme"], alternative_constants=True)
    eta = cl.values[0] * f["gc"] + cl.values[1] * f["ttme"] + f["mode"].map(dict(zip(["air", "bus", "car", "train"], [0.0, *cl.values[2:]])))
    e = np.exp(eta)
    assert np.allclose(one.predict(new).to_numpy(), (e / e.groupby(f["individual"]).transform("sum")).to_numpy(), atol=1e-6)


def test_names_and_alternatives_are_checked(modes):
    fit = nested_logit(modes, "choice", ["gc", "ttme"], nests="group", alternative_constants=True)
    f = modes.frame.reset_index()
    ship = f.loc[f["mode"] == "air"].assign(mode="ship")
    with pytest.raises(SpecificationError, match="not in the fit: ship"):
        fit.predict(Dataset.from_frame(pd.concat([f, ship]), entity=["individual", "mode"]))
    with pytest.raises(SpecificationError, match="no series 'ttme'"):
        fit.predict(Dataset.from_frame(f.drop(columns="ttme"), entity=["individual", "mode"]))


@pytest.fixture(scope="module")
def shop():
    rng = np.random.default_rng(7)
    people, tasks = 150, 4
    n = people * tasks
    b = np.repeat(1.0 + 0.8 * rng.standard_normal(people), tasks)
    price, quality = rng.uniform(0, 4, (n, 3)), rng.normal(0, 1, (n, 3))
    u = np.array([0.0, 0.4, -0.3]) - 0.6 * price + b[:, None] * quality + rng.gumbel(size=(n, 3))
    chosen = (u == u.max(axis=1, keepdims=True)).astype(float)
    return Dataset.from_frame(pd.DataFrame({"person": np.repeat(np.arange(people), 3 * tasks), "task": np.repeat(np.arange(n), 3),
                                            "product": np.tile(["p1", "p2", "p3"], n), "price": price.ravel(), "quality": quality.ravel(),
                                            "chosen": chosen.ravel()}), entity=["task", "product"])


@pytest.mark.parametrize("draw_type", ["halton", "random", "scrambled_halton", "sobol"])
def test_mixed_logit_predictions_remake_the_fit_draws(shop, draw_type):
    fit = mixed_logit(shop, "chosen", ["price", "quality"], random={"quality": "normal"}, panel="person", alternative_constants=True,
                      draws=40, draw_type=draw_type, seed=3)
    same = fit.predict(shop)
    assert np.allclose(same.to_numpy(), fit.probabilities.reindex(same.index).to_numpy(), atol=1e-12)
    assert fit.provenance.spec["draw_type"] == draw_type and (fit.provenance.seed is None) == (draw_type == "halton")


def test_mixed_logit_new_data_and_new_draws(shop):
    fit = mixed_logit(shop, "chosen", ["price", "quality"], random={"quality": "normal"}, panel="person", alternative_constants=True, draws=60)
    f = shop.frame.reset_index()
    new = Dataset.from_frame(f.loc[f["person"] < 20].drop(columns="chosen").assign(price=lambda d: d["price"] + 1), entity=["task", "product"])
    P = fit.predict(new)
    # by hand, with the fit's kind of draws for the 20 decision makers, one draw per person for all their tasks
    g = new.frame.reset_index()
    eta = halton_draws(20, 60, 1)[:, :, 0]
    b = dict(zip(fit.names, fit.values))
    bq = b["quality"] + b["sd.quality"] * eta[g["person"].to_numpy()]                # (rows, R)
    V = (b["price"] * g["price"] + g["product"].map({"p1": 0.0, "p2": b["p2"], "p3": b["p3"]})).to_numpy()[:, None] + bq * g["quality"].to_numpy()[:, None]
    e = np.exp(V)
    L = e / pd.DataFrame(e).groupby(g["task"].to_numpy()).transform("sum").to_numpy()
    assert np.allclose(P.to_numpy(), L.mean(axis=1), atol=1e-12)
    a, b2 = fit.predict(new, seed=5), fit.predict(new, seed=5)
    assert a.equals(b2) and not np.allclose(a, P, atol=1e-6) and np.allclose(a, P, atol=0.1)
    assert len(fit.predict(new, seed=5, draws=10)) == len(P)
    no_panel = fit.predict(new, panel="task")  # each task a decision maker of its own
    assert not np.allclose(no_panel, P, atol=1e-8)
    with pytest.raises(SpecificationError, match="give a seed"):
        fit.predict(new, draws=10)


def test_quasi_random_draws():
    for kind in ("scrambled_halton", "sobol"):
        a, b, c = make_draws(kind, 50, 64, 2, seed=1), make_draws(kind, 50, 64, 2, seed=1), make_draws(kind, 50, 64, 2, seed=2)
        assert a.shape == (50, 64, 2) and np.array_equal(a, b) and not np.allclose(a, c)
        from scipy.stats import norm

        u = norm.cdf(a.reshape(-1, 2))
        assert np.all(np.abs(u.mean(axis=0) - 0.5) < 0.005)  # a low-discrepancy sequence: close to uniform
        assert np.all(np.abs(np.histogram(u[:, 0], bins=10, range=(0, 1))[0] / len(u) - 0.1) < 0.01)
    assert np.array_equal(make_draws("halton", 10, 5, 3), halton_draws(10, 5, 3))
    with pytest.raises(SpecificationError, match="draw_type"):
        make_draws("lattice", 1, 1, 1)


def test_quasi_random_estimates_agree_with_halton(shop):
    kw = {"random": {"quality": "normal"}, "panel": "person", "alternative_constants": True, "draws": 100}
    h = mixed_logit(shop, "chosen", ["price", "quality"], **kw)
    s = mixed_logit(shop, "chosen", ["price", "quality"], draw_type="sobol", **kw)
    assert np.allclose(h.values, s.values, atol=0.1) and "scrambled Sobol" in " ".join(s.summary().notes)
    with pytest.raises(SpecificationError, match="draw_type"):
        mixed_logit(shop, "chosen", ["price", "quality"], draw_type="lattice", **kw)
