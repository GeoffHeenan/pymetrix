"""The debt-dynamics identity, its decompositions, the debt-stabilising primary balance and gross financing needs:
small examples worked by hand, the special cases' closed forms (Escolano 2010; the SRDSF guidance note's Box 3), the
decompositions adding up, and an independent calculation in levels (local- and foreign-currency stocks in their own
currencies, interest and flows at their exchange rates, the year's debt found by fixed-point iteration on the
Debt Dynamics Tool manual's equation (1)) against the plugin's closed form in ratios (its equation (8))."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix_fiscal import DSA, Assumptions, DebtProfile, engine, layout


def _dsa(history: dict, projection: dict, **kw) -> DSA:
    """A DSA from one or more history rows (each a dict of the layout's columns, with ``year``) and projection rows."""
    hist = layout.to_annual(pd.DataFrame(history))
    proj = layout.to_annual(pd.DataFrame(projection))
    return DSA(DebtProfile(hist), Assumptions(proj), **kw)


def test_one_currency_by_hand():
    """d(t) = d(t-1) (1 + i)/((1 + g)(1 + pi)) - pb: 50 per cent of GDP, 5 per cent interest, 2 per cent growth, 3 per
    cent inflation and a surplus of 1 per cent give 52.5/1.0506 - 1 (Escolano 2010, the identity with one currency)."""
    dsa = _dsa({"year": [2025], "debt": [50.0]},
               {"year": [2026], "growth": [2.0], "inflation": [3.0], "interest": [5.0], "primary_balance": [1.0]})
    path = dsa.project()
    assert path.debt.iloc[0] == pytest.approx(52.5 / 1.0506 - 1, abs=1e-12)
    parts = path.decomposition("mac2013").iloc[0]
    d = 50.0
    assert parts["real_interest"] == pytest.approx((0.05 - 0.03 * 1.02) / 1.0506 * d, abs=1e-12)
    assert parts["real_growth"] == pytest.approx(-0.02 / 1.0506 * d, abs=1e-12)
    assert parts["exchange_rate"] == pytest.approx(0.0, abs=1e-14)
    assert parts["primary_deficit"] == -1.0
    # the stabilising balance: (i - n)/(1 + n) d, n nominal growth
    assert path.stabilising_balance.iloc[0] == pytest.approx((0.05 - 0.0506) / 1.0506 * d, abs=1e-12)


def test_zero_growth_and_inflation():
    """With no growth or inflation the ratio moves as the level: d(t) = d(t-1)(1 + i) - pb + of."""
    dsa = _dsa({"year": [2025], "debt": [40.0]},
               {"year": [2026, 2027], "growth": [0.0, 0.0], "inflation": [0.0, 0.0], "interest": [4.0, 6.0],
                "primary_balance": [-2.0, 0.5], "other_flows": [1.0, 0.0]})
    d = dsa.project().debt
    assert d.iloc[0] == pytest.approx(40 * 1.04 + 2 + 1, abs=1e-12)
    assert d.iloc[1] == pytest.approx(d.iloc[0] * 1.06 - 0.5, abs=1e-12)


def test_a_pure_depreciation():
    """A 30 per cent depreciation with 60 per cent of the debt in foreign currency, nothing else moving: debt rises by
    0.6 x 0.3 of itself (the lab's exercise 3 in the design note), all of it the exchange rate in both decompositions."""
    dsa = _dsa({"year": [2025], "debt": [50.0], "fx_share": [60.0], "exchange_rate": [100.0]},
               {"year": [2026], "growth": [0.0], "inflation": [0.0], "interest": [0.0], "primary_balance": [0.0],
                "exchange_rate": [130.0], "fx_share": [60.0 * 1.3 / 1.18]})
    path = dsa.project()
    assert path.debt.iloc[0] == pytest.approx(50 * 1.18, abs=1e-12)
    assert path.decomposition("mac2013").iloc[0]["exchange_rate"] == pytest.approx(9.0, abs=1e-12)
    srdsf = path.decomposition("srdsf").iloc[0]
    assert srdsf["real_exchange_rate"] == pytest.approx(9.0, abs=1e-12)  # z = 0.3 with no inflation at home or abroad
    assert srdsf["relative_inflation"] == pytest.approx(0.0, abs=1e-14)
    assert path.frame["fx_share"].iloc[0] == pytest.approx(60 * 1.3 / 1.18)


def _levels_case():
    """Debt of 100 units of foreign currency (at 1.0) and 100 of local currency, GDP 400; then the exchange rate ends
    the year at 1.2 and averages 1.1, foreign-currency interest is 5 per cent and local 10 per cent, the primary
    surplus 10, nominal GDP 420 (5 per cent real growth, no inflation)."""
    history = {"year": [2025], "debt": [50.0], "fx_share": [50.0], "exchange_rate": [1.0], "exchange_rate_avg": [1.0]}
    common = {"year": [2026], "growth": [5.0], "inflation": [0.0], "interest_domestic": [10.0], "interest_foreign": [5.0],
              "exchange_rate": [1.2], "exchange_rate_avg": [1.1], "primary_balance": [100 * 10 / 420]}
    return history, common


def test_intra_year_exchange_rate_by_hand():
    """The borrowing requirement is 5.5 (interest on foreign debt at the average rate) + 10 - 10 = 5.5 in local
    currency. Financed at home, debt is 1.2 x 100 + 105.5 = 225.5 and nothing is revalued within the year. Financed
    abroad at the average rate (5 units), debt is 1.2 x 105 + 100 = 226: 0.5 more, the stock-flow adjustment
    (1.2 - 1.1) x 5 of the manual's equation (7)."""
    history, common = _levels_case()
    home = _dsa(history, {**common, "fx_share": [100 * 120 / 225.5]}).project()
    assert home.debt.iloc[0] == pytest.approx(100 * 225.5 / 420, abs=1e-12)
    assert home.decomposition().iloc[0]["intra_year_fx"] == pytest.approx(0.0, abs=1e-12)
    abroad = _dsa(history, {**common, "fx_share": [100 * 126 / 226]}).project()
    assert abroad.debt.iloc[0] == pytest.approx(100 * 226 / 420, abs=1e-12)
    assert abroad.decomposition().iloc[0]["intra_year_fx"] == pytest.approx(100 * 0.5 / 420, abs=1e-12)
    # the effective rate: 15.5 of interest over last year's debt of 200
    assert abroad.frame["interest"].iloc[0] == pytest.approx(100 * 15.5 / 200, abs=1e-12)
    # "end of year throughout": interest on foreign debt at 1.2 and no intra-year term: 1.2 x 100 + 100 + 6 + 10 - 10
    end = _dsa(history, {**common, "fx_share": [100 * 126 / 226]}, exchange="end").project()
    assert end.debt.iloc[0] == pytest.approx(100 * 226 / 420, abs=1e-12)
    assert end.frame["interest"].iloc[0] == pytest.approx(100 * 16 / 200, abs=1e-12)


def _random_case(seed: int, years: int = 8):
    rng = np.random.default_rng(seed)
    history = {"year": [2025], "debt": [rng.uniform(20, 120)], "fx_share": [rng.uniform(0, 90)],
               "short_term_share": [rng.uniform(0, 30)], "exchange_rate": [rng.uniform(0.5, 200)]}
    eop = history["exchange_rate"][0] * np.cumprod(1 + rng.normal(0.03, 0.08, years))
    projection = {"year": list(range(2026, 2026 + years)), "growth": rng.normal(3, 3, years),
                  "inflation": rng.normal(5, 3, years), "interest_domestic": rng.uniform(2, 15, years),
                  "interest_foreign": rng.uniform(0, 8, years), "exchange_rate": eop,
                  "exchange_rate_avg": eop / (1 + rng.normal(0.015, 0.03, years)), "fx_share": rng.uniform(0, 90, years),
                  "short_term_share": rng.uniform(0, 30, years), "primary_balance": rng.normal(0, 3, years),
                  "other_flows": rng.normal(0, 1, years), "amortisation": rng.uniform(1, 8, years),
                  "foreign_inflation": rng.normal(2, 1, years)}
    return history, projection


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("style", ["srdsf", "mac2013"])
def test_the_decompositions_add_up(seed, style):
    """Each year's components add up to the change in debt to 1e-12, with no residual in a projection."""
    history, projection = _random_case(seed)
    path = _dsa(history, projection, style=style).project()
    parts = path.decomposition(style)
    np.testing.assert_allclose(parts.drop(columns=["change"]).sum(axis=1), parts["change"], atol=1e-12, rtol=0)
    assert path.largest_residual() < 1e-12
    other = "mac2013" if style == "srdsf" else "srdsf"
    np.testing.assert_allclose(path.decomposition(other).drop(columns=["change"]).sum(axis=1), parts["change"], atol=1e-12)


@pytest.mark.parametrize("seed", range(6))
def test_levels_against_ratios(seed):
    """The ratios from the closed form (8) equal debt computed in levels from equation (1): local- and foreign-currency
    stocks, foreign interest and flows at the average rate, the stock at the end-of-year rate, the year's financing
    split between currencies so that the foreign-currency share is the assumed one, and the stock-flow term found by
    iterating (1) to a fixed point (no algebra shared with the plugin's solution for d(t))."""
    history, projection = _random_case(seed)
    path = _dsa(history, projection).project()
    p = {k: np.asarray(v, dtype=float) for k, v in projection.items()}
    y = 1000.0
    e_prev = history["exchange_rate"][0]
    total = history["debt"][0] / 100 * y
    df_prev = history["fx_share"][0] / 100 * total / e_prev  # in foreign currency
    dd_prev = total - df_prev * e_prev
    out = []
    for t in range(len(p["growth"])):
        y = y * (1 + p["growth"][t] / 100) * (1 + p["inflation"][t] / 100)
        e, ea = p["exchange_rate"][t], p["exchange_rate_avg"][t]
        pb, of = p["primary_balance"][t] / 100 * y, p["other_flows"][t] / 100 * y
        base = e * df_prev + dd_prev + ea * p["interest_foreign"][t] / 100 * df_prev + p["interest_domestic"][t] / 100 * dd_prev - pb + of
        d_level = base
        for _ in range(500):  # D = base + (e - e_avg)(D^f(t) - D^f(t-1)), D^f(t) = alpha D / e
            df_new = p["fx_share"][t] / 100 * d_level / e
            d_level = base + (e - ea) * (df_new - df_prev)
        df_prev = p["fx_share"][t] / 100 * d_level / e
        dd_prev = d_level - e * df_prev
        out.append(100 * d_level / y)
    np.testing.assert_allclose(path.debt.to_numpy(), out, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("seed", range(4))
def test_the_stabilising_balance_stabilises(seed):
    """Projecting each year with the primary balance at its debt-stabilising level holds debt at last year's ratio."""
    history, projection = _random_case(seed, years=1)
    path = _dsa(history, projection).project()
    star = float(path.stabilising_balance.iloc[0])
    held = _dsa(history, {**projection, "primary_balance": [star]}).project()
    assert held.debt.iloc[0] == pytest.approx(history["debt"][0], abs=1e-10)


def test_the_srdsf_stabilising_balance():
    """The SRDSF's (Box 3): with no change in the real exchange rate and no stock-flow terms, the balance it gives
    holds debt; with no foreign inflation it equals the box's last form d/(1 + g) ((pi - pi_f)/(1 + pi) alpha + r - g)."""
    g, pi, pif, i, alpha, d = 0.03, 0.05, 0.0, 0.07, 0.4, 60.0
    eps = (1 + pi) / (1 + pif) - 1  # the nominal depreciation that keeps the real exchange rate unchanged
    hist = {"year": [2025], "debt": [d], "fx_share": [100 * alpha], "exchange_rate": [10.0]}
    proj = {"year": [2026], "growth": [100 * g], "inflation": [100 * pi], "interest": [100 * i], "primary_balance": [0.0],
            "exchange_rate": [10.0 * (1 + eps)], "foreign_inflation": [100 * pif]}
    path = _dsa(hist, proj).project()
    star = float(path.frame["stabilising_balance_srdsf"].iloc[0])
    r = (1 + i) / (1 + pi) - 1
    assert star == pytest.approx(d / (1 + g) * ((pi - pif) / (1 + pi) * alpha + r - g), abs=1e-12)
    held = _dsa(hist, {**proj, "primary_balance": [star]}).project()
    assert held.debt.iloc[0] == pytest.approx(d, abs=1e-10)


def test_gross_financing_needs_by_hand():
    """GFN = primary deficit + interest + amortisation + last year's short-term debt + other flows."""
    dsa = _dsa({"year": [2025], "debt": [60.0], "short_term_share": [10.0]},
               {"year": [2026], "growth": [4.0], "inflation": [0.0], "interest": [5.0], "primary_balance": [-2.0],
                "amortisation": [3.0], "other_flows": [0.5], "short_term_share": [12.0]})
    path = dsa.project()
    parts = path.financing.iloc[0]
    assert parts["interest"] == pytest.approx(0.05 * 60 / 1.04, abs=1e-12)
    assert parts["short_term"] == pytest.approx(0.10 * 60 / 1.04, abs=1e-12)
    assert path.gfn.iloc[0] == pytest.approx(2.0 + 0.05 * 60 / 1.04 + 3.0 + 6 / 1.04 + 0.5, abs=1e-12)


def test_history_residual_is_what_the_identity_leaves():
    """On history the residual is the actual change less what the identity explains: a ratio 1 point above the
    identity's leaves a residual of 1."""
    hist = {"year": [2024, 2025], "debt": [50.0, 52.5 / 1.0506 - 1 + 1.0], "growth": [2.0, 2.0], "inflation": [3.0, 3.0],
            "interest": [5.0, 5.0], "primary_balance": [1.0, 1.0]}
    proj = {"year": [2026], "growth": [2.0], "inflation": [3.0], "interest": [5.0], "primary_balance": [1.0]}
    history = _dsa(hist, proj).decompose()
    assert history.kind == "history"
    assert history.contributions["residual"].iloc[0] == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(history.decomposition().drop(columns=["change"]).sum(axis=1), history.frame["change"], atol=1e-12)


def test_engine_broadcasts_over_draws():
    """The evaluator takes a leading axis (draws or scenarios): each row as if projected alone."""
    history, projection = _random_case(3)
    path = _dsa(history, projection).project()
    dsa = _dsa(history, projection)
    x = layout.drivers(dsa.inputs(), dsa.profile.frame.iloc[-1])
    stacked = engine.Drivers(**{k: (np.stack([v, v]) if isinstance(v, np.ndarray) else v) for k, v in engine.as_dict(x).items()})
    d = engine.project(np.array([history["debt"][0] / 100] * 2), stacked)
    np.testing.assert_allclose(d * 100, np.stack([path.debt.to_numpy()] * 2), rtol=1e-14)
