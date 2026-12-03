"""The debt-dynamics identity, evaluated once for projections, stress tests and history (and, in phase 2, draws).

Everything here works on NumPy arrays of fractions (0.05 for 5 per cent), with years on the last axis, so that a
leading axis of draws or scenarios broadcasts. Notation, for year t (the Debt Dynamics Tool's, Acosta-Ormaechea and
Martinez 2021, "DDT", section III):

- ``d`` gross debt to GDP; ``alpha`` the foreign-currency share of debt at the end of the year;
- ``g`` real growth; ``pi`` GDP-deflator inflation; ``rho = (1 + g)(1 + pi)`` one plus nominal growth;
- ``eps`` the depreciation of the end-of-period exchange rate (local currency per foreign unit), ``e(t)/e(t-1) - 1``;
- ``a`` the average exchange rate over the end-of-period one, ``e_avg(t)/e_eop(t)`` (1: no intra-year effects);
- ``j`` the effective interest rate, local-currency interest paid in t over debt at the end of t-1 (with foreign-
  currency interest valued at the average rate: DDT footnote 10); ``i_nv`` the same without valuation effects;
- ``pb`` the primary balance and ``of`` other net debt-creating flows, both to GDP; ``pif`` foreign inflation.

The identity in levels (DDT equation (1)), divided by GDP:

    d(t) = (1 + alpha(t-1) eps) d(t-1)/rho + j d(t-1)/rho - pb + of + sf,
    sf   = (1 - a) [alpha(t) d(t) - alpha(t-1) (1 + eps) d(t-1)/rho]       (DDT (7): intra-year exchange rate changes)

and, solved for d(t) (DDT (8)), d(t) = mu [K d(t-1)/rho - pb + of] with mu = 1 / (1 - (1 - a) alpha(t)) and
K = 1 + alpha(t-1) eps + j - (1 - a) alpha(t-1)(1 + eps).
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np

# the drivers, in the order the layout lists them; each an array of fractions by year
DRIVERS = ("g", "pi", "j", "i_nv", "eps", "a", "alpha", "pb", "of", "pif", "amort")

# the two decompositions' components, in the order shown, each with its label
SRDSF = (("real_interest", "Real interest rate"), ("real_growth", "Real GDP growth"),
         ("real_exchange_rate", "Real exchange rate"), ("relative_inflation", "Relative inflation"),
         ("primary_deficit", "Primary deficit"), ("other_flows", "Other debt-creating flows"),
         ("intra_year_fx", "Intra-year exchange rate changes"), ("residual", "Residual"))
MAC2013 = (("real_interest", "Real interest rate"), ("real_growth", "Real GDP growth"),
           ("exchange_rate", "Exchange rate depreciation"), ("primary_deficit", "Primary deficit"),
           ("other_flows", "Other debt-creating flows"), ("intra_year_fx", "Intra-year exchange rate changes"),
           ("residual", "Residual"))
STYLES = {"srdsf": SRDSF, "mac2013": MAC2013}
GFN = (("primary_deficit", "Primary deficit"), ("interest", "Interest"), ("amortisation", "Amortisation (medium and long term)"),
       ("short_term", "Short-term debt at original maturity"), ("other_flows", "Other debt-creating flows"))


@dataclass(frozen=True)
class Drivers:
    """The year-by-year drivers of debt, as arrays of fractions (years last). ``alpha0`` and ``short0`` are the
    foreign-currency and short-term shares at the end of the year before the first."""

    g: np.ndarray
    pi: np.ndarray
    j: np.ndarray
    i_nv: np.ndarray
    eps: np.ndarray
    a: np.ndarray
    alpha: np.ndarray
    pb: np.ndarray
    of: np.ndarray
    pif: np.ndarray
    amort: np.ndarray
    short: np.ndarray
    alpha0: Any
    short0: Any

    def with_(self, **changes: Any) -> Drivers:
        return replace(self, **changes)

    def lagged_alpha(self) -> np.ndarray:
        """alpha(t-1) for each year t."""
        first = np.broadcast_to(np.asarray(self.alpha0, dtype=float), self.alpha.shape[:-1])[..., None]
        return np.concatenate([first, self.alpha[..., :-1]], axis=-1)

    def lagged_short(self) -> np.ndarray:
        first = np.broadcast_to(np.asarray(self.short0, dtype=float), self.short.shape[:-1])[..., None]
        return np.concatenate([first, self.short[..., :-1]], axis=-1)


def effective_rates(alpha_lag: np.ndarray, eps: np.ndarray, a: np.ndarray, *, interest: np.ndarray | None = None,
                    domestic: np.ndarray | None = None, foreign: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``(j, i_nv)``: the effective interest rate with and without valuation effects.

    From the rates on local- and foreign-currency debt (DDT footnote 10 and equation (3)):
    j = alpha(t-1) i_f (1 + eps) a + (1 - alpha(t-1)) i_d and i_nv = alpha(t-1) i_f + (1 - alpha(t-1)) i_d.
    From one implicit rate on total debt (interest paid over last year's debt, as the SRDSF's Box 3 and the 2013 MAC
    DSA use it), j is that rate and i_nv = j / (1 + alpha(t-1) eps): the rate before the foreign-currency interest bill
    is revalued, so that the 2013 decomposition's exchange-rate term is alpha eps (1 + i_nv) as its Figure 2 writes it."""
    if interest is not None:
        j = np.asarray(interest, dtype=float)
        return j, j / (1 + alpha_lag * eps)
    j = alpha_lag * foreign * (1 + eps) * a + (1 - alpha_lag) * domestic
    return j, alpha_lag * foreign + (1 - alpha_lag) * domestic


def project(d0: Any, x: Drivers) -> np.ndarray:
    """Debt to GDP for each year, from ``d0`` at the end of the year before the first (DDT (8))."""
    alpha_lag = x.lagged_alpha()
    rho = (1 + x.g) * (1 + x.pi)
    k = 1 + alpha_lag * x.eps + x.j - (1 - x.a) * alpha_lag * (1 + x.eps)
    mu = 1 / (1 - (1 - x.a) * x.alpha)
    out = np.empty(np.broadcast_shapes(np.shape(d0) + (1,), rho.shape), dtype=float)
    prev = np.broadcast_to(np.asarray(d0, dtype=float), out.shape[:-1])
    for t in range(out.shape[-1]):
        prev = mu[..., t] * (k[..., t] * prev / rho[..., t] - x.pb[..., t] + x.of[..., t])
        out[..., t] = prev
    return out


def _lag(d: np.ndarray, d0: Any) -> np.ndarray:
    first = np.broadcast_to(np.asarray(d0, dtype=float), d.shape[:-1])[..., None]
    return np.concatenate([first, d[..., :-1]], axis=-1)


def contributions(d: np.ndarray, d0: Any, x: Drivers, style: str = "srdsf") -> dict[str, np.ndarray]:
    """Each year's change in debt, ``d - d(t-1)``, split into the components of ``style`` (``STYLES``), which add up
    to it exactly: the residual is what the identity does not explain (zero in projections, to rounding).

    ``"mac2013"``: the 2013 MAC DSA guidance note's automatic debt dynamics (its Figure 2, notes 4/ and 5/), as the
    DDT's equation (3) writes them with local- and foreign-currency rates: the real interest rate
    (i_nv - pi (1 + g))/rho d(t-1), real growth -g/rho d(t-1) and the exchange rate (alpha eps + j - i_nv)/rho d(t-1).

    ``"srdsf"``: the SRDSF guidance note's Box 3 in real terms: the real interest rate ((1 + j)/(1 + pi) - 1)/(1 + g)
    d(t-1), real growth -g/(1 + g) d(t-1), the real exchange rate z alpha d(t-1)/((1 + g)(1 + pi_f)) with
    1 + z = (1 + eps)(1 + pi_f)/(1 + pi), and relative inflation (pi - pi_f)/((1 + pi_f) rho) alpha d(t-1).

    Both share the primary deficit (-pb), other flows (of) and the intra-year exchange rate term (sf)."""
    if style not in STYLES:
        raise ValueError(f"style is 'srdsf' or 'mac2013', not {style!r}")
    prev = _lag(d, d0)
    alpha_lag = x.lagged_alpha()
    rho = (1 + x.g) * (1 + x.pi)
    sf = (1 - x.a) * (x.alpha * d - alpha_lag * (1 + x.eps) * prev / rho)
    out: dict[str, np.ndarray] = {}
    if style == "mac2013":
        out["real_interest"] = (x.i_nv - x.pi * (1 + x.g)) / rho * prev
        out["real_growth"] = -x.g / rho * prev
        out["exchange_rate"] = (alpha_lag * x.eps + x.j - x.i_nv) / rho * prev
    else:
        z = (1 + x.eps) * (1 + x.pif) / (1 + x.pi) - 1
        out["real_interest"] = ((1 + x.j) / (1 + x.pi) - 1) / (1 + x.g) * prev
        out["real_growth"] = -x.g / (1 + x.g) * prev
        out["real_exchange_rate"] = z * alpha_lag * prev / ((1 + x.g) * (1 + x.pif))
        out["relative_inflation"] = (x.pi - x.pif) / ((1 + x.pif) * rho) * alpha_lag * prev
    out["primary_deficit"] = -x.pb
    out["other_flows"] = x.of + 0 * prev
    out["intra_year_fx"] = sf
    out["residual"] = (d - prev) - sum(out.values())
    return out


def stabilising_balance(d_prev: np.ndarray, x: Drivers) -> np.ndarray:
    """The primary balance that keeps each year's debt ratio at the previous year's, given that year's other drivers
    (DDT Appendix IV.A, equation (14), from (8)): pb* = K d(t-1)/rho + of - d(t-1)/mu."""
    alpha_lag = x.lagged_alpha()
    rho = (1 + x.g) * (1 + x.pi)
    k = 1 + alpha_lag * x.eps + x.j - (1 - x.a) * alpha_lag * (1 + x.eps)
    mu = 1 / (1 - (1 - x.a) * x.alpha)
    return k * d_prev / rho + x.of - d_prev / mu


def stabilising_balance_srdsf(d_prev: np.ndarray, x: Drivers) -> np.ndarray:
    """The SRDSF's debt-stabilising primary balance (guidance note, Box 3): Delta d = 0 with no change in the real
    exchange rate (z = 0) and no stock-flow adjustment, (r - g)/(1 + g) d(t-1) + (pi - pi_f)/((1 + pi_f) rho) alpha
    d(t-1). This is the box's middle expression; its last form, d(t-1)/(1 + g) ((pi - pi_f)/(1 + pi) alpha + r - g),
    leaves out a factor 1/(1 + pi_f) on the inflation term and equals it only when foreign inflation is zero."""
    alpha_lag = x.lagged_alpha()
    rho = (1 + x.g) * (1 + x.pi)
    r = (1 + x.j) / (1 + x.pi) - 1
    return (r - x.g) / (1 + x.g) * d_prev + (x.pi - x.pif) / ((1 + x.pif) * rho) * alpha_lag * d_prev


def financing_needs(d_prev: np.ndarray, x: Drivers) -> dict[str, np.ndarray]:
    """Gross financing needs and their parts, to GDP: the primary deficit, interest (j d(t-1)/rho), the amortisation
    of medium- and long-term debt as given, short-term debt at original maturity (last year's short-term debt,
    s(t-1) (1 + alpha(t-1) eps) d(t-1)/rho, its foreign-currency part at this year's exchange rate) and other flows."""
    rho = (1 + x.g) * (1 + x.pi)
    alpha_lag = x.lagged_alpha()
    return {"primary_deficit": -x.pb, "interest": x.j * d_prev / rho, "amortisation": x.amort + 0 * d_prev,
            "short_term": x.lagged_short() * (1 + alpha_lag * x.eps) * d_prev / rho, "other_flows": x.of + 0 * d_prev}


def as_dict(x: Drivers) -> dict[str, Any]:
    return {f.name: getattr(x, f.name) for f in fields(x)}
