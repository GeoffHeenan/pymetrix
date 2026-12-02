"""Standard aggregate blocks: firms, monetary and fiscal policy, market clearing. Each is a sequence-jacobian simple
block (``@simple``), as the package's notebooks write them (adapted, MIT licence: THIRD-PARTY-NOTICES.md), so the
examples built from them reproduce the notebooks.

    from pymetrix_ha import standard
    standard.taylor_rule                 # r = (1 + rstar(-1) + phi * pi(-1)) / (1 + pi) - 1
    standard.parameters("taylor_rule")   # a Table: its inputs and outputs, each with what it is

``CATALOGUE`` lists them with what each computes; ``parameters(name)`` gives each block's inputs and outputs with
what they are. ``(-1)`` is last period's value and ``(+1)`` next period's, as sequence-jacobian writes lags and leads.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sequence_jacobian import simple

__all__ = ["CATALOGUE", "PARAMETERS", "firm", "fiscal", "fiscal_labor_tax", "market_clearing_capital",
           "market_clearing_hank", "nkpc", "nkpc_steady", "parameters", "sticky_price_firm", "taylor_rule",
           "taylor_rule_nominal"]


# firms --------------------------------------------------------------------------------------------------------------

@simple
def firm(K, L, Z, alpha, delta):
    r = alpha * Z * (K(-1) / L) ** (alpha - 1) - delta
    w = (1 - alpha) * Z * (K(-1) / L) ** alpha
    Y = Z * K(-1) ** alpha * L ** (1 - alpha)
    return r, w, Y


@simple
def sticky_price_firm(Y, w, Z, pi, mu, kappa):
    L = Y / Z
    Div = Y - w * L - mu / (mu - 1) / (2 * kappa) * (1 + pi).apply(np.log) ** 2 * Y
    return L, Div


@simple
def nkpc(pi, w, Z, Y, r, mu, kappa):
    nkpc_res = kappa * (w / Z - 1 / mu) + Y(+1) / Y * (1 + pi(+1)).apply(np.log) / (1 + r(+1)) - (1 + pi).apply(np.log)
    return nkpc_res


@simple
def nkpc_steady(Z, mu):
    w = Z / mu
    return w


# monetary policy ------------------------------------------------------------------------------------------------------

@simple
def taylor_rule(pi, rstar, phi):
    r = (1 + rstar(-1) + phi * pi(-1)) / (1 + pi) - 1
    return r


@simple
def taylor_rule_nominal(rstar, pi, phi):
    i = rstar + phi * pi
    return i


# fiscal policy --------------------------------------------------------------------------------------------------------

@simple
def fiscal(r, B):
    Tax = r * B
    return Tax


@simple
def fiscal_labor_tax(r, w, N, G, Bg):
    tax = (r * Bg + G) / w / N
    return tax


# market clearing ------------------------------------------------------------------------------------------------------

@simple
def market_clearing_capital(K, A, Y, C, delta):
    asset_mkt = A - K
    goods_mkt = Y - C - delta * K
    return asset_mkt, goods_mkt


@simple
def market_clearing_hank(A, NE, C, L, Y, B, pi, mu, kappa):
    asset_mkt = A - B
    labor_mkt = NE - L
    goods_mkt = Y - C - mu / (mu - 1) / (2 * kappa) * (1 + pi).apply(np.log) ** 2 * Y
    return asset_mkt, labor_mkt, goods_mkt


CATALOGUE: dict[str, str] = {
    "firm": "a competitive Cobb-Douglas firm renting capital and labour: r, w and Y from K(-1), L and TFP Z",
    "sticky_price_firm": "a firm with Rotemberg price adjustment costs: labour L = Y / Z and dividends Div",
    "nkpc": "the New Keynesian Phillips curve, as a residual (nkpc_res = 0 in equilibrium)",
    "nkpc_steady": "the Phillips curve in the steady state (zero inflation): the real wage w = Z / mu",
    "taylor_rule": "a Taylor rule for the real rate: r = (1 + rstar(-1) + phi * pi(-1)) / (1 + pi) - 1",
    "taylor_rule_nominal": "a Taylor rule for the nominal rate: i = rstar + phi * pi",
    "fiscal": "a balanced budget: taxes pay the interest on a constant debt B (Tax = r * B)",
    "fiscal_labor_tax": "a labour tax rate that pays interest on debt Bg and spending G: tax = (r * Bg + G) / (w * N)",
    "market_clearing_capital": "the asset market (A = K) and goods market (Y = C + delta * K) of Krusell and Smith",
    "market_clearing_hank": "the asset (A = B), labour (NE = L) and goods (Y = C + price adjustment costs) markets of "
                            "the one-asset HANK model",
}

PARAMETERS: dict[str, dict[str, str]] = {
    "firm": {"K": "capital (its value last period is used)", "L": "labour", "Z": "total factor productivity",
             "alpha": "the capital share", "delta": "the depreciation rate",
             "r": "output: the real interest rate, the marginal product of capital less depreciation",
             "w": "output: the wage, the marginal product of labour", "Y": "output: output"},
    "sticky_price_firm": {"Y": "output", "w": "the real wage", "Z": "productivity", "pi": "inflation",
                          "mu": "the steady-state markup", "kappa": "the slope of the Phillips curve",
                          "L": "output: labour demand", "Div": "output: dividends, after price adjustment costs"},
    "nkpc": {"pi": "inflation", "w": "the real wage", "Z": "productivity", "Y": "output", "r": "the real interest rate",
             "mu": "the steady-state markup", "kappa": "the slope of the Phillips curve",
             "nkpc_res": "output: the Phillips curve's residual (an equilibrium target)"},
    "nkpc_steady": {"Z": "productivity", "mu": "the steady-state markup", "w": "output: the real wage, Z / mu"},
    "taylor_rule": {"pi": "inflation", "rstar": "the rule's intercept (the natural rate; a monetary shock moves it)",
                    "phi": "the response to inflation", "r": "output: the real interest rate"},
    "taylor_rule_nominal": {"rstar": "the rule's intercept (a monetary shock moves it)", "pi": "inflation",
                            "phi": "the response to inflation", "i": "output: the nominal interest rate"},
    "fiscal": {"r": "the real interest rate", "B": "government debt", "Tax": "output: lump-sum taxes"},
    "fiscal_labor_tax": {"r": "the real interest rate", "w": "the wage", "N": "hours", "G": "government spending",
                         "Bg": "government debt", "tax": "output: the labour tax rate"},
    "market_clearing_capital": {"K": "capital", "A": "households' assets", "Y": "output", "C": "consumption",
                                "delta": "the depreciation rate", "asset_mkt": "output: A - K",
                                "goods_mkt": "output: Y - C - delta * K (holds in the steady state)"},
    "market_clearing_hank": {"A": "households' assets", "NE": "effective labour supplied", "C": "consumption",
                             "L": "labour demanded", "Y": "output", "B": "government debt", "pi": "inflation",
                             "mu": "the markup", "kappa": "the Phillips curve's slope", "asset_mkt": "output: A - B",
                             "labor_mkt": "output: NE - L", "goods_mkt": "output: Y - C - price adjustment costs"},
}


def parameters(name: str) -> Any:
    """A standard block's inputs and outputs, each with what it is (a ``Table``)."""
    from pymetrix.errors import SpecificationError
    from pymetrix.output import Table

    if name not in PARAMETERS:
        raise SpecificationError(f"no standard block {name!r}; they are {', '.join(PARAMETERS)}")
    rows = [[text.removeprefix("output: "), "output" if text.startswith("output: ") else "input"]
            for text in PARAMETERS[name].values()]
    return Table(["what it is", "kind"], rows, index=list(PARAMETERS[name]), title=f"standard.{name}", index_name="name",
                 notes=[CATALOGUE[name]])
