"""The one-asset and two-asset HANK models of sequence-jacobian's notebooks (``notebooks/hank.ipynb`` and
``notebooks/two_asset.ipynb`` at the repository's commit eb4ac4c): their blocks, calibrations, steady-state and
equilibrium problems, so that the plugin's results can be checked against the notebooks and the library.

The one-asset model is built from the plugin's standard blocks, which are the notebook's. The two-asset model's
pricing, investment, finance and union blocks are the ones sequence-jacobian ships in
``sequence_jacobian.examples.two_asset``, which the notebook imports; its production block is combined and solved
as the notebook does.
"""

from __future__ import annotations

from typing import Any

from .. import households, standard

ONE_ASSET_CALIBRATION = {"eis": 0.5, "frisch": 0.5, "rho_e": 0.966, "sd_e": 0.5, "nE": 7, "amin": 0.0, "amax": 150,
                         "nA": 500, "Y": 1.0, "Z": 1.0, "pi": 0.0, "mu": 1.2, "kappa": 0.1, "rstar": 0.005, "phi": 1.5,
                         "B": 5.6}
ONE_ASSET_STEADY_STATE = {"unknowns": {"beta": 0.986, "vphi": 0.8}, "targets": {"asset_mkt": 0.0, "labor_mkt": 0.0},
                          "solver": "hybr"}
ONE_ASSET_EQUILIBRIUM = {"unknowns": ["pi", "w", "Y"], "targets": ["nkpc_res", "asset_mkt", "labor_mkt"]}

TWO_ASSET_CALIBRATION = {"Y": 1.0, "N": 1.0, "K": 10.0, "r": 0.0125, "rstar": 0.0125, "tot_wealth": 14, "delta": 0.02,
                         "pi": 0.0, "kappap": 0.1, "muw": 1.1, "Bh": 1.04, "Bg": 2.8, "G": 0.2, "eis": 0.5, "frisch": 1.0,
                         "chi0": 0.25, "chi2": 2, "epsI": 4, "omega": 0.005, "kappaw": 0.1, "phi": 1.5, "nZ": 3, "nB": 50,
                         "nA": 70, "nK": 50, "bmax": 50, "amax": 4000, "kmax": 1, "rho_z": 0.966, "sigma_z": 0.92}
TWO_ASSET_STEADY_STATE = {"unknowns": {"beta": 0.976, "chi1": 6.5}, "targets": {"asset_mkt": 0.0, "B": "Bh"},
                          "solver": "broyden_custom"}
TWO_ASSET_EQUILIBRIUM = {"unknowns": ["r", "w", "Y"], "targets": ["asset_mkt", "fisher", "wnkpc"]}


def one_asset_blocks() -> tuple[list[Any], list[Any]]:
    """The model's blocks and the steady state's (the Phillips curve replaced by w = Z / mu)."""
    hh = households.one_asset_labor()
    common = [hh, standard.sticky_price_firm, standard.taylor_rule, standard.fiscal, standard.market_clearing_hank]
    return [*common, standard.nkpc], [*common, standard.nkpc_steady]


def two_asset_blocks() -> tuple[list[Any], list[Any]]:
    """The model's blocks and the steady state's (partial_ss and union_ss calibrate the markup, the capital share,
    TFP, the wage and the disutility of work)."""
    from sequence_jacobian import combine
    from sequence_jacobian.examples import two_asset as m

    hh = households.two_asset()
    production = combine([m.labor, m.investment]).solved(unknowns={"Q": 1.0, "K": 10.0}, targets=["inv", "val"],
                                                         solver="broyden_custom")
    blocks = [hh, production, m.pricing_solved, m.arbitrage_solved, m.dividend, standard.taylor_rule_nominal,
              standard.fiscal_labor_tax, m.share_value, m.finance, m.wage, m.union, m.mkt_clearing]
    steady = [hh, m.partial_ss, m.union_ss, m.dividend, standard.taylor_rule_nominal, standard.fiscal_labor_tax,
              m.share_value, m.finance, m.mkt_clearing]
    return blocks, steady
