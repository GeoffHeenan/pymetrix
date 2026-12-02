"""Example models, matched to sequence-jacobian's published notebooks.

- ``krusell_smith()``: Krusell and Smith's (1998) model as the package's Krusell-Smith notebook calibrates it (seven
  income states, 500 asset points, a capital share of 0.11), with a TFP shock ``Z``.
- ``hank_one_asset()``: the one-asset HANK model of the package's HANK notebook: households that choose hours and
  save in government bonds, sticky prices, a Taylor rule and a balanced budget; shocks to the Taylor rule's
  intercept ``rstar`` and to TFP ``Z``.
- ``hank_two_asset()``: the two-asset HANK model of the package's two-asset notebook (after Kaplan, Moll and
  Violante 2018): liquid bonds and illiquid equity and capital, sticky prices and wages, investment adjustment
  costs; shocks to ``rstar``, TFP ``Z`` and government spending ``G``.

``EXAMPLES`` names them with what each is; keyword arguments change the calibration (smaller grids, say:
``hank_one_asset(nA=100)``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

EXAMPLES: dict[str, str] = {
    "krusell_smith": "Krusell-Smith: households save in capital against income risk (sequence-jacobian's notebook)",
    "hank_one_asset": "One-asset HANK: hours, bonds, sticky prices and a Taylor rule (sequence-jacobian's notebook)",
    "hank_two_asset": "Two-asset HANK: liquid and illiquid assets, sticky prices and wages (sequence-jacobian's notebook)",
}


def _calibration(name: str, base: Mapping[str, Any], given: Mapping[str, Any]) -> dict[str, Any]:
    unknown = set(given) - set(base)
    if unknown:
        from pymetrix.errors import SpecificationError

        raise SpecificationError(f"{name}: no calibration value {', '.join(sorted(map(repr, unknown)))}; it has {', '.join(base)}")
    return {**base, **given}


def _shocks(name: str, defaults: dict[str, Any], given: Mapping[str, Any] | None) -> dict[str, Any]:
    from ..model import AR1

    if given is None:
        return defaults
    unknown = set(given) - set(defaults)
    if unknown:
        from pymetrix.errors import SpecificationError

        raise SpecificationError(f"{name}: no shock {', '.join(sorted(map(repr, unknown)))}; its shocks are {', '.join(defaults)}")
    return {k: v if isinstance(v, AR1) else AR1(*v) for k, v in given.items()}


def krusell_smith(rho: float = 0.8, sd: float = 0.01, horizon: int = 300, **calibration: Any) -> Any:
    """The Krusell-Smith model of sequence-jacobian's notebook as an ``HAModel``: households that save in capital
    against uninsurable income risk, a Cobb-Douglas firm, and the asset market clearing. The steady state finds the
    discount factor ``beta``, TFP ``Z`` and capital ``K`` for an interest rate of 1%, output 1 and a cleared market;
    the dynamics solve for the path of ``K``. ``rho`` and ``sd``: the TFP shock's AR(1) path (the notebook's 1%
    shock decaying at 0.8). Keyword arguments change the calibration (``nA=100`` for a smaller asset grid)."""
    from ..model import AR1, HAModel
    from . import _krusell_smith as ks

    return HAModel([ks.household_ext, ks.firm, ks.mkt_clearing], calibration=_calibration("krusell_smith", ks.CALIBRATION, calibration),
                   steady_state=ks.STEADY_STATE, equilibrium=ks.EQUILIBRIUM, shocks={"Z": AR1(rho=rho, sd=sd)},
                   horizon=horizon, name="Krusell-Smith")


def hank_one_asset(shocks: Mapping[str, Any] | None = None, horizon: int = 300, **calibration: Any) -> Any:
    """The one-asset HANK model of sequence-jacobian's HANK notebook, as an ``HAModel``.

    Households choose consumption and hours and save in government bonds (``households.one_asset_labor``); firms
    set prices with Rotemberg adjustment costs (a Phillips curve with slope ``kappa``); a Taylor rule sets the real
    rate; taxes pay the interest on a constant debt ``B``. The steady state finds the discount factor ``beta`` and
    the disutility of work ``vphi`` that clear the asset and labour markets, with ``w = Z / mu``; the dynamics solve
    for the paths of inflation ``pi``, the wage ``w`` and output ``Y``.

    ``shocks``: ``{"rstar": AR1(rho, sd), "Z": AR1(rho, sd)}`` (or ``(rho, sd)`` pairs). By default a monetary
    shock of -0.25 (a cut of 1% at an annual rate) decaying at 0.61, as the notebook's, and a 1% TFP shock decaying
    at 0.8. Keyword arguments change the calibration: the notebook's has 7 income states and 500 asset points
    (``nE``, ``nA``)."""
    from ..model import AR1, HAModel
    from . import _hank

    blocks, steady = _hank.one_asset_blocks()
    return HAModel(blocks, calibration=_calibration("hank_one_asset", _hank.ONE_ASSET_CALIBRATION, calibration),
                   steady_state=_hank.ONE_ASSET_STEADY_STATE, equilibrium=_hank.ONE_ASSET_EQUILIBRIUM,
                   shocks=_shocks("hank_one_asset", {"rstar": AR1(0.61, -0.0025), "Z": AR1(0.8, 0.01)}, shocks),
                   horizon=horizon, name="One-asset HANK", steady_blocks=steady)


def hank_two_asset(shocks: Mapping[str, Any] | None = None, horizon: int = 300, **calibration: Any) -> Any:
    """The two-asset HANK model of sequence-jacobian's two-asset notebook, as an ``HAModel``.

    Households hold liquid bonds and illiquid equity, which costs something to adjust (``households.two_asset``);
    firms invest with adjustment costs and set prices with a Phillips curve, a union sets wages with another; a
    Taylor rule sets the nominal rate; a labour tax pays for spending ``G`` and the interest on debt ``Bg``. The
    steady state finds the discount factor ``beta`` and the adjustment cost ``chi1`` for liquid wealth ``Bh`` and a
    cleared asset market (and the markup, capital share, TFP and wage, from ``partial_ss``); the dynamics solve for
    the paths of the real rate ``r``, the wage ``w`` and output ``Y``.

    ``shocks``: ``{"rstar": ..., "Z": ..., "G": ...}``. By default a monetary shock of -0.25 decaying at 0.6, as
    in the notebook's nonlinear transition, and 1% shocks to TFP and spending decaying at 0.8. Keyword arguments
    change the calibration: the notebook's grids have 3 income states, 50 liquid, 70 illiquid and 50 multiplier
    points (``nZ``, ``nB``, ``nA``, ``nK``); its Jacobians take some seconds."""
    from ..model import AR1, HAModel
    from . import _hank

    blocks, steady = _hank.two_asset_blocks()
    return HAModel(blocks, calibration=_calibration("hank_two_asset", _hank.TWO_ASSET_CALIBRATION, calibration),
                   steady_state=_hank.TWO_ASSET_STEADY_STATE, equilibrium=_hank.TWO_ASSET_EQUILIBRIUM,
                   shocks=_shocks("hank_two_asset", {"rstar": AR1(0.6, -0.0025), "Z": AR1(0.8, 0.01), "G": AR1(0.8, 0.01)}, shocks),
                   horizon=horizon, name="Two-asset HANK", steady_blocks=steady)


def example(name: str, **arguments: Any) -> Any:
    """An example model by name (``EXAMPLES``): ``example("hank_one_asset", nA=100)``."""
    from pymetrix.errors import SpecificationError

    makers = {"krusell_smith": krusell_smith, "hank_one_asset": hank_one_asset, "hank_two_asset": hank_two_asset}
    if name not in makers:
        raise SpecificationError(f"no example {name!r}; the examples are {', '.join(makers)}")
    return makers[name](**arguments)


def calibration(name: str) -> dict[str, Any]:
    """An example's calibration as the notebook gives it (a copy), by name."""
    from pymetrix.errors import SpecificationError

    if name == "krusell_smith":
        from ._krusell_smith import CALIBRATION
    elif name == "hank_one_asset":
        from ._hank import ONE_ASSET_CALIBRATION as CALIBRATION
    elif name == "hank_two_asset":
        from ._hank import TWO_ASSET_CALIBRATION as CALIBRATION
    else:
        raise SpecificationError(f"no example {name!r}; the examples are {', '.join(EXAMPLES)}")
    return dict(CALIBRATION)


__all__ = ["EXAMPLES", "calibration", "example", "hank_one_asset", "hank_two_asset", "krusell_smith"]
