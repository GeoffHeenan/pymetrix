"""Dialog for a solved model's impulse responses: Model > Analysis > Impulse responses."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar

from pymetrix.errors import SpecificationError
from pymetrix.extension import Command, Widget, command

if TYPE_CHECKING:
    from pymetrix.commands import Session


@command(menu="Model/Impulse responses of a solved model...", id="pymetrix:model_impulse_responses")  # in the menu:
# Model > Analysis > Impulse responses… (menus.py); its own label differs from the VAR dialog's, as help pages need
@dataclass(frozen=True)
class ModelImpulseResponses(Command):
    """Trace how a solved forward-looking model responds to one shock: the path of each variable after the shock, as
    deviations from the steady state, from the period of the shock (horizon 0) to the horizon chosen.

    Choose a rational-expectations solution (Model > Solution > Rational expectations, or a template's or an imported
    model's solve()), the shock and its size: one unit by default; give the shock's standard deviation for a
    one-standard-deviation shock, or a negative size for a shock the other way. The model is linear, so the responses
    scale with the size and change sign with it. A variable in logs responds in log points (times 100 for percent).

    The responses come from the decision rules alone: no data, no estimation, no bands. A stable solution's responses
    die out; a persistent shock (an autoregressive coefficient near one) makes them die out slowly, so lengthen the
    horizon to see them return to zero.

    Shocks are independent unless Shock correlations (Advanced) says otherwise, e.g. ey, ei = 0.4. Correlated shocks
    are orthogonalised as Dynare's stoch_simul does: by the Cholesky factor of their covariance, the shocks in the
    model's order (the order the Shock list shows), so a shock moves the later shocks it is correlated with and not
    the earlier ones; Other shocks' standard deviations then matter too (1 each unless given, e.g. ei=0.25). Sizes and
    correlations from takes them all from an estimated model instead (Model > Estimate model): its estimated standard
    deviations and correlations, a one-standard-deviation shock. Also trace adds more shocks to the same run, each
    traced as if alone, the orthogonalisation included.
    """

    maturity: ClassVar[str] = "beta"  # as the forward-looking models it serves (docs/features.md)
    topics: ClassVar[tuple[str, ...]] = ("forward-looking-models", "model-solution")
    example: ClassVar[str] = """
        from pymetrix import templates

        nk = templates.new_keynesian().solve()                   # a LinearSolution
        irf = nk.irf(12, shock_sd={"ei": 0.25}, shocks=["ei"])   # a 0.25 shock to ei, 12 periods ahead
        irf.to_frame()                                           # a column "variable <- ei" for each variable
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Graph", "a panel per variable: its response to the shock, horizon by horizon, from the period of the shock"),
        ("Selected horizons", "the responses at selected horizons, a column 'variable <- shock' for each variable"),
        ("All horizons", "every horizon from 0 (the period of the shock) to the horizon chosen"),
    )

    solution: Annotated[str, Widget("object", source="LinearSolution",
                                    help="a solved linear model: Model > Solution > Rational expectations, or solve()")]
    shock: Annotated[str, Widget("shock", depends_on="solution", help="the shock to trace, one of the model's shocks")]
    size: Annotated[float, Widget("number", min=-1e4, max=1e4, step=0.1,
                                  help="the shock's size: 1 for one unit, its standard deviation for a "
                                       "one-standard-deviation shock, negative for a shock the other way")] = 1.0
    periods: Annotated[int, Widget("number", min=1, max=400,
                                   help="periods after the shock to trace; long enough to see the responses die out")] = 20
    name: str = "irf"
    also: Annotated[str, Widget("shock", depends_on="solution", multiple=True, advanced=True, group="Shocks",
                                help="more shocks traced in the same run, after the one chosen, in the model's order")] = ""
    estimates: Annotated[str, Widget("object", source="FittedModel", advanced=True, group="Shock covariance",
                                     empty="none: the sizes and correlations given here",
                                     help="an estimated model whose shocks' standard deviations and correlations to use "
                                          "(Shock size then is the estimated standard deviation)")] = ""
    shock_sds: Annotated[str, Widget("text", advanced=True, group="Shock covariance", show_if=("estimates", ("",)),
                                     help="the other shocks' standard deviations, e.g. ei=0.25, epi=0.1; empty = 1 each "
                                          "(they matter only with correlations, or for Also trace)")] = ""
    correlations: Annotated[str, Widget("text", advanced=True, group="Shock covariance", show_if=("estimates", ("",)),
                                        help="correlations of pairs of shocks, e.g. ey, ei = 0.4; epi, ei = -0.2; empty = "
                                             "independent. Orthogonalised by Cholesky in the model's shock order")] = ""

    @classmethod
    def inactive_fields(cls, values: dict[str, Any], session: Session) -> set[str]:
        """Shock size is the estimated standard deviation when Sizes and correlations from names an estimated model."""
        return {"size"} if values.get("estimates") else set()

    def _sds(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for part in (p.strip() for p in self.shock_sds.split(",") if p.strip()):
            name, eq, value = (p.strip() for p in part.partition("="))
            if not eq or not name:
                raise SpecificationError(f"write each standard deviation as shock=value, e.g. ei=0.25; not {part!r}")
            out[name] = float(value)
        return out

    def _correlations(self) -> dict[tuple[str, str], float]:
        out: dict[tuple[str, str], float] = {}
        for part in (p.strip() for p in self.correlations.split(";") if p.strip()):
            pair, eq, value = (p.strip() for p in part.rpartition("="))
            names = [n.strip() for n in pair.split(",") if n.strip()]
            if not eq or len(names) != 2:
                raise SpecificationError(f"write each correlation as shock, shock = value, e.g. ey, ei = 0.4; not {part!r}")
            out[(names[0], names[1])] = float(value)
        return out

    def _shocks(self) -> list[str]:
        return list(dict.fromkeys([self.shock, *(s.strip() for s in self.also.split(",") if s.strip())]))

    def _covariance(self, session: Session | None) -> tuple[dict[str, float], dict[tuple[str, str], float]]:
        """(shock_sd, shock_corr) for the call: the estimated model's, or the size, Other shocks' standard deviations
        and Shock correlations ({(shock, shock): r}, as typed). Checked against the solution's shocks when the session
        has it (the API orthogonalises in the model's order, whatever the order of a pair)."""
        from pymetrix.extension import normalise_correlations as normalise

        if self.estimates:
            if session is None:
                raise SpecificationError("the shocks' sizes come from an estimated model: give the session")
            fit = session[self.estimates]
            sd = {str(k): float(v) for k, v in fit.shock_sd.items()}
            corr = {tuple(k) if not isinstance(k, str) else k: float(v)
                    for k, v in (getattr(fit, "shock_corr", None) or {}).items() if float(v) != 0}
        else:
            sd = {**self._sds(), self.shock: float(self.size)}
            corr = self._correlations()
        sol = session.objects.get(self.solution) if session is not None else None
        if corr and sol is not None:
            normalise(list(sol.shocks), corr)
        return sd, corr  # type: ignore[return-value]

    def validate(self, session: Session) -> list[str]:
        sol = session.objects.get(self.solution)
        if sol is None:
            return [f"no solution named {self.solution!r}"]
        if type(sol).__name__ != "LinearSolution":
            return [f"{self.solution} is a {type(sol).__name__}, not a solved linear model: solve it first "
                    "(Model > Solution > Rational expectations)"]
        if self.shock not in sol.shocks:
            return [f"{self.solution} has no shock {self.shock!r}; its shocks are {', '.join(sol.shocks)}"]
        unknown = [s for s in self._shocks() if s not in sol.shocks]
        if unknown:
            return [f"Also trace: {self.solution} has no shock {unknown[0]!r}; its shocks are {', '.join(sol.shocks)}"]
        if self.estimates:
            fit = session.objects.get(self.estimates)
            if fit is None or not hasattr(fit, "shock_sd"):
                return [f"no estimated model named {self.estimates!r}"]
            missing = [s for s in fit.shock_sd if s not in sol.shocks]
            if missing:
                return [(f"{self.estimates}'s shocks ({', '.join(fit.shock_sd)}) are not all shocks of {self.solution} "
                         f"({', '.join(sol.shocks)}): choose its solution")]
        elif not math.isfinite(self.size) or self.size == 0:
            return ["give the shock a size other than 0 (1 for one unit)"]
        try:
            sds = self._sds() if not self.estimates else {}
            unknown = [s for s in sds if s not in sol.shocks]
            if unknown:
                return [f"Other shocks' standard deviations: {self.solution} has no shock {unknown[0]!r}"]
            if any(not (math.isfinite(v) and v > 0) for v in sds.values()):
                return ["Other shocks' standard deviations are positive numbers"]
            self._covariance(session)
        except Exception as exc:  # noqa: BLE001 - a setting typed so it cannot be read, or not a valid covariance
            return [str(exc)]
        return []

    def to_call(self, session: Session | None = None) -> Any:
        from pymetrix.extension import make_call
        from pymetrix.extension import Ref

        sd, corr = self._covariance(session)
        options: dict[str, Any] = {"shock_sd": sd} | ({"shock_corr": corr} if corr else {})
        return make_call("pymetrix:linear_solution.irf", Ref(self.solution), output=self.name, recorded_by=self.command_id,
                         periods=self.periods, **options, shocks=self._shocks())

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        if self.estimates:  # without the session: the estimated model's own sizes and correlations, by name
            shocks = self._shocks()
            return (f"{self.name} = {self.solution}.irf(periods={self.periods}, shock_sd={self.estimates}.shock_sd, "
                    f"shock_corr={self.estimates}.shock_corr or None, shocks={shocks!r})")
        return self.to_call().to_code()
