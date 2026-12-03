"""``HASteadyState``: the calibration solved, as a table of the aggregates with the unknowns found and the targets
met; the household blocks' policies and distribution beside it."""

from __future__ import annotations

from typing import Any

import numpy as np

from pymetrix.errors import SpecificationError
from pymetrix.output import Table

from . import _provenance
from .blocks import het_blocks


class HASteadyState:
    """The steady state: ``ss["K"]``, ``ss.values`` (every aggregate), ``ss.table()``; ``ss.internals("household")``
    and ``ss.distribution()`` for a het block's policies and distribution; ``ss.checks()`` for the distribution's
    mass and the aggregates against it. ``ss.raw`` is sequence-jacobian's own ``SteadyStateDict``. ``provenance``:
    the model, its grids, every option passed to the library and the solve (evaluations, the targets' residuals)."""

    provenance: Any = None  # a pymetrix ``Provenance``, set when solved

    def __init__(self, model: Any, raw: Any, calls: dict[str, Any], evaluations: int, seconds: float,
                 caught: tuple[str, ...], printed: tuple[str, ...]) -> None:
        self.model, self.raw, self.evaluations, self.seconds = model, raw, int(evaluations), float(seconds)
        self.values: dict[str, float] = {}
        for k in raw.toplevel:
            try:
                self.values[str(k)] = float(raw[k])
            except (TypeError, ValueError):
                continue
        self.unknowns = {k: self.values[k] for k in model.ss_unknowns}
        self.residuals = {}
        for t, v in model.ss_targets.items():
            goal = self.values[v] if isinstance(v, str) else float(v)
            self.residuals[t] = self.values[t] - goal
        self.max_residual = max((abs(r) for r in self.residuals.values()), default=0.0)
        solver = model.options.steady_solver(model.ss_unknowns)
        self.provenance = _provenance.make(
            model, "steady state", calls, caught, printed, steady=self,
            resolved={"solver": solver, "evaluations": self.evaluations, "seconds": round(self.seconds, 3),
                      "unknowns": dict(self.unknowns), "target_residuals": dict(self.residuals)})

    def __getitem__(self, name: str) -> float:
        if name not in self.values:
            raise KeyError(f"no aggregate {name!r} in the steady state; it has {', '.join(self.values)}")
        return self.values[name]

    def __repr__(self) -> str:
        found = ", ".join(f"{k}={v:.6g}" for k, v in self.unknowns.items())
        return f"<HASteadyState of {self.model.name!r}: {found}; largest target residual {self.max_residual:.1e}>"

    def table(self) -> Table:
        """Every aggregate: its value, and whether it was calibrated, solved for (an unknown), a target (with the
        value asked for and the residual) or computed by a block."""
        targets = self.model.ss_targets
        rows, index = [], []
        for k, v in self.values.items():
            if k in self.model.ss_unknowns:
                role, goal, resid = "unknown (solved)", "", ""
            elif k in targets:
                goal = targets[k] if isinstance(targets[k], str) else float(targets[k])
                role, resid = "target", self.residuals[k]
            elif k in self.model.calibration:
                role, goal, resid = "calibrated", "", ""
            else:
                role, goal, resid = "computed", "", ""
            index.append(k)
            rows.append([v, role, goal, resid])
        notes = [f"Solved by {self.provenance.resolved['solver']} in {self.evaluations} evaluations of the model; "
                 f"largest target residual {self.max_residual:.1e}",
                 f"Backend: {self.provenance.method['backend']} (Auclert, Bardóczy, Rognlie and Straub 2021)"]
        return Table(["value", "role", "target", "residual"], rows, index=index, title=f"Steady state: {self.model.name}",
                     notes=notes, index_name="aggregate")

    def to_frame(self, view: str | None = None) -> Any:
        """The steady state's table as a DataFrame, or one of its views by name (``to_frame("Distribution")``)."""
        if view is None:
            return self.table().to_frame()
        from pymetrix.extension import views_frame

        return views_frame(self, view)

    def _het(self, block: str | None) -> str:
        names = [str(b.name) for b in het_blocks(self.model.blocks)]
        if not names:
            raise SpecificationError("the model has no het block")
        if block is None:
            return names[0]
        if block not in names:
            raise SpecificationError(f"no het block {block!r}; the model's are {', '.join(names)}")
        return block

    def internals(self, block: str | None = None) -> dict[str, np.ndarray]:
        """A het block's internals: its grids, Markov matrix, policies (``a``, ``c``), backward variable and the
        distribution (``D``; ``Dbeg`` before the period's income shock), as arrays (income states by asset points)."""
        name = self._het(block)
        return {str(k): np.asarray(v) for k, v in self.raw.internals[name].items()}

    def distribution(self, block: str | None = None) -> np.ndarray:
        """The stationary distribution of a het block (``D``): the mass at each income state and asset point."""
        return self.internals(block)["D"]

    def summary(self) -> Table:
        """The steady state's table (``table()``): what every result answers."""
        return self.table()

    def wealth(self, block: str | None = None, by: str = "wealth") -> np.ndarray:
        """Each state's wealth (the sum of its assets), one asset's holding (``by="b"``) or its income state
        (``by="income"``), as an array the shape of the distribution."""
        from .distribution import state_values

        name = self._het(block)
        return state_values(self.model.household(name), self.internals(name), by)

    def distribution_summary(self, block: str | None = None, by: str = "wealth") -> Table:
        """The distribution of wealth (or of one asset, ``by="b"``): its mean and median, the Gini coefficient, the
        shares of the bottom 50%, top 10% and top 1%, and the mass at the lowest point of each asset's grid (the
        borrowing limit; for the liquid asset, the hand-to-mouth). From the distribution ``D`` alone."""
        from .distribution import gini, top_shares

        name = self._het(block)
        inner = self.internals(name)
        D = inner["D"]
        values = self.wealth(name, by)
        order = np.argsort(values.ravel(), kind="stable")
        cum = np.cumsum(D.ravel()[order])
        median = float(values.ravel()[order][np.searchsorted(cum, 0.5 * cum[-1])])
        rows = [["mean", float(np.vdot(D, values))], ["median", median], ["Gini coefficient", gini(values, D)]]
        rows += [[f"share of the {k}", v] for k, v in top_shares(values, D).items()]
        block_obj = self.model.household(name)
        for k, p in enumerate(str(q) for q in block_obj.policy):
            index = [slice(None)] * D.ndim
            index[1 + k] = 0
            rows.append([f"mass at the lowest {p} ({float(inner[f'{p}_grid'][0]):g})", float(D[tuple(index)].sum())])
        what = "wealth" if by == "wealth" else by
        return Table(["value"], [[r[1]] for r in rows], index=[r[0] for r in rows],
                     title=f"Distribution of {what}: {self.model.name}", index_name="statistic",
                     notes=[f"Het block {name!r}: {D.size} states (income states by asset points); from the stationary "
                            "distribution D (Young's method)", "Shares from percentile groups, the state at each cut split"])

    def lorenz(self, block: str | None = None, by: str = "wealth") -> Any:
        """The Lorenz curve of wealth (or one asset): a DataFrame of the share of households and the share of
        wealth they hold, households ordered by wealth."""
        import pandas as pd

        from .distribution import lorenz

        name = self._het(block)
        F, L = lorenz(self.wealth(name, by), self.internals(name)["D"])
        return pd.DataFrame({"households": F, "wealth": L})

    def plot(self, block: str | None = None) -> Any:
        """The distribution: the share of households with wealth up to each level (overall and by income state),
        and the Lorenz curve with the line of equality."""
        import pandas as pd

        from pymetrix.figures import Figure, Line, Panel

        name = self._het(block)
        D, values = self.internals(name)["D"], self.wealth(name)
        lines = []
        for label, mass, vals in [("all", D.ravel(), values.ravel())] + [
                (f"income state {k + 1}", D[k].ravel() / D[k].sum(), values[k].ravel()) for k in range(D.shape[0])]:
            order = np.argsort(vals, kind="stable")
            cdf = pd.Series(np.cumsum(mass[order]) / mass.sum(), index=pd.Index(vals[order], name="wealth"))
            cdf = cdf.groupby(level=0, sort=False).last()  # one point per wealth level (grid points can repeat), so the data exports
            lines.append(Line(cdf, label,
                              width=2.4 if label == "all" else 1.2, step=True))
        curve = self.lorenz(name)
        lorenz = pd.Series(curve["wealth"].to_numpy(), index=pd.Index(curve["households"].to_numpy(), name="households"))
        lorenz = lorenz.groupby(level=0, sort=False).last()  # points with no households repeat the share: keep one
        lorenz_panel = Panel((Line(lorenz, "Lorenz curve"),
                              Line(pd.Series([0.0, 1.0], index=pd.Index([0.0, 1.0], name="households")), "equality", style="--",
                                   color="#888888")),
                             title="Lorenz curve of wealth", xlabel="share of households", ylabel="share of wealth")
        return Figure((Panel(tuple(lines), title="Households with wealth up to each level", xlabel="wealth",
                             ylabel="share of households"), lorenz_panel), title=f"Steady-state distribution: {self.model.name}")

    def policy_plot(self, policy: str = "c", block: str | None = None) -> Any:
        """A policy (consumption ``c`` by default) against the first asset, a line per income state (with two
        assets, at the lowest point of the other's grid)."""
        import pandas as pd

        from pymetrix.figures import Figure, Line, Panel

        name = self._het(block)
        inner = self.internals(name)
        if policy not in inner:
            raise SpecificationError(f"no policy {policy!r} in the het block {name!r}; it has {', '.join(k for k in inner if np.ndim(inner[k]) >= 2)}")
        first = str(self.model.household(name).policy[0])
        grid = np.asarray(inner[f"{first}_grid"], dtype=float)
        values = np.asarray(inner[policy])
        layers = []
        for k in range(values.shape[0]):
            v = values[k] if values.ndim == 2 else values[k][(slice(None),) + (0,) * (values.ndim - 2)]
            layers.append(Line(pd.Series(v, index=pd.Index(grid, name=first)), f"income state {k + 1}"))
        note = "" if values.ndim == 2 else ", at the lowest point of the other assets' grids"
        return Figure((Panel(tuple(layers), title=f"{policy} against {first}{note}", xlabel=first, ylabel=policy),),
                      title=f"Policy {policy}: {self.model.name}")

    def checks(self) -> Table:
        """For each het block: the distribution's total mass less 1 and its smallest entry; each aggregate output
        less the distribution's sum of its policy (``A`` against the sum of ``D * a``); and each target's residual."""
        rows, index = [], []
        for b in het_blocks(self.model.blocks):
            inner = self.internals(str(b.name))
            D = inner["D"]
            index += [f"{b.name}: mass less 1", f"{b.name}: smallest mass"]
            rows += [[float(D.sum() - 1.0)], [float(D.min())]]
            for out in b.outputs:
                policy = str(out).lower()
                if policy in inner and str(out) in self.values:
                    index.append(f"{b.name}: {out} less sum of D * {policy}")
                    rows.append([float(self.values[str(out)] - np.vdot(D, inner[policy]))])
        for t, r in self.residuals.items():
            index.append(f"target {t}: residual")
            rows.append([float(r)])
        return Table(["value"], rows, index=index, title="Steady-state checks", index_name="check")
