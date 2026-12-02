"""Decompositions of an aggregate response: by channel (the inputs of the household block) and by the distribution
(groups of households by wealth or income), at first order.

**By channel** (Kaplan, Moll and Violante 2018). Households' consumption depends on the paths of the prices and
transfers they face: the interest rate, the wage, dividends, taxes. At first order its response to a shock is the
sum, over these inputs, of the household block's Jacobian times the input's general-equilibrium path:

    dC = sum_i J[C, i] @ di,    di = G[i, shock] @ dz

The *direct effect* of a monetary shock is the part through the interest rates the household faces, holding
everything else at the steady state; the *indirect effects* are the parts through labour income and transfers, which
move only because the economy does. The parts add up to the general-equilibrium response: G is computed from the same
Jacobians, so the sum equals it to rounding.

**By the distribution.** A group of households (a decile of the steady-state wealth distribution, an income state) is
a fixed set of states; its consumption is ``sum(D * c * w_g)``, with weights ``w_g`` that sum to one at each state.
The household block is given an output per group (a hetoutput ``c * w_g``), whose Jacobians come from the same
fake-news algorithm, so the groups' responses add up to the aggregate one. Each group's response is shown as its
contribution to the aggregate and as a percentage of its own steady-state consumption.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from pymetrix.errors import SpecificationError
from pymetrix.output import Table

from . import _provenance

__all__ = ["HADecomposition"]


@dataclass(eq=False, repr=False)
class HADecomposition:
    """An aggregate response split into parts that add up to it: by channel (``kind="channel"``: the household
    block's inputs) or by group of households (``kind="group"``).

    - ``parts``: a DataFrame, a row per horizon (0 is the shock's period) and a column per part, as deviations from
      the steady state;
    - ``total``: the general-equilibrium response the parts add up to (``G`` times the shock's path);
    - ``direct``: for channels, the parts that make the direct effect (the interest rates);
    - ``steady``: for groups, each group's steady-state value of the output (its consumption) and ``mass``, its
      share of households.
    """

    output: str
    shock: str
    kind: str
    parts: pd.DataFrame
    total: pd.Series
    model_name: str = ""
    direct: tuple[str, ...] = ()
    steady: pd.Series | None = None
    mass: pd.Series | None = None
    provenance: Any = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    def __repr__(self) -> str:
        what = "channel" if self.kind == "channel" else "group"
        return (f"<HADecomposition of {self.output} after {self.shock} by {what}: {len(self.parts.columns)} parts, "
                f"{len(self.parts)} periods; largest residual {self.max_residual:.1e}>")

    @property
    def title(self) -> str:
        how = "by channel" if self.kind == "channel" else "by group of households"
        return f"{self.output} after a shock to {self.shock}, {how}"

    @property
    def residual(self) -> pd.Series:
        """The total less the sum of the parts (zero to rounding)."""
        return self.total - self.parts.sum(axis=1)

    @property
    def max_residual(self) -> float:
        return float(np.max(np.abs(self.residual.to_numpy()))) if len(self.total) else 0.0

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The parts and the total, a row per horizon (``view="relative"``: each group's response as a percentage of
        its own steady state; any other view by name, as the app's tabs show it)."""
        if view is not None and view.lower() == "relative":
            return self.relative()
        if view is not None:
            from pymetrix.extension import views_frame

            return views_frame(self, view)
        frame = self.parts.copy()
        frame["total"] = self.total
        return frame

    def table(self) -> Table:
        """The parts and the total at each horizon, as deviations from the steady state."""
        frame = self.to_frame()
        frame.index = [str(h) for h in frame.index]
        return Table.from_frame(frame, title=self.title, notes=list(self.notes) + [
            f"Deviations from the steady state; horizon 0 is the shock's period. Largest residual (total less the parts): "
            f"{self.max_residual:.1e}"])

    def summary(self) -> Table:
        """Each part's response on impact, at its largest and summed over the horizons shown, and its share of the
        total's sum; for channels, the direct effect and the indirect effects together too."""
        cumulative_total = float(self.total.sum())
        rows, index = [], []

        def row(name: str, path: pd.Series) -> None:
            peak = int(np.argmax(np.abs(path.to_numpy()))) if len(path) else 0
            share = float(path.sum()) / cumulative_total if cumulative_total else float("nan")
            index.append(name)
            rows.append([float(path.iloc[0]), float(path.iloc[peak]), peak, float(path.sum()), share])

        for c in self.parts.columns:
            row(str(c), self.parts[c])
        if self.kind == "channel" and self.direct:
            direct = [c for c in self.parts.columns if c in self.direct]
            indirect = [c for c in self.parts.columns if c not in self.direct]
            row(f"direct effect ({', '.join(direct)})", self.parts[direct].sum(axis=1))
            row(f"indirect effects ({', '.join(indirect)})", self.parts[indirect].sum(axis=1))
        row("total", self.total)
        columns = ["on impact", "largest", "at horizon", "sum", "share of the total's sum"]
        if self.kind == "group" and self.steady is not None:
            rel = self.relative()
            for i, name in enumerate(index):
                if name in rel.columns:
                    rows[i] += [float(rel[name].iloc[0]), float(self.mass[name]) if self.mass is not None else float("nan")]
                else:
                    rows[i] += [float("nan"), float("nan")]
            columns += ["on impact, % of own steady state", "share of households"]
        return Table(columns, rows, index=index, title=f"Summary: {self.title}", index_name="part",
                     notes=list(self.notes) + [f"Sums over horizons 0 to {len(self.total) - 1}"])

    def relative(self) -> pd.DataFrame:
        """Each group's response as a percentage of its own steady-state value (groups only)."""
        if self.steady is None:
            raise SpecificationError("relative responses are for groups of households: decompose by group "
                                     "(HALinear.distribution_response)")
        return 100 * self.parts.divide(self.steady, axis=1)

    def plot(self) -> Any:
        """The parts as stacked bars, the total as a line (as shock decompositions are drawn)."""
        from pymetrix.figures import Figure, Panel, contribution_layers

        parts = self.parts.copy()
        parts.index = pd.RangeIndex(len(parts), name="horizon")
        total = pd.Series(self.total.to_numpy(), index=parts.index)
        return Figure((Panel(contribution_layers(parts, total), title=self.output, xlabel="horizon",
                             ylabel="deviation from the steady state"),), title=self.title)

    def relative_plot(self) -> Any:
        """Each group's response as a percentage of its own steady state: on impact, by group (bars), and over
        time (lines)."""
        from pymetrix.figures import Bars, Figure, Line, Panel, Rule

        rel = self.relative()
        rel.index = pd.RangeIndex(len(rel), name="horizon")
        impact = pd.Series(rel.iloc[0].to_numpy(), index=pd.Index([str(c) for c in rel.columns], name="group"))
        return Figure((Panel((Bars(impact, "on impact"), Rule(0.0)), title="On impact", ylabel="% of own steady state"),
                       Panel(tuple(Line(rel[c], str(c)) for c in rel.columns), title="Over time", xlabel="horizon",
                             ylabel="% of own steady state", legend=len(rel.columns) <= 10)),
                      title=f"{self.output} by group after a shock to {self.shock}", columns=2)


# building them ------------------------------------------------------------------------------------------------------

def _input_paths(lin: Any, block: Any, shock: str, dz: np.ndarray) -> dict[str, np.ndarray]:
    """The general-equilibrium paths of the inputs of ``block`` that move: ``G[i, shock] @ dz``, or the shock's own
    path."""
    paths = {}
    for i in (str(x) for x in block.inputs):
        if i == shock:
            paths[i] = dz
        elif (i, shock) in lin.jacobians.matrices:
            paths[i] = lin.jacobians[i, shock] @ dz
    return {k: v for k, v in paths.items() if np.any(v != 0)}


def _shock_path(lin: Any, shock: str | None, path: Sequence[float] | None) -> tuple[str, np.ndarray, str]:
    shocks = list(lin.jacobians.inputs)
    name = shocks[0] if shock is None else shock
    if name not in shocks:
        raise SpecificationError(f"no shock {name!r}; G was computed for {', '.join(shocks)}")
    if path is None:
        if name not in lin.model.shocks:
            raise SpecificationError(f"give the path of {name!r}: it has no AR(1) in the model's shocks")
        process = lin.model.shocks[name]
        return name, process.path(lin.T), f"AR(1) rho={process.rho:g}, sd={process.sd:g}"
    return name, lin.model.shock_paths({name: path}, lin.T)[name], "a path given"


def _periods(lin: Any, periods: int) -> int:
    if int(periods) != periods or not 0 <= periods < lin.T:
        raise SpecificationError(f"periods is the last horizon, a whole number from 0 to T-1 = {lin.T - 1}, not {periods!r}")
    return int(periods)


def by_channel(lin: Any, output: str = "C", shock: str | None = None, periods: int = 40, block: str | None = None,
               path: Sequence[float] | None = None, direct: Sequence[str] | None = None) -> HADecomposition:
    from pymetrix._capture import capture
    from pymetrix.threads import blas_threads

    from ._library import quiet

    periods = _periods(lin, periods)
    hh = lin.model.household(block)
    if output not in {str(o) for o in hh.outputs}:
        raise SpecificationError(f"{output!r} is not an output of the household block {hh.name!r}; its outputs are "
                                 f"{', '.join(map(str, hh.outputs))}")
    if (output, lin.jacobians.inputs[0]) not in lin.jacobians.matrices:
        raise SpecificationError(f"G has no response of {output!r}: linearize with outputs=None")
    name, dz, described = _shock_path(lin, shock, path)
    inputs = _input_paths(lin, hh, name, dz)
    if not inputs:
        raise SpecificationError(f"none of the household block's inputs moves after a shock to {name!r}")
    opts = lin.model._het_options("jacobian").get(str(hh.name), {})
    with capture() as caught, quiet() as printed, blas_threads():
        J = hh.jacobian(lin.steady.raw, inputs=list(inputs), outputs=[output], T=lin.T, **opts)
    index = pd.RangeIndex(periods + 1, name="horizon")
    parts = pd.DataFrame({i: (np.asarray(J[output][i], dtype=float) @ p)[: periods + 1] for i, p in inputs.items()},
                         index=index)
    total = pd.Series((lin.jacobians[output, name] @ dz)[: periods + 1], index=index, name="total")
    rates = {"r", "ra", "rb", "i"}
    chosen = tuple(direct) if direct is not None else tuple(i for i in parts.columns if i in rates)
    unknown = [d for d in chosen if d not in parts.columns]
    if unknown:
        raise SpecificationError(f"direct: {', '.join(map(repr, unknown))} is not a channel; the channels are {', '.join(parts.columns)}")
    calls = {"jacobian": {"block": str(hh.name), "inputs": list(inputs), "outputs": [output], "T": lin.T, **opts}}
    prov = _provenance.make(lin.model, "decomposition by channel", calls, tuple(caught), tuple(printed), steady=lin.steady,
                            resolved={"T": lin.T, "shock": name, "shock_path": described, "channels": list(inputs),
                                      "direct": list(chosen), "max_residual": float(np.max(np.abs(total - parts.sum(axis=1))))})
    notes = (f"{output} = sum over the household block's inputs of J[{output}, input] @ the input's general-equilibrium "
             f"path (Kaplan, Moll and Violante 2018); shock {name}: {described}",)
    return HADecomposition(output, name, "channel", parts, total, lin.model.name, chosen, provenance=prov, notes=notes)


def _group_block(hh: Any, policy: str, W: np.ndarray) -> tuple[Any, list[str]]:
    """``hh`` with an output per group: hetoutput ``policy_g{k} = policy * W[k]``, aggregated to ``POLICY_G{k}``."""
    from .blocks import blocks_from_source

    names = [f"{policy}_pmxg{k + 1}" for k in range(W.shape[0])]
    body = "".join(f"    {n} = {policy} * _pymetrix_group_weights[{k}]\n" for k, n in enumerate(names))
    text = f"def pymetrix_groups({policy}):\n{body}    return {', '.join(names)}\n"
    fn = blocks_from_source(text, "groups", names={"_pymetrix_group_weights": W})["pymetrix_groups"]
    return hh.add_hetoutputs([fn]), [n.upper() for n in names]


def by_group(lin: Any, policy: str = "c", shock: str | None = None, by: str = "wealth", groups: int = 10,
             periods: int = 40, block: str | None = None, path: Sequence[float] | None = None) -> HADecomposition:
    from pymetrix._capture import capture
    from pymetrix.threads import blas_threads

    from ._library import quiet
    from .distribution import group_weights

    periods = _periods(lin, periods)
    hh = lin.model.household(block)
    inner = lin.steady.internals(str(hh.name))
    if policy not in inner or np.shape(inner[policy]) != np.shape(inner["D"]):
        raise SpecificationError(f"no policy {policy!r} in the household block {hh.name!r}")
    output = policy.upper()
    W, labels = group_weights(hh, inner, by, groups)
    name, dz, described = _shock_path(lin, shock, path)
    inputs = _input_paths(lin, hh, name, dz)
    if not inputs:
        raise SpecificationError(f"none of the household block's inputs moves after a shock to {name!r}")
    grouped, outs = _group_block(hh, policy, W)
    opts = lin.model._het_options("jacobian").get(str(hh.name), {})
    # the steady state with the groups' values: each state's policy times its weights, and their sums under D
    from sequence_jacobian import SteadyStateDict

    raw = lin.steady.raw
    extra = {o.lower(): inner[policy] * W[k] for k, o in enumerate(outs)}
    internals = {**{k: dict(v) for k, v in raw.internals.items()}, str(hh.name): {**raw.internals[str(hh.name)], **extra}}
    with_groups = SteadyStateDict({**raw.toplevel, **{o: float(np.vdot(inner["D"], extra[o.lower()])) for o in outs}}, internals)
    with capture() as caught, quiet() as printed, blas_threads():
        J = grouped.jacobian(with_groups, inputs=list(inputs), outputs=outs, T=lin.T, **opts)
    index = pd.RangeIndex(periods + 1, name="horizon")
    parts = pd.DataFrame({label: sum(np.asarray(J[o][i], dtype=float) @ p for i, p in inputs.items())[: periods + 1]
                          for label, o in zip(labels, outs)}, index=index)
    D, values = inner["D"], inner[policy]
    steady = pd.Series([float(np.vdot(D, values * W[k])) for k in range(len(labels))], index=labels)
    mass = pd.Series([float(np.vdot(D, W[k])) for k in range(len(labels))], index=labels)
    if (output, name) in lin.jacobians.matrices:
        total = pd.Series((lin.jacobians[output, name] @ dz)[: periods + 1], index=index, name="total")
        source = f"G[{output}, {name}] @ the shock's path"
    else:
        with capture(), quiet(), blas_threads():
            Jc = hh.jacobian(lin.steady.raw, inputs=list(inputs), outputs=[output], T=lin.T, **opts)
        total = pd.Series(sum(np.asarray(Jc[output][i], dtype=float) @ p for i, p in inputs.items())[: periods + 1],
                          index=index, name="total")
        source = f"the household block's J[{output}, input] @ each input's path"
    calls = {"jacobian": {"block": str(hh.name), "with": f"a hetoutput per group ({policy} times the group's weights)",
                          "inputs": list(inputs), "outputs": outs, "T": lin.T, **opts}}
    prov = _provenance.make(lin.model, "decomposition by group of households", calls, tuple(caught), tuple(printed),
                            steady=lin.steady,
                            resolved={"T": lin.T, "shock": name, "shock_path": described, "by": by, "groups": labels,
                                      "channels": list(inputs), "total": source,
                                      "max_residual": float(np.max(np.abs(total - parts.sum(axis=1))))})
    how = ("income states" if by == "income" else
           f"{len(labels)} quantile groups of the steady-state {'wealth' if by == 'wealth' else by} distribution "
           "(the state at each cut split between groups)")
    notes = (f"Groups: {how}; each is a fixed set of states, followed along the path. Shock {name}: {described}",
             f"The total is {source}")
    return HADecomposition(output, name, "group", parts, total, lin.model.name, steady=steady, mass=mass, provenance=prov,
                           notes=notes)
