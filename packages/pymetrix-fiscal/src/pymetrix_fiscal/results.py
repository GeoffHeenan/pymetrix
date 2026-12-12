"""The DSA's results: ``DebtPath`` (a projected or historical path with its decompositions, gross financing needs and
debt-stabilising balance) and ``StressTestResult`` (the baseline and each stress test's path)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from .engine import GFN, STYLES

LABEL = "PyMetrix's deterministic DSA"


def _label(style: str) -> dict[str, str]:
    return dict(STYLES[style])


@dataclass(frozen=True, eq=False)
class DebtPath:
    """A path of the debt ratio and its drivers, by year, in per cent of GDP: a projection (``kind="projection"``,
    from ``DSA.project`` or a stress test) or the identity applied to history (``kind="history"``, from
    ``DSA.decompose``).

    ``frame`` holds, by year: debt, its change, the drivers used (growth, inflation, the effective interest rate,
    depreciation, the foreign-currency share, the primary balance, other flows), gross financing needs and the
    debt-stabilising primary balance (both definitions). ``decompositions`` holds each year's change in debt split
    two ways, ``"srdsf"`` and ``"mac2013"`` (``engine.contributions``): each row adds up to the change exactly, the
    residual included. ``financing`` holds the parts of gross financing needs. ``history`` is the profile's debt
    ratio before the projection, for the charts."""

    name: str
    kind: str
    frame: pd.DataFrame
    decompositions: dict[str, pd.DataFrame]
    financing: pd.DataFrame
    style: str = "srdsf"
    initial: tuple[str, float] = ("", float("nan"))  # (year, debt) before the first year
    history: pd.Series | None = None
    assumptions: pd.DataFrame | None = None  # the inputs as used, by year (the layout's units)
    notes: tuple[str, ...] = ()
    provenance: Any = field(default=None, repr=False)

    stage: ClassVar[str] = "forecast"
    next_steps: ClassVar[tuple[tuple[str, str, str, str], ...]] = (
        ("Stress tests…", "DebtStressTests", "profile", "forecast"),)

    # the numbers -----------------------------------------------------------------------------------------------------

    @property
    def debt(self) -> pd.Series:
        return self.frame["debt"]

    @property
    def contributions(self) -> pd.DataFrame:
        """The decomposition in this path's ``style``."""
        return self.decompositions[self.style]

    def decomposition(self, style: str | None = None) -> pd.DataFrame:
        """Each year's change in debt by component, in ``style`` (``"srdsf"`` or ``"mac2013"``; this path's by
        default), with the change itself as the last column."""
        parts = self.decompositions[style or self.style].copy()
        parts["change"] = self.frame["change"]
        return parts

    @property
    def gfn(self) -> pd.Series:
        """Gross financing needs, per cent of GDP."""
        return self.frame["gfn"]

    @property
    def stabilising_balance(self) -> pd.Series:
        """The primary balance that would hold debt at the previous year's ratio, each year (DDT Appendix IV.A)."""
        return self.frame["stabilising_balance"]

    def largest_residual(self) -> float:
        return float(self.decompositions[self.style]["residual"].abs().max())

    # views -------------------------------------------------------------------------------------------------------------

    def summary(self) -> Any:
        from pymetrix.output import Table

        f = self.frame
        first, last = f.index[0], f.index[-1]
        cum = self.contributions.sum()
        rows = [["years", f"{first} to {last}"], ["debt before", f"{self.initial[1]:.1f} % of GDP ({self.initial[0]})"],
                ["debt, last year", f"{f['debt'].iloc[-1]:.1f} % of GDP"],
                ["change", f"{f['debt'].iloc[-1] - self.initial[1]:+.1f} points"],
                ["peak debt", f"{f['debt'].max():.1f} % of GDP ({f['debt'].idxmax()})"],
                ["gross financing needs, average", f"{f['gfn'].mean():.1f} % of GDP"],
                ["debt-stabilising primary balance, last year", f"{f['stabilising_balance'].iloc[-1]:.2f} % of GDP"],
                ["primary balance, last year", f"{f['primary_balance'].iloc[-1]:.2f} % of GDP"]]
        labels = _label(self.style)
        rows += [[f"cumulative: {labels[k][:1].lower() + labels[k][1:]}", f"{v:+.2f} points"] for k, v in cum.items()
                 if k != "residual" or self.kind == "history" or abs(v) > 1e-9]
        notes = [f"{LABEL} ({'the identity on history' if self.kind == 'history' else 'projection'}; "
                 f"decomposition: {'SRDSF guidance note, Box 3' if self.style == 'srdsf' else '2013 MAC DSA guidance note, Figure 2'})."]
        notes += list(self.notes)
        return Table(["value"], [[r[1]] for r in rows], index=[r[0] for r in rows], index_name="",
                     title=f"Debt path: {self.name}", notes=notes)

    def table(self) -> Any:
        """The path by year: debt, its change, gross financing needs, the balances and the drivers."""
        from pymetrix.extension import frame_table

        cols = ["debt", "change", "gfn", "primary_balance", "stabilising_balance", "growth", "inflation", "interest",
                "depreciation", "fx_share", "other_flows"]
        frame = self.frame[[c for c in cols if c in self.frame.columns]]
        return frame_table(frame, f"{self.name}: per cent of GDP; rates in per cent")

    def decomposition_table(self, style: str | None = None) -> Any:
        from pymetrix.extension import frame_table

        style = style or self.style
        parts = self.decomposition(style)
        labels = {**_label(style), "change": "Change in debt"}
        parts.columns = [labels[c] for c in parts.columns]
        total = parts.sum().to_frame().T
        total.index = ["cumulative"]
        parts.index = [str(i) for i in parts.index]
        title = ("Contributions to the change in debt, points of GDP (SRDSF guidance note, Box 3)" if style == "srdsf"
                 else "Contributions to the change in debt, points of GDP (2013 MAC DSA guidance note, Figure 2)")
        return frame_table(pd.concat([parts, total]), title)

    def financing_table(self) -> Any:
        from pymetrix.extension import frame_table

        parts = self.financing.copy()
        parts.columns = [dict(GFN)[c] for c in parts.columns]
        parts["Gross financing needs"] = self.frame["gfn"]
        return frame_table(parts, "Gross financing needs, per cent of GDP")

    def plot(self) -> Any:
        """The debt ratio, history and projection, with the primary balance against the debt-stabilising balance."""
        from pymetrix.figures import Figure, Line, Panel, Rule

        debt = self.frame["debt"]
        layers: list[Any] = []
        if self.history is not None and len(self.history):
            layers.append(Line(self.history, "history", style="-"))
        layers.append(Line(debt, self.name if self.kind == "projection" else "debt", style="--" if self.kind == "projection" else "-"))
        balance = (Line(self.frame["primary_balance"], "primary balance"),
                   Line(self.frame["stabilising_balance"], "debt-stabilising primary balance", style="--"), Rule(0.0))
        return Figure((Panel(tuple(layers), title="Public debt", ylabel="% of GDP"),
                       Panel(balance, title="Primary balance", ylabel="% of GDP")), columns=2, width=10.0,
                      title=f"Debt path: {self.name}", footnote=f"{LABEL}.")

    def plot_decomposition(self, style: str | None = None) -> Any:
        """The contributions as stacked bars, with the change in debt as a line. Components that are zero in every
        year (the exchange rate, with no foreign-currency debt) are left out, so the legend and colours are for those
        that move the debt."""
        from pymetrix.figures import contributions_figure

        style = style or self.style
        labels = _label(style)
        parts = self.decompositions[style]
        if self.kind == "projection":
            parts = parts.drop(columns=["residual"])
        parts = parts.loc[:, parts.abs().max() > 1e-12].rename(columns=labels)
        return contributions_figure(parts, self.frame["change"], title="Contributions to the change in debt",
                                    total_label="change in debt", ylabel="points of GDP")

    def plot_financing(self) -> Any:
        from pymetrix.figures import contributions_figure

        return contributions_figure(self.financing.rename(columns=dict(GFN)), self.frame["gfn"],
                                    title="Gross financing needs", total_label="gross financing needs", ylabel="% of GDP")

    def residual_table(self) -> Any:
        """The identity's check: each year's change in debt, what the identity explains, and the residual."""
        from pymetrix.output import Table

        parts = self.contributions
        change = self.frame["change"]
        rows = [[float(c), float(c - r), float(r)] for c, r in zip(change, parts["residual"])]
        note = ("History: the residual is what the identity does not explain (unrecorded flows, valuation of debt in "
                "other currencies, accrual against cash, coverage)." if self.kind == "history" else
                "Projection: the identity holds by construction; the residual is rounding only.")
        return Table(["change in debt", "explained", "residual"], rows, index=[str(p) for p in change.index],
                     title="The identity's residual (points of GDP)", notes=[note], index_name="year")

    def assumptions_table(self) -> Any:
        from pymetrix.extension import frame_table

        if self.assumptions is None:
            return None
        frame = self.assumptions.T
        frame.columns = [str(c) for c in frame.columns]
        return frame_table(frame, "The inputs used (the layout's units)")


@dataclass(frozen=True, eq=False)
class StressTestResult:
    """The baseline and each stress test's ``DebtPath`` (``paths``, the baseline first), the tests as run, and
    tables of each indicator by test and year."""

    paths: dict[str, DebtPath]
    tests: Any  # the StressTests run
    provenance: Any = field(default=None, repr=False)

    stage: ClassVar[str] = "forecast"

    @property
    def baseline(self) -> DebtPath:
        return next(iter(self.paths.values()))

    def indicator(self, name: str = "debt") -> pd.DataFrame:
        """``name`` (``"debt"``, ``"gfn"``, ``"debt_to_revenue"`` where revenue is given...) by year (rows) and test
        (columns)."""
        return pd.DataFrame({k: p.frame[name] for k, p in self.paths.items()})

    def largest(self) -> pd.DataFrame:
        """For debt and gross financing needs: the test that raises each most above the baseline, by how much, and
        in which year."""
        rows = {}
        for name in ("debt", "gfn"):
            table = self.indicator(name)
            dev = table.sub(table.iloc[:, 0], axis=0).iloc[:, 1:]
            if dev.empty:
                continue
            stacked = dev.stack()
            (year, test) = stacked.idxmax()
            rows[name] = {"test": test, "year": str(year), "above baseline": float(stacked.max()),
                          "level": float(table.loc[year, test])}
        return pd.DataFrame(rows).T

    def summary(self) -> Any:
        from pymetrix.output import Table

        debt, gfn = self.indicator("debt"), self.indicator("gfn")
        last = debt.index[-1]
        rows = [[float(debt[k].iloc[-1]), float(debt[k].max()), str(debt[k].idxmax()), float(gfn[k].mean())]
                for k in self.paths]
        notes = [f"{LABEL}: stress tests ({getattr(self.tests, 'name', '') or 'user-defined'}).",
                 *[f"{t.name}: {t.describe()}" for t in getattr(self.tests, "tests", ())]]
        return Table([f"debt {last}", "peak debt", "peak year", "average GFN"], rows, index=list(self.paths),
                     title="Stress tests: debt and gross financing needs (% of GDP)", notes=notes, index_name="scenario")

    def table(self, name: str = "debt") -> Any:
        from pymetrix.extension import frame_table

        frame = self.indicator(name)
        title = {"debt": "Debt (% of GDP) by scenario", "gfn": "Gross financing needs (% of GDP) by scenario"}.get(name, name)
        return frame_table(frame, title)

    def plot(self) -> Any:
        """Every scenario's debt path (the stress-test fan of scenarios), the baseline drawn heavier."""
        from pymetrix.figures import Figure, Line, Panel

        def lines(name: str) -> tuple[Any, ...]:
            table = self.indicator(name)
            history = self.baseline.history
            out: list[Any] = []
            if name == "debt" and history is not None and len(history):
                out.append(Line(history, "history", color="#555555"))
            for k, col in enumerate(table.columns):
                out.append(Line(table[col], col, width=2.6 if k == 0 else 1.4, style="-" if k == 0 else "--"))
            return tuple(out)

        return Figure((Panel(lines("debt"), title="Public debt", ylabel="% of GDP"),
                       Panel(lines("gfn"), title="Gross financing needs", ylabel="% of GDP")), columns=2, width=10.0,
                      title="Stress tests", footnote=f"{LABEL}.")

    def heatmap(self) -> Any:
        """Each scenario's debt less the baseline's, by year, as a heat map."""
        from pymetrix.figures import Figure, Heatmap, Panel

        table = self.indicator("debt")
        dev = table.sub(table.iloc[:, 0], axis=0).iloc[:, 1:].T
        dev.columns = [str(c) for c in dev.columns]
        return Figure((Panel((Heatmap(dev, annotate=True, fmt="{:.1f}"),), title="Debt above the baseline (points of GDP)"),),
                      title="Stress tests")


def finite(values: Any) -> bool:
    return bool(np.all(np.isfinite(np.asarray(values, dtype=float))))
