"""The Date business cycles dialog (Data → Statistics): peaks, troughs and the statistics of the phases between them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from .registry import Command, Widget, command

if TYPE_CHECKING:
    from .session import Session


@command(menu="Data/Date business cycles...")
@dataclass(frozen=True)
class DateBusinessCycles(Command):
    """Date the business cycle of a series: its peaks and troughs, when its recessions began and ended, and how long
    and deep its expansions and recessions were.

    Quarterly series are dated by Harding and Pagan's BBQ: a peak is higher than the two quarters on either side of
    it, a trough lower; peaks and troughs alternate, phases last at least 2 quarters and cycles at least 5. Monthly
    series are dated by Bry and Boschan's procedure, which finds the turning points in smoothed versions of the
    series and traces them back to the series itself, with phases of at least 5 months and cycles of at least 15. Date
    the level of a series (100 times its log, so that amplitudes are per cent) for the classical cycle, or choose a
    filter under Detrend to date the growth cycle, the deviation from trend. A recession runs from the period after a
    peak through the trough. The phases are saved as a 0/1 recession series, which can shade a graph or be the events
    of Evaluate early-warning signals. In a panel each entity is dated on its own.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset, date_cycles

        data = Dataset.example("sample_macro").derive(ly="100*log(y)")
        dating = date_cycles(data, "ly", detrend="hp")   # the growth cycle of output: BBQ on its HP gap
        dating.turns                                     # each peak and trough, with its value
        dating.summary()                                 # mean durations, amplitudes, cumulative movements and excess
        data = data.with_series(recession=dating.phases) # 1 in recession: for shading or as early-warning events
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Turning points", "each peak and trough: its period, its value and the periods since the one before"),
        ("Graph", "the series, its recessions shaded and its peaks and troughs marked"),
        ("Phases", "each complete expansion and recession: duration, amplitude, cumulative movement, excess and steepness"),
        ("Statistics", "Harding and Pagan's averages of these for expansions and for recessions"),
        ("{series}_recession", "with Add phases ticked: 1 in recession, 0 in expansion, added to the dataset"),
    )
    topics: ClassVar[tuple[str, ...]] = ("business-cycle-dating", "trend-cycle-filters")

    series: Annotated[str, Widget("series", depends_on="data", help="the series to date: a level (100*log of GDP) or a gap")]
    data: Annotated[str, Widget("object", source="Dataset", help="the dataset holding it (a panel: each entity dated on its own)")] = "data"
    method: Annotated[Literal["auto", "bbq", "bry_boschan"],
                      Widget("choice", help="BBQ (Harding and Pagan, quarterly) or Bry and Boschan (monthly); automatic: Bry-Boschan "
                                            "for monthly data, BBQ otherwise")] = "auto"
    detrend: Annotated[Literal["none", "hp", "hamilton", "baxter_king", "christiano_fitzgerald"],
                       Widget("choice", help="none: the classical cycle of the level; a filter: the growth cycle, the deviation "
                                             "from its trend")] = "none"
    add_phases: Annotated[bool, Widget("checkbox", label="Add phases to the dataset",
                                       help="add {series}_recession, 1 in recession and 0 in expansion")] = False
    name: str = "cycle_dating"
    k: Annotated[int, Widget("number", min=0, max=24, advanced=True, label="Window (k)",
                             help="a peak is higher than the k periods on either side; 0 = the published rule (2 quarters, "
                                  "5 months)")] = 0
    min_phase: Annotated[int, Widget("number", min=0, max=60, advanced=True, label="Shortest phase",
                                     help="periods from peak to trough or trough to peak; 0 = the published rule (2 quarters, "
                                          "5 months)")] = 0
    min_cycle: Annotated[int, Widget("number", min=0, max=120, advanced=True, label="Shortest cycle",
                                     help="periods from peak to peak or trough to trough; 0 = the published rule (5 quarters, "
                                          "15 months)")] = 0

    def validate(self, session: Session) -> list[str]:
        data = session.objects.get(self.data)
        if data is None:
            return [f"no object named {self.data!r}"]
        if not self.series:
            return ["choose the series to date"]
        if self.series not in set(getattr(data, "names", ())):
            return [f"{self.data} has no series {self.series!r}"]
        return []

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra: dict[str, Any] = {}
        if self.method != "auto":
            extra["method"] = self.method
        if self.detrend != "none":
            extra["detrend"] = self.detrend
        for field in ("k", "min_phase", "min_cycle"):
            if getattr(self, field):
                extra[field] = int(getattr(self, field))
        return make_call("pymetrix:date_cycles", output=self.name, recorded_by=self.command_id, data=Ref(self.data), series=self.series,
                         **extra)

    def run(self, session: Session) -> Any:
        result = self.to_call().run(session)
        if self.add_phases:
            data = session.objects[self.data]
            session.objects[self.data] = data.with_series(**{f"{self.series}_recession": result.phases})
        return result

    def to_code(self) -> str:
        code = self.to_call().to_code()
        if self.add_phases:
            code += f"\n{self.data} = {self.data}.with_series({self.series}_recession={self.name}.phases)"
        return code
