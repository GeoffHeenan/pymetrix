"""The Rounding in survey answers dialog (Data → Statistics): heaping at round numbers, and what it does to the average."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from .registry import Command, Widget, command

if TYPE_CHECKING:
    from .session import Session


def _numbers(text: str) -> tuple[float, ...]:
    return tuple(float(x) for x in str(text or "").replace(";", ",").split(",") if x.strip())


def _list(text: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in str(text or "").split(",") if x.strip())


@command(menu="Data/Rounding in survey answers...")
@dataclass(frozen=True)
class RoundingCheck(Command):
    """Rounding in survey answers: how often answers are exact multiples of round numbers (heaping), and how much the
    rounders move the average answer.

    An answer is rounded at a base when it is an exact multiple of it, in the answer's own units: with expectations in
    percent, bases 5 and 10 flag 5%, 10%, 15%...; with answers in basis points, 5 and 10 are much finer. Scale
    multiplies the answers first (100 checks answers in percent on bases in basis points), and decimals are compared
    within a tolerance, since 0.3 is not exactly three times 0.1 in a computer. Zero is a multiple of every base, so
    it is counted as rounded unless Zeros is drop, which leaves zero answers out altogether.

    The summary gives, for each base, the share of answers rounded, and the mean and median of all answers, of the
    non-rounders and of the rounders, with how far the rounders move the mean. By gives the same by group, by period
    (the time axis) or by any series; Tenure (panels) by each respondent's first, second, ... answer, since rounding
    tends to fall as respondents gain experience with a survey. Add flags puts a 0/1 series for each base in the
    dataset, to use with any estimator (a panel regression of the flag, say).
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        import numpy as np
        import pandas as pd
        from pymetrix import Dataset, rounding_diagnostics

        rng = np.random.default_rng(0)
        answers = np.round(rng.normal(4, 3, 400), 1)
        answers = np.where(rng.random(400) < 0.3, 5 * np.round(answers / 5), answers)     # some answer in fives
        frame = pd.DataFrame({"id": np.repeat(np.arange(100), 4), "expected": answers,
                              "month": np.tile(pd.period_range("2025-01", periods=4, freq="M"), 100)})
        data = Dataset.from_frame(frame, entity="id", time="month")
        rd = rounding_diagnostics(data, "expected", bases=(5, 10), tenure=True)
        print(rd.summary())        # the share rounded at 5 and 10; the mean with and without the rounders
        rd.by["tenure"]            # by each respondent's 1st, 2nd... answer
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "for each base: answers, the number and share rounded, the mean and median of all, of the non-rounders and of "
                    "the rounders, and how far the rounders move the mean"),
        ("Graph", "the answers' distribution, and the share rounded by the first grouping"),
        ("By ...", "for each grouping (and tenure): answers, mean, median, and for each base the share rounded and the mean without "
                   "the rounders"),
        ("Answers", "each answer with its 0/1 flags"),
        ("{series}_round{base}", "with Add flags ticked: 1 where the answer is a multiple of the base, 0 where not, added to the dataset"),
    )
    topics: ClassVar[tuple[str, ...]] = ("rounding-in-surveys", "distributions-and-moments")

    series: Annotated[str, Widget("series", depends_on="data", help="the answers, e.g. expected inflation in percent")]
    data: Annotated[str, Widget("object", source="Dataset", help="the dataset holding them (a panel for tenure)")] = "data"
    bases: Annotated[str, Widget("text", help="round numbers in the answer's units, separated by commas, e.g. 5, 10")] = "5, 10"
    by: Annotated[str, Widget("series", depends_on="data", multiple=True,
                              help="series or axes to group by: a group, the period (time axis) or a tenure series; empty: none")] = ""
    tenure: Annotated[bool, Widget("checkbox", label="By tenure", help="panels: also by each respondent's 1st, 2nd, ... answer")] = False
    zeros: Annotated[Literal["count", "drop"], Widget("choice", help="count: zero answers are rounded (a multiple of every base); "
                                                                     "drop: leave them out")] = "count"
    add_flags: Annotated[bool, Widget("checkbox", label="Add flags to the dataset",
                                      help="add {series}_round{base}: 1 where the answer is a multiple of the base")] = False
    name: str = "rounding"
    scale: Annotated[float, Widget("number", min=1e-9, max=1e9, advanced=True,
                                   help="multiply the answers by this before checking (100: answers in percent, bases in basis points)")] = 1.0
    tolerance: Annotated[float, Widget("number", min=0.0, max=0.49, step=1e-9, advanced=True,
                                       help="how close to a multiple counts, as a share of the base (decimals are not exact)")] = 1e-9

    def validate(self, session: Session) -> list[str]:
        data = session.objects.get(self.data)
        if data is None:
            return [f"no object named {self.data!r}"]
        if not self.series:
            return ["choose the series of answers"]
        if self.series not in set(getattr(data, "names", ())):
            return [f"{self.data} has no series {self.series!r}"]
        try:
            bases = _numbers(self.bases)
        except ValueError:
            return ["bases are numbers separated by commas, e.g. 5, 10"]
        if not bases or any(b <= 0 for b in bases):
            return ["give one positive base or more, e.g. 5, 10"]
        return []

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra: dict[str, Any] = {}
        bases = tuple(int(b) if float(b).is_integer() else b for b in _numbers(self.bases))
        if bases != (5, 10):
            extra["bases"] = bases
        if _list(self.by):
            extra["by"] = _list(self.by)
        for key, default in (("tenure", False), ("zeros", "count"), ("scale", 1.0), ("tolerance", 1e-9)):
            if getattr(self, key) != default:
                extra[key] = getattr(self, key)
        return make_call("pymetrix:rounding_diagnostics", output=self.name, recorded_by=self.command_id, data=Ref(self.data),
                         series=self.series, **extra)

    def run(self, session: Session) -> Any:
        result = self.to_call().run(session)
        if self.add_flags:
            data = session.objects[self.data]
            session.objects[self.data] = data.with_series(**result.flags)
        return result

    def to_code(self) -> str:
        code = self.to_call().to_code()
        if self.add_flags:
            code += f"\n{self.data} = {self.data}.with_series(**{self.name}.flags)"
        return code
