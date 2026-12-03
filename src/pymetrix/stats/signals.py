"""Early-warning signals: how well an indicator or a model's probability signals an event (a crisis, a recession,
debt distress, a default), as power (hit rate, sensitivity) against false alarms (1 - specificity).

    event_windows(events, horizon=8, post=4)                 # the pre-event target and which periods to evaluate
    classification_table(scores, target, threshold=0.5)      # the 2 x 2 counts, rates with Wilson intervals, NSR, usefulness
    choose_threshold(scores, target, criterion="usefulness", mu=0.5)   # the threshold and the whole trade-off
    roc_analysis(scores, target)                             # AUROC with DeLong (or bootstrap) interval, partial AUC, curve
    roc_test(scores1, scores2, target)                       # DeLong's test of two correlated (or unpaired) AUROCs
    early_warning(data, ["credit_gap", "dsr"], "crisis", horizon=12, post=4)   # many indicators ranked, with lead times

Signals. An observation signals when its score is at or above the threshold (``direction="above"``: a credit gap, a
probability) or at or below it (``"below"``: reserves, a current account); ``"auto"`` takes the direction whose AUROC
is at least 0.5 (in sample, so it flatters a useless indicator a little). With KLR's (Kaminsky, Lizondo and Reinhart
1998) letters, A = signal and event (true positive), B = signal and no event (false alarm), C = no signal and event
(missed), D = neither. The hit rate (sensitivity, power) is A / (A + C), the false-alarm rate B / (B + D) =
1 - specificity, and the noise-to-signal ratio KLR minimise is the false-alarm rate over the hit rate.

The policymaker's loss (Sarlin 2013) is L(mu) = mu T1 P1 + (1 - mu) T2 P2: T1 = C / (A + C) the share of events
missed, T2 = B / (B + D) the false-alarm rate, P1 and P2 = 1 - P1 the unconditional shares of events and calm periods,
mu the weight on missing an event (a cost ratio c of a miss to a false alarm is mu = c / (1 + c)). Ignoring the
signals costs min(mu P1, (1 - mu) P2) (always or never signalling), so the absolute usefulness is
Ua = min(mu P1, (1 - mu) P2) - L and the relative usefulness Ur = Ua / min(mu P1, (1 - mu) P2), the share of the
available usefulness the indicator captures. ``loss="alessi_detken"`` drops P1 and P2: L = mu T1 + (1 - mu) T2 and
Ua = min(mu, 1 - mu) - L (Alessi and Detken 2011).

Event windows. An event follows a signal when it starts within ``horizon`` periods: the target is 1 in the
``horizon`` periods before each event's first period (Bussiere and Fratzscher 2006). The event's own periods are left
out (``exclude_events``), and so are the ``post`` periods after it ends, when indicators behave as neither calm nor
pre-crisis (the post-crisis bias); a period after one event and within the window of the next is pre-event. Periods
whose window runs past the end of the data, with no event seen, are left out (``censor``): they may yet precede one.
In a panel (entity x period), the windows are per entity.

Inference on the AUROC: DeLong, DeLong and Clarke-Pearson's (1988) variance (Sun and Xu's 2014 algorithm), a
stratified bootstrap (events and non-events resampled separately, pROC's default), or a cluster (whole entities) or
moving-block bootstrap for panels and serially correlated series. DeLong's test compares two AUROCs on the same
outcomes (paired, a normal statistic) or on different ones (unpaired: Welch's t, as pROC).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from pymetrix._lazy import stats as sps

from .._api import api
from ..errors import SpecificationError
from .base import TestResult

if TYPE_CHECKING:
    from ..figures import Figure
    from ..output import Table

__all__ = ["CRITERIA", "ClassificationTable", "EarlyWarning", "ROCAnalysis", "ThresholdChoice", "choose_threshold", "classification_table",
           "early_warning", "event_windows", "roc_analysis", "roc_compare", "roc_test", "wilson_interval"]

CRITERIA = ("usefulness", "youden", "noise_to_signal")
_CRITERION_WORDS = {"usefulness": "the policymaker's loss (highest usefulness)", "youden": "the Youden index (hit rate less false-alarm rate)",
                    "noise_to_signal": "the noise-to-signal ratio (KLR)"}
_DIRECTIONS = ("above", "below")


# -- inputs ------------------------------------------------------------------------------------------------------------


def _frame_of(data: Any) -> pd.DataFrame:
    if data is None:
        raise SpecificationError("series named by text need data=: the dataset holding them")
    if hasattr(data, "in_sample"):
        return data.in_sample()
    if isinstance(data, pd.DataFrame):
        return data
    raise SpecificationError(f"data must be a dataset or a DataFrame, not {type(data).__name__}")


def _named(x: Any, data: Any, default: str) -> pd.Series | np.ndarray:
    if isinstance(x, str):
        frame = _frame_of(data)
        if x not in frame.columns:
            raise SpecificationError(f"no series {x!r} in the data")
        return frame[x].rename(x)
    if isinstance(x, pd.Series):
        return x.rename(x.name if x.name is not None else default)
    if isinstance(x, pd.DataFrame):
        raise SpecificationError("give one series at a time, not a table")
    return np.asarray(x, float).ravel()


def _aligned(items: Mapping[str, Any], data: Any = None) -> pd.DataFrame:
    """The inputs as columns of one frame: series named in ``data``, pandas series aligned on their index, or arrays
    of the same length; rows with any missing value dropped."""
    got = {k: _named(v, data, k) for k, v in items.items()}
    if all(isinstance(v, pd.Series) for v in got.values()):
        frame = pd.concat([v.rename(k) for k, v in got.items()], axis=1, join="inner")
    else:
        lengths = {len(v) for v in got.values()}
        if len(lengths) != 1:
            raise SpecificationError("give series of the same length (or pandas series, aligned on their index)")
        index = next((v.index for v in got.values() if isinstance(v, pd.Series)), None)
        frame = pd.DataFrame({k: np.asarray(v, float) for k, v in got.items()}, index=index)
    return frame.astype(float).dropna()


def _outcomes(y: np.ndarray, what: str = "outcomes") -> np.ndarray:
    if not set(np.unique(y)) <= {0.0, 1.0}:
        raise SpecificationError(f"the {what} must be 0 or 1 (an event, or a pre-event period, is 1)")
    return y.astype(float)


def _both(y: np.ndarray, what: str = "the ROC curve") -> None:
    if not np.any(y == 1) or not np.any(y == 0):
        raise SpecificationError(f"{what} needs both events (1) and non-events (0) in the sample")


def _label(x: Any, default: str) -> str:
    if isinstance(x, str):
        return x
    return str(x.name) if isinstance(x, pd.Series) and x.name is not None else default


def _sample(index: pd.Index) -> tuple[str, str] | None:
    if len(index) == 0 or isinstance(index, pd.RangeIndex):
        return None
    times = index.get_level_values(-1) if isinstance(index, pd.MultiIndex) else index
    try:
        return str(times.min()), str(times.max())
    except TypeError:
        return None


def _provenance(kind: str, frame: pd.DataFrame, names: Sequence[str], data: Any, method: Mapping[str, Any], seed: int | None = None,
                dropped: int = 0, resolved: Mapping[str, Any] | None = None) -> Any:
    """Where a signal evaluation comes from: the series and their vintages, the rows used, the settings and any seed."""
    from .._capture import fingerprint
    from .._version import __version__
    from ..metadata import Provenance

    variables = getattr(data, "variables", {}) if data is not None and not isinstance(data, pd.DataFrame) else {}
    return Provenance(data_vintages={n: variables[n].vintage for n in names if n in variables},
                      spec={"type": kind, "series": [str(n) for n in names]}, method=dict(method), sample=_sample(frame.index),
                      nobs=len(frame), dropped=int(dropped), seed=seed, package_version=__version__,
                      data_fingerprint=fingerprint(frame), resolved=dict(resolved) if resolved else None,
                      sample_source="active sample of the dataset" if data is not None and hasattr(data, "in_sample") else "all observations")


# -- rates -------------------------------------------------------------------------------------------------------------


def wilson_interval(successes: float, trials: float, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson's (1927) score interval for a proportion: successes out of trials, coverage 1 - alpha. It stays within
    0 and 1 and behaves well near them, unlike the normal (Wald) interval; statsmodels' ``proportion_confint(...,
    method="wilson")``."""
    if trials <= 0:
        return float("nan"), float("nan")
    z = float(sps.norm.ppf(1 - alpha / 2))
    p = successes / trials
    denom = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z / denom * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials))
    return float(max(centre - half, 0.0)), float(min(centre + half, 1.0))


def _ratio(a: Any, b: Any) -> Any:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.true_divide(a, b)


def _usefulness(tp: Any, fp: Any, fn: Any, tn: Any, mu: float, loss: str) -> tuple[Any, Any, Any]:
    """The policymaker's loss, absolute and relative usefulness (Sarlin 2013; Alessi and Detken 2011 unweighted)."""
    tp, fp, fn, tn = (np.asarray(v, float) for v in (tp, fp, fn, tn))
    n = tp + fp + fn + tn
    t1, t2 = _ratio(fn, tp + fn), _ratio(fp, fp + tn)
    if loss == "sarlin":
        p1 = _ratio(tp + fn, n)
        w1, w2 = mu * p1, (1 - mu) * (1 - p1)
    else:
        w1, w2 = mu + 0 * t1, (1 - mu) + 0 * t1
    loss_value = w1 * t1 + w2 * t2
    base = np.minimum(w1, w2)
    ua = base - loss_value
    return loss_value, ua, _ratio(ua, base)


def _mu(mu: float, cost_ratio: float | None) -> float:
    if cost_ratio is not None:
        if cost_ratio <= 0:
            raise SpecificationError("the cost ratio (a missed event to a false alarm) must be positive")
        return float(cost_ratio / (1 + cost_ratio))
    if not 0 <= mu <= 1:
        raise SpecificationError("mu, the weight on missing an event, is between 0 and 1")
    return float(mu)


def _check_loss(loss: str) -> None:
    if loss not in ("sarlin", "alessi_detken"):
        raise SpecificationError("loss is 'sarlin' (weighted by the shares of events and calm periods) or 'alessi_detken'")


@dataclass(frozen=True, eq=False)
class ClassificationTable:
    """Signals against outcomes at one threshold: the counts ``tp`` (A: signal and event), ``fp`` (B: false alarm),
    ``fn`` (C: missed event) and ``tn`` (D: neither), and the rates and scores they give (``rates()``), with Wilson
    intervals at 1 - ``alpha`` for the proportions and Woolf's for the odds ratio. ``mu`` and ``loss`` set the
    usefulness (see the module)."""

    tp: int
    fp: int
    fn: int
    tn: int
    threshold: float
    direction: str = "above"
    alpha: float = 0.05
    mu: float = 0.5
    loss: str = "sarlin"
    label: str = ""
    provenance: Any = None

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    @property
    def events(self) -> int:
        return self.tp + self.fn

    @property
    def hit_rate(self) -> float:
        """A / (A + C): the share of events signalled (sensitivity, power, true positive rate)."""
        return float(_ratio(self.tp, self.tp + self.fn))

    sensitivity = hit_rate

    @property
    def specificity(self) -> float:
        """D / (B + D): the share of calm periods without a signal."""
        return float(_ratio(self.tn, self.fp + self.tn))

    @property
    def false_alarm_rate(self) -> float:
        """B / (B + D) = 1 - specificity (type II error rate, false positive rate)."""
        return float(_ratio(self.fp, self.fp + self.tn))

    @property
    def precision(self) -> float:
        """A / (A + B): the share of signals followed by an event (positive predictive value)."""
        return float(_ratio(self.tp, self.tp + self.fp))

    @property
    def npv(self) -> float:
        """D / (C + D): the share of quiet periods that were calm (negative predictive value)."""
        return float(_ratio(self.tn, self.fn + self.tn))

    @property
    def accuracy(self) -> float:
        return float(_ratio(self.tp + self.tn, self.n))

    @property
    def balanced_accuracy(self) -> float:
        return (self.hit_rate + self.specificity) / 2

    @property
    def f1(self) -> float:
        return float(_ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn))

    @property
    def kuipers(self) -> float:
        """The Kuipers score (Youden's J): hit rate less false-alarm rate."""
        return self.hit_rate - self.false_alarm_rate

    youden = kuipers

    @property
    def noise_to_signal(self) -> float:
        """KLR's noise-to-signal ratio: [B / (B + D)] / [A / (A + C)]; below 1 the signals beat noise."""
        return float(_ratio(self.false_alarm_rate, self.hit_rate))

    @property
    def odds_ratio(self) -> float:
        """(A D) / (B C): the odds of an event after a signal over the odds without one."""
        return float(_ratio(self.tp * self.tn, self.fp * self.fn))

    @property
    def usefulness(self) -> dict[str, float]:
        loss, ua, ur = _usefulness(self.tp, self.fp, self.fn, self.tn, self.mu, self.loss)
        return {"loss": float(loss), "absolute": float(ua), "relative": float(ur)}

    def rates(self) -> pd.DataFrame:
        """Each rate and score: its value, the counts it is made of, and its interval (Wilson for the proportions,
        Woolf's log interval for the odds ratio; none for the others)."""
        a, b, c, d = self.tp, self.fp, self.fn, self.tn
        rows: list[tuple[str, float, Any, Any, tuple[float, float]]] = []
        nan2 = (float("nan"), float("nan"))
        for name, num, den in (("hit rate (sensitivity)", a, a + c), ("specificity", d, b + d), ("false-alarm rate", b, b + d),
                               ("precision (PPV)", a, a + b), ("negative predictive value", d, c + d), ("accuracy", a + d, self.n)):
            rows.append((name, float(_ratio(num, den)), num, den, wilson_interval(num, den, self.alpha)))
        z = float(sps.norm.ppf(1 - self.alpha / 2))
        odds = (np.exp(np.log(self.odds_ratio) + np.array([-1, 1]) * z * np.sqrt(1 / a + 1 / b + 1 / c + 1 / d))
                if min(a, b, c, d) > 0 else np.array(nan2))
        use = self.usefulness
        rows += [("balanced accuracy", self.balanced_accuracy, None, None, nan2), ("F1 score", self.f1, None, None, nan2),
                 ("Kuipers score (Youden J)", self.kuipers, None, None, nan2),
                 ("noise-to-signal ratio", self.noise_to_signal, None, None, nan2),
                 ("odds ratio", self.odds_ratio, a * d, b * c, (float(odds[0]), float(odds[1]))),
                 ("policymaker's loss", use["loss"], None, None, nan2), ("absolute usefulness", use["absolute"], None, None, nan2),
                 ("relative usefulness", use["relative"], None, None, nan2)]
        return pd.DataFrame([[v, num, den, lo, hi] for _, v, num, den, (lo, hi) in rows], index=[r[0] for r in rows],
                            columns=["value", "numerator", "denominator", "lower", "upper"])

    def counts(self) -> pd.DataFrame:
        """The 2 x 2 table: signal or not (rows) against event or not (columns), with totals."""
        a, b, c, d = self.tp, self.fp, self.fn, self.tn
        return pd.DataFrame([[a, b, a + b], [c, d, c + d], [a + c, b + d, self.n]], index=["signal", "no signal", "total"],
                            columns=["event", "no event", "total"])

    def _rule(self) -> str:
        return f"{'at or above' if self.direction == 'above' else 'at or below'} {self.threshold:g}"

    def table(self) -> Table:
        from ..output import Table

        frame = self.rates()
        cover = f"{1 - self.alpha:.0%}"
        rows = [[k, r["value"], r["lower"], r["upper"]] for k, r in frame.iterrows()]
        return Table(["", "value", f"{cover} lower", f"{cover} upper"], rows,
                     title=f"Signals {self._rule()}" + (f": {self.label}" if self.label else ""),
                     notes=(f"{self.n} observations, {self.events} events; signal when the score is {self._rule()}. Wilson intervals "
                            "for the proportions, Woolf's for the odds ratio.",
                            f"Usefulness: {'Sarlin (2013)' if self.loss == 'sarlin' else 'Alessi and Detken (2011)'}, mu = {self.mu:g}."))

    def counts_table(self) -> Table:
        from ..output import Table

        frame = self.counts()
        return Table(list(frame.columns), frame.to_numpy().tolist(), list(frame.index), title="Signals and events",
                     notes=("A = signal and event, B = false alarm, C = missed event, D = neither (Kaminsky, Lizondo and Reinhart).",))

    def summary(self) -> Table:
        return self.table()

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from ..views import _views_to_frame

            return _views_to_frame(self, view)
        return self.rates()

    def __repr__(self) -> str:
        return (f"<ClassificationTable: signal {self._rule()}; A={self.tp}, B={self.fp}, C={self.fn}, D={self.tn}; "
                f"hit rate {self.hit_rate:.3f}, false-alarm rate {self.false_alarm_rate:.3f}>")

    def _repr_html_(self) -> str:
        return self.table()._repr_html_()


def _signal(s: np.ndarray, threshold: float, direction: str) -> np.ndarray:
    return s >= threshold if direction == "above" else s <= threshold


def _direction(direction: str) -> str:
    if direction not in ("above", "below", "auto"):
        raise SpecificationError("direction is 'above' (high values signal), 'below' (low values signal) or 'auto'")
    return direction


def _auto(s: np.ndarray, y: np.ndarray, direction: str) -> str:
    _direction(direction)
    if direction != "auto":
        return direction
    return "above" if _auc(s, y) >= 0.5 else "below"


@api("pymetrix:classification_table")
def classification_table(scores: Any, outcomes: Any, threshold: float = 0.5, direction: Literal["above", "below"] = "above",
                         alpha: float = 0.05, mu: float = 0.5, loss: Literal["sarlin", "alessi_detken"] = "sarlin", data: Any = None) -> ClassificationTable:
    """The 2 x 2 table of signals against outcomes at a threshold, with the hit rate (sensitivity), specificity,
    false-alarm rate, precision, negative predictive value, accuracy, balanced accuracy, F1, Kuipers score (Youden J),
    KLR's noise-to-signal ratio, the odds ratio and the policymaker's usefulness; Wilson intervals at 1 - ``alpha``.

    ``scores`` signal when at or above ``threshold`` (``direction="below"``: at or below): a probability with the
    default 0.5, or 0/1 signals as they are. ``outcomes`` are 0/1 (the event, or the pre-event target of
    ``event_windows``). With ``data``, both name its series, over its active sample."""
    if direction not in _DIRECTIONS:
        raise SpecificationError("direction is 'above' or 'below'")
    if not 0 < alpha < 1:
        raise SpecificationError("alpha is between 0 and 1, e.g. 0.05")
    _check_loss(loss)
    frame = _aligned({"scores": scores, "outcomes": outcomes}, data)
    s, y = frame["scores"].to_numpy(), _outcomes(frame["outcomes"].to_numpy())
    sig = _signal(s, threshold, direction)
    tp, fp = int(np.sum(sig & (y == 1))), int(np.sum(sig & (y == 0)))
    fn, tn = int(np.sum(~sig & (y == 1))), int(np.sum(~sig & (y == 0)))
    names = [_label(scores, "scores"), _label(outcomes, "outcomes")]
    prov = _provenance("classification table", frame, names, data, {"threshold": threshold, "direction": direction, "alpha": alpha,
                                                                     "mu": mu, "loss": loss})
    return ClassificationTable(tp, fp, fn, tn, float(threshold), direction, alpha, float(mu), loss, names[0], prov)


# -- thresholds --------------------------------------------------------------------------------------------------------


def _grid(s: np.ndarray, y: np.ndarray, direction: str, thresholds: Any = None) -> pd.DataFrame:
    """The counts at each candidate threshold, from the fewest signals to the most."""
    if thresholds is None:
        t = np.unique(s)
    elif isinstance(thresholds, (int, np.integer)) and not isinstance(thresholds, bool):
        if thresholds < 2:
            raise SpecificationError("give at least 2 quantiles of the scores as thresholds")
        t = np.unique(np.quantile(s, np.arange(1, thresholds) / thresholds))
    else:
        t = np.unique(np.asarray(list(thresholds), float))
    pos, neg = np.sort(s[y == 1]), np.sort(s[y == 0])
    if direction == "above":
        t = t[::-1]
        tp, fp = len(pos) - np.searchsorted(pos, t, "left"), len(neg) - np.searchsorted(neg, t, "left")
    else:
        tp, fp = np.searchsorted(pos, t, "right"), np.searchsorted(neg, t, "right")
    out = pd.DataFrame({"threshold": t, "signals": tp + fp, "tp": tp, "fp": fp, "fn": len(pos) - tp, "tn": len(neg) - fp})
    out.index.name = "candidate"  # one row per candidate threshold, from the fewest signals to the most
    return out


def _trade_off(s: np.ndarray, y: np.ndarray, direction: str, mu: float, loss: str, thresholds: Any = None) -> pd.DataFrame:
    g = _grid(s, y, direction, thresholds)
    tp, fp, fn, tn = (g[c].to_numpy(float) for c in ("tp", "fp", "fn", "tn"))
    hit, far = _ratio(tp, tp + fn), _ratio(fp, fp + tn)
    value, ua, ur = _usefulness(tp, fp, fn, tn, mu, loss)
    g["hit rate"], g["false-alarm rate"], g["specificity"] = hit, far, 1 - far
    g["noise-to-signal"] = np.where(tp > 0, _ratio(far, hit), np.inf)
    g["Youden J"] = hit - far
    g["loss"], g["absolute usefulness"], g["relative usefulness"] = value, ua, ur
    return g


def _min_count(min_signals: float | int | None, criterion: str, n: int) -> int:
    if min_signals is None:
        min_signals = 0.1 if criterion == "noise_to_signal" else 0
    if min_signals < 0:
        raise SpecificationError("min_signals is a count of signals, or a share of the observations below 1")
    return int(np.ceil(min_signals * n)) if 0 < min_signals < 1 else int(min_signals)


def _pick(g: pd.DataFrame, criterion: str, need: int) -> int:
    ok = g["signals"].to_numpy() >= need
    if criterion == "noise_to_signal":
        ok &= g["tp"].to_numpy() > 0
        values = np.where(ok, g["noise-to-signal"].to_numpy(), np.inf)
        if not np.isfinite(values).any():
            raise SpecificationError(f"no threshold gives at least {need} signals with a hit: lower min_signals")
        return int(np.argmin(values))
    column = "absolute usefulness" if criterion == "usefulness" else "Youden J"
    values = np.where(ok, g[column].to_numpy(), -np.inf)
    if not np.isfinite(values).any():
        raise SpecificationError(f"no threshold gives at least {need} signals: lower min_signals")
    return int(np.argmax(values))


@dataclass(frozen=True, eq=False)
class ThresholdChoice:
    """The threshold chosen by ``criterion`` and the whole trade-off it was chosen from: ``trade_off`` has one row per
    candidate threshold (from the fewest signals to the most) with the counts, hit and false-alarm rates, specificity,
    noise-to-signal ratio, Youden J, the policymaker's loss and usefulness, and whether it was ``eligible`` (enough
    signals: ``min_signals``). Ties go to the first, the threshold with the fewest signals."""

    threshold: float
    criterion: str
    direction: str
    mu: float
    loss: str
    min_signals: int
    trade_off: pd.DataFrame
    label: str = ""
    alpha: float = 0.05
    provenance: Any = None

    @property
    def chosen(self) -> pd.Series:
        """The chosen threshold's row of the trade-off."""
        return self.trade_off.loc[self.trade_off["threshold"] == self.threshold].iloc[0]

    def classification(self, alpha: float | None = None) -> ClassificationTable:
        """The classification table at the chosen threshold."""
        r = self.chosen
        return ClassificationTable(int(r["tp"]), int(r["fp"]), int(r["fn"]), int(r["tn"]), self.threshold, self.direction,
                                   self.alpha if alpha is None else alpha, self.mu, self.loss, self.label, self.provenance)

    def table(self) -> Table:
        from ..output import Table

        r = self.chosen
        rows = [["threshold", self.threshold], ["signal when", f"{'at or above' if self.direction == 'above' else 'at or below'} the threshold"],
                ["chosen by", _CRITERION_WORDS[self.criterion]], ["signals", int(r["signals"])], ["hit rate", r["hit rate"]],
                ["false-alarm rate", r["false-alarm rate"]], ["noise-to-signal ratio", r["noise-to-signal"]], ["Youden J", r["Youden J"]],
                ["policymaker's loss", r["loss"]], ["absolute usefulness", r["absolute usefulness"]],
                ["relative usefulness", r["relative usefulness"]], ["candidate thresholds", len(self.trade_off)]]
        return Table(["", "value"], rows, title="Threshold" + (f": {self.label}" if self.label else ""),
                     notes=(f"Usefulness: {'Sarlin (2013), weighted by the shares of events and calm periods' if self.loss == 'sarlin' else 'Alessi and Detken (2011)'}; "
                            f"mu = {self.mu:g} (the weight on missing an event). Eligible thresholds give at least {self.min_signals} signals.",))

    def trade_off_table(self) -> Table:
        from ..output import Table

        frame = self.trade_off.copy()
        frame["eligible"] = np.where(frame["signals"] >= self.min_signals, "yes", "no")
        return Table.from_frame(frame.set_index("threshold"), title="Trade-off by threshold",
                                notes=("From the fewest signals to the most.",))

    def summary(self) -> Table:
        return self.table()

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from ..views import _views_to_frame

            return _views_to_frame(self, view)
        return self.trade_off.copy()

    def plot(self) -> Figure:
        """Hit rate, specificity and relative usefulness against the threshold, the chosen one marked."""
        from ..figures import Figure, Line, Panel, Rule

        g = self.trade_off.sort_values("threshold")
        x = pd.Index(g["threshold"].to_numpy(float))
        lines = [Line(pd.Series(g["hit rate"].to_numpy(), index=x), "hit rate (sensitivity)", "#D55E00", step=True),
                 Line(pd.Series(g["specificity"].to_numpy(), index=x), "specificity", "#0072B2", step=True),
                 Line(pd.Series(np.clip(g["relative usefulness"].to_numpy(), -1, 1), index=x), "relative usefulness", "#009E73", step=True)]
        rules = [Rule(self.threshold, style="--", color="#444444", vertical=True), Rule(0.0, style=":")]
        return Figure((Panel((*lines, *rules), xlabel=f"threshold{f' ({self.label})' if self.label else ''}", ylabel="share",
                             legend_loc="above"),),
                      title="Signals by threshold", width=6.5, height=4.0,
                      footnote=f"Dashed: the threshold chosen by {_CRITERION_WORDS[self.criterion]}, {self.threshold:g}.")

    def __repr__(self) -> str:
        return f"<ThresholdChoice: {self.threshold:g} ({self.direction}), by {self.criterion}; {len(self.trade_off)} candidates>"

    def _repr_html_(self) -> str:
        return self.table()._repr_html_()


@api("pymetrix:choose_threshold")
def choose_threshold(scores: Any, outcomes: Any, direction: Literal["above", "below", "auto"] = "above",
                     criterion: Literal["usefulness", "youden", "noise_to_signal"] = "usefulness", mu: float = 0.5,
                     cost_ratio: float | None = None, loss: Literal["sarlin", "alessi_detken"] = "sarlin",
                     min_signals: float | int | None = None, thresholds: Any = None, alpha: float = 0.05, data: Any = None) -> ThresholdChoice:
    """The signalling threshold that minimises the policymaker's loss (``criterion="usefulness"``, Sarlin 2013; or
    Alessi and Detken 2011 with ``loss="alessi_detken"``), maximises the Youden index or Kuipers score (``"youden"``),
    or minimises KLR's noise-to-signal ratio (``"noise_to_signal"``), with the whole trade-off.

    ``mu`` is the weight on missing an event against a false alarm (0.5: equal), or give ``cost_ratio`` (a miss costs
    c false alarms: mu = c / (1 + c)). Candidate ``thresholds`` are every distinct score (default), ``k`` quantiles
    (an int: KLR's percentile grid), or those given. ``min_signals`` keeps only thresholds with at least that many
    signals (a share of the observations if below 1); by default a tenth of the observations for the noise-to-signal
    ratio, which a single lucky signal would otherwise drive to zero (KLR searched thresholds signalling in 10 to 20
    per cent of the periods), and none for the others."""
    if criterion not in CRITERIA:
        raise SpecificationError(f"criterion is one of {', '.join(CRITERIA)}")
    _check_loss(loss)
    m = _mu(mu, cost_ratio)
    frame = _aligned({"scores": scores, "outcomes": outcomes}, data)
    s, y = frame["scores"].to_numpy(), _outcomes(frame["outcomes"].to_numpy())
    _both(y, "choosing a threshold")
    way = _auto(s, y, direction)
    g = _trade_off(s, y, way, m, loss, thresholds)
    need = _min_count(min_signals, criterion, len(s))
    k = _pick(g, criterion, need)
    names = [_label(scores, "scores"), _label(outcomes, "outcomes")]
    prov = _provenance("threshold choice", frame, names, data, {"criterion": criterion, "direction": direction, "mu": m, "loss": loss,
                                                                "min_signals": min_signals, "alpha": alpha},
                       resolved={"direction": way, "min_signals": need, "threshold": float(g["threshold"].iloc[k])})
    return ThresholdChoice(float(g["threshold"].iloc[k]), criterion, way, m, loss, need, g, names[0], alpha, prov)


# -- ROC ---------------------------------------------------------------------------------------------------------------


def _placements(s: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """DeLong's placements by Sun and Xu's (2014) midrank algorithm: the AUC, and each event's share of non-events
    below it (V10) and each non-event's share of events above it (V01), ties counted half."""
    pos, neg = s[y == 1], s[y == 0]
    ps, ns = np.sort(pos), np.sort(neg)
    v10 = (np.searchsorted(ns, pos, "left") + np.searchsorted(ns, pos, "right")) / (2.0 * len(neg))
    v01 = 1 - (np.searchsorted(ps, neg, "left") + np.searchsorted(ps, neg, "right")) / (2.0 * len(pos))
    return float(v10.mean()), v10, v01


def _auc(s: np.ndarray, y: np.ndarray) -> float:
    return _placements(s, y)[0]


def _delong_cov(scores: Sequence[np.ndarray], y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The AUCs of several scores of the same cases and DeLong's covariance matrix of them."""
    parts = [_placements(s, y) for s in scores]
    aucs = np.array([p[0] for p in parts])
    v10, v01 = np.array([p[1] for p in parts]), np.array([p[2] for p in parts])
    m, n = v10.shape[1], v01.shape[1]
    s10 = np.atleast_2d(np.cov(v10)) if m > 1 else np.zeros((len(scores), len(scores)))
    s01 = np.atleast_2d(np.cov(v01)) if n > 1 else np.zeros((len(scores), len(scores)))
    return aucs, s10 / m + s01 / n


def _curve(s: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """The empirical ROC curve, from (0, 0) to (1, 1): each distinct score as a threshold, highest first."""
    g = _grid(s, y, "above")
    pos, neg = max(int(np.sum(y == 1)), 1), max(int(np.sum(y == 0)), 1)
    out = pd.DataFrame({"threshold": np.concatenate([[np.inf], g["threshold"].to_numpy()]),
                        "false-alarm rate": np.concatenate([[0.0], g["fp"].to_numpy() / neg]),
                        "hit rate": np.concatenate([[0.0], g["tp"].to_numpy() / pos])})
    out.index.name = "point"  # the curve's points, from (0, 0) to (1, 1)
    return out


def _xy(x: np.ndarray, y: np.ndarray) -> pd.Series:
    """A curve as a series of y on x for a figure: a vertical step's points a hair apart, so every point has its own x
    (a figure's series are kept and redrawn by their x)."""
    x = np.asarray(x, float).copy()
    for k in range(1, len(x)):
        if x[k] <= x[k - 1]:
            x[k] = x[k - 1] + 1e-9
    return pd.Series(np.asarray(y, float), index=pd.Index(x))


def _partial_area(fpr: np.ndarray, tpr: np.ndarray, low: float, high: float) -> float:
    """The area under the piecewise-linear curve between false-alarm rates ``low`` and ``high``."""
    area = 0.0
    for x0, x1, y0, y1 in zip(fpr[:-1], fpr[1:], tpr[:-1], tpr[1:]):
        if x1 <= x0:
            continue
        a, b = max(x0, low), min(x1, high)
        if b <= a:
            continue
        ya, yb = y0 + (y1 - y0) * (a - x0) / (x1 - x0), y0 + (y1 - y0) * (b - x0) / (x1 - x0)
        area += (b - a) * (ya + yb) / 2
    return float(area)


def _partial(s: np.ndarray, y: np.ndarray, rng: tuple[float, float]) -> tuple[float, float]:
    """The partial AUC over false-alarm rates in ``rng``, and McClish's (1989) standardisation of it: 0.5 for a useless
    indicator, 1 for a perfect one."""
    c = _curve(s, y)
    low, high = rng
    p = _partial_area(c["false-alarm rate"].to_numpy(), c["hit rate"].to_numpy(), low, high)
    most, least = high - low, (high ** 2 - low ** 2) / 2
    return p, float((1 + (p - least) / (most - least)) / 2)


def _partial_range(partial: Any) -> tuple[float, float] | None:
    if partial is None:
        return None
    rng = (0.0, float(partial)) if np.isscalar(partial) else tuple(float(v) for v in partial)
    if len(rng) != 2 or not 0 <= rng[0] < rng[1] <= 1:
        raise SpecificationError("partial is the highest false-alarm rate (0.2), or a range of them (0, 0.2), within 0 to 1")
    return rng  # type: ignore[return-value]


def _clusters_of(frame: pd.DataFrame, clusters: Any) -> np.ndarray:
    if clusters is None:
        if isinstance(frame.index, pd.MultiIndex):
            return np.asarray(frame.index.droplevel(-1).to_flat_index().astype(str))
        raise SpecificationError("a cluster bootstrap needs clusters=: the entity of each observation (or panel data)")
    if isinstance(clusters, pd.Series):
        return np.asarray(clusters.reindex(frame.index).astype(str))
    labels = np.asarray(clusters).ravel()
    if len(labels) != len(frame):
        raise SpecificationError("give one cluster label per observation used")
    return labels.astype(str)


def _resamples(y: np.ndarray, resample: str, draws: int, seed: int, groups: np.ndarray | None, block: int | None) -> Any:
    """Row indices of each bootstrap draw: events and non-events separately (stratified), whole clusters, or moving
    blocks of consecutive rows (within each cluster, if any)."""
    from .._random import generator

    rng = generator(seed)  # the session's bit generator (pymetrix.set_random_generator), recorded in provenance
    n = len(y)
    if resample == "stratified":
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        for _ in range(draws):
            yield np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
    elif resample == "cluster":
        labels = np.unique(groups)
        members = {g: np.flatnonzero(groups == g) for g in labels}
        for _ in range(draws):
            yield np.concatenate([members[g] for g in rng.choice(labels, len(labels))])
    else:
        size = int(block) if block else max(1, int(round(n ** (1 / 3))))
        runs = [np.flatnonzero(groups == g) for g in np.unique(groups)] if groups is not None else [np.arange(n)]
        starts = [(r, k) for r in runs for k in range(max(len(r) - size + 1, 1))]
        count = int(np.ceil(n / size))
        for _ in range(draws):
            picks = rng.integers(0, len(starts), count)
            yield np.concatenate([starts[p][0][starts[p][1]:starts[p][1] + size] for p in picks])[:n]


def _tpr_at(c: pd.DataFrame, grid: np.ndarray) -> np.ndarray:
    """The highest hit rate reachable at or below each false-alarm rate of ``grid``."""
    fpr, tpr = c["false-alarm rate"].to_numpy(), np.maximum.accumulate(c["hit rate"].to_numpy())
    return tpr[np.searchsorted(fpr, grid, "right") - 1]


@dataclass(frozen=True, eq=False)
class ROCAnalysis:
    """The ROC curve of an indicator or model, with inference on its area: ``auc`` (the probability that a pre-event
    period scores higher than a calm one, ties half), its standard error ``se`` and interval (``lower``, ``upper``) at
    1 - ``alpha`` by DeLong or the bootstrap (``method``); ``curve`` (threshold, false-alarm rate, hit rate);
    ``partial``, the partial AUC over a range of false-alarm rates with McClish's standardisation; ``band``, the
    bootstrap's pointwise band for the hit rate at each false-alarm rate; ``draws`` the bootstrap's AUCs."""

    auc: float
    se: float
    lower: float
    upper: float
    alpha: float
    method: str
    curve: pd.DataFrame
    events: int
    non_events: int
    direction: str = "above"
    label: str = ""
    partial: Mapping[str, Any] | None = None
    band: pd.DataFrame | None = None
    draws: np.ndarray | None = field(default=None, repr=False)
    resample: str = ""
    provenance: Any = None

    def table(self) -> Table:
        from ..output import Table

        cover = f"{1 - self.alpha:.0%}"
        how = "DeLong" if self.method == "delong" else f"{self.resample} bootstrap, percentile"
        rows = [["AUROC", self.auc], ["standard error", self.se], [f"{cover} lower", self.lower], [f"{cover} upper", self.upper],
                ["interval", how], ["events (1)", self.events], ["non-events (0)", self.non_events],
                ["signal when", "high" if self.direction == "above" else "low"]]
        if self.method == "bootstrap" and self.draws is not None:
            rows.append(["bootstrap draws used", len(self.draws)])
        if self.partial:
            p = self.partial
            rows += [[f"partial AUC, false-alarm rate {p['range'][0]:g} to {p['range'][1]:g}", p["auc"]],
                     ["partial AUC, standardised (McClish)", p["standardised"]]]
            if "lower" in p:
                rows += [[f"standardised partial AUC, {cover} lower", p["lower"]], [f"standardised partial AUC, {cover} upper", p["upper"]]]
        return Table(["", "value"], rows, title="ROC analysis" + (f": {self.label}" if self.label else ""),
                     notes=("0.5 is no skill and 1 perfect discrimination; the standardised partial AUC likewise.",))

    def summary(self) -> Table:
        return self.table()

    def curve_table(self) -> Table:
        from ..output import Table

        return Table.from_frame(self.curve.set_index("threshold"), title="ROC curve",
                                notes=(f"Signal when the score is {'at or above' if self.direction == 'above' else 'at or below'} the threshold.",))

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from ..views import _views_to_frame

            return _views_to_frame(self, view)
        return self.curve.copy()

    def _point(self, threshold: float) -> tuple[float, float]:
        c = self.curve
        t = c["threshold"].to_numpy()
        k = int(np.argmin(np.abs(t[1:] - threshold))) + 1  # the curve's thresholds are on the score's own scale
        return float(c["false-alarm rate"].iloc[k]), float(c["hit rate"].iloc[k])

    def plot(self, other: ROCAnalysis | None = None, threshold: float | None = None, other_threshold: float | None = None) -> Figure:
        """The ROC curve (with the bootstrap's band, if any) against the diagonal of no skill; ``other`` overlays a
        second indicator's curve, and ``threshold`` marks a threshold's point on the curve."""
        from ..figures import Band, Figure, Line, Panel, Scatter

        layers: list[Any] = [Line(pd.Series([0.0, 1.0], index=pd.Index([0.0, 1.0])), "no skill", "#999999", style=":", width=1.0)]
        if self.band is not None:
            idx = pd.Index(self.band["false-alarm rate"].to_numpy())
            layers.append(Band(pd.Series(self.band["lower"].to_numpy(), index=idx), pd.Series(self.band["upper"].to_numpy(), index=idx),
                               f"{1 - self.alpha:.0%} band", "#0072B2"))
        for roc, colour, mark in ((self, "#0072B2", threshold), (other, "#D55E00", other_threshold)):
            if roc is None:
                continue
            c = roc.curve
            name = f"{roc.label or 'indicator'} (AUROC {roc.auc:.3f})"
            layers.append(Line(_xy(c["false-alarm rate"].to_numpy(), c["hit rate"].to_numpy()), name, colour))
            if mark is not None:
                x, y = roc._point(mark)
                layers.append(Scatter(pd.Series([x]), pd.Series([y]), f"threshold {mark:g}"))
        return Figure((Panel(tuple(layers), xlabel="false-alarm rate (1 - specificity)", ylabel="hit rate (sensitivity)"),),
                      title="ROC curve", width=5.4, height=5.0)

    def __repr__(self) -> str:
        return f"<ROCAnalysis{f' {self.label}' if self.label else ''}: AUROC {self.auc:.3f} [{self.lower:.3f}, {self.upper:.3f}]>"

    def _repr_html_(self) -> str:
        return self.table()._repr_html_()


def _roc(s: np.ndarray, y: np.ndarray, index: pd.Index, alpha: float, method: str, draws: int, seed: int, resample: str,
         clusters: Any, block: int | None, partial: Any, direction: str, label: str, frame: pd.DataFrame) -> ROCAnalysis:
    """The ROC analysis of the score ``s`` (signed so that high values signal) against the 0/1 ``y``."""
    if method not in ("delong", "bootstrap"):
        raise SpecificationError("method is 'delong' or 'bootstrap'")
    if not 0 < alpha < 1:
        raise SpecificationError("alpha is between 0 and 1, e.g. 0.05")
    _both(y)
    z = float(sps.norm.ppf(1 - alpha / 2))
    aucs, cov = _delong_cov([s], y)
    auc, se = float(aucs[0]), float(np.sqrt(max(cov[0, 0], 0.0)))
    rng = _partial_range(partial)
    part = None
    if rng is not None:
        p, std = _partial(s, y, rng)
        part = {"range": rng, "auc": p, "standardised": std}
    band = boot = None
    if method == "delong":
        lower, upper = max(auc - z * se, 0.0), min(auc + z * se, 1.0)
    else:
        if resample not in ("stratified", "cluster", "block"):
            raise SpecificationError("resample is 'stratified', 'cluster' or 'block'")
        if draws < 10:
            raise SpecificationError("draws: at least 10 bootstrap draws (2000 is usual)")
        groups = _clusters_of(frame, clusters) if resample == "cluster" or (resample == "block" and (clusters is not None or isinstance(frame.index, pd.MultiIndex))) else None
        grid = np.linspace(0, 1, 101)
        out, curves, parts = [], [], []
        for rows in _resamples(y, resample, int(draws), int(seed), groups, block):
            yb, sb = y[rows], s[rows]
            if not (np.any(yb == 1) and np.any(yb == 0)):
                continue  # a draw without events or without calm periods has no ROC curve
            out.append(_auc(sb, yb))
            curves.append(_tpr_at(_curve(sb, yb), grid))
            if rng is not None:
                parts.append(_partial(sb, yb, rng)[1])
        if len(out) < 10:
            raise SpecificationError("fewer than 10 bootstrap draws had both events and non-events: use more data or another resample")
        boot = np.array(out)
        se = float(boot.std(ddof=1))
        lower, upper = (float(v) for v in np.quantile(boot, [alpha / 2, 1 - alpha / 2]))
        lo, hi = np.quantile(np.array(curves), [alpha / 2, 1 - alpha / 2], axis=0)
        band = pd.DataFrame({"false-alarm rate": grid, "lower": lo, "upper": hi})
        band.index.name = "point"  # 101 points of false-alarm rate, 0 to 1
        if part is not None:
            part["lower"], part["upper"] = (float(v) for v in np.quantile(np.array(parts), [alpha / 2, 1 - alpha / 2]))
    c = _curve(s, y)
    if direction == "below":  # thresholds on the indicator's own scale
        c["threshold"] = -c["threshold"]
    return ROCAnalysis(auc, se, float(lower), float(upper), alpha, method, c, int(np.sum(y == 1)), int(np.sum(y == 0)), direction, label,
                       part, band, boot, resample if method == "bootstrap" else "")


@api("pymetrix:roc_analysis")
def roc_analysis(scores: Any, outcomes: Any, direction: Literal["above", "below", "auto"] = "above", alpha: float = 0.05,
                 method: Literal["delong", "bootstrap"] = "delong", draws: int = 2000, seed: int = 0,
                 resample: Literal["stratified", "cluster", "block"] = "stratified", clusters: Any = None, block: int | None = None,
                 partial: Any = None, data: Any = None) -> ROCAnalysis:
    """The ROC curve of ``scores`` against 0/1 ``outcomes``, and its area (AUROC) with an interval at 1 - ``alpha``.

    ``method="delong"``: DeLong, DeLong and Clarke-Pearson's (1988) variance, the interval AUROC +/- z se (clipped to
    0 and 1), as pROC's ``ci.auc``. ``"bootstrap"``: ``draws`` resamples with ``seed``, the percentile interval and a
    pointwise band for the curve; ``resample`` events and non-events separately (``"stratified"``, pROC's default),
    whole entities (``"cluster"``: panel data's entities, or ``clusters=`` labels), or moving blocks of ``block``
    consecutive periods (default n^(1/3); within each entity of a panel) for serially correlated signals.
    ``partial`` (0.2, or a range (0, 0.2)) adds the partial AUC over those false-alarm rates, standardised as McClish
    (1989). ``direction="below"``: low scores signal; ``"auto"``: whichever gives an AUROC of at least 0.5."""
    frame = _aligned({"scores": scores, "outcomes": outcomes}, data)
    s, y = frame["scores"].to_numpy(), _outcomes(frame["outcomes"].to_numpy())
    _both(y)
    way = _auto(s, y, direction)
    names = [_label(scores, "scores"), _label(outcomes, "outcomes")]
    roc = _roc(s if way == "above" else -s, y, frame.index, alpha, method, draws, seed, resample, clusters, block, partial, way, names[0], frame)
    prov = _provenance("ROC analysis", frame, names, data, {"method": method, "alpha": alpha, "direction": direction,
                                                            **({"draws": draws, "resample": resample, "block": block} if method == "bootstrap" else {}),
                                                            **({"partial": list(roc.partial["range"])} if roc.partial else {})},
                       seed=seed if method == "bootstrap" else None, resolved={"direction": way})
    return _with(roc, provenance=prov)


def _with(obj: Any, **changes: Any) -> Any:
    from dataclasses import replace

    return replace(obj, **changes)


def _area(s: np.ndarray, y: np.ndarray, rng: tuple[float, float] | None) -> float:
    """The AUROC, or with ``rng`` the partial AUC over those false-alarm rates standardised as McClish (1989)."""
    return _auc(s, y) if rng is None else _partial(s, y, rng)[1]


def _boot_areas(signed: Sequence[np.ndarray], y: np.ndarray, rng: tuple[float, float] | None, draws: int, seed: int) -> np.ndarray:
    """The areas of several scores of the same cases in each stratified bootstrap draw (draws x scores), as pROC's
    paired bootstrap: events and non-events resampled separately, the same rows for every score."""
    if draws < 10:
        raise SpecificationError("draws: at least 10 bootstrap draws (2000 is usual)")
    return np.array([[_area(s[r], y[r], rng) for s in signed] for r in _resamples(y, "stratified", int(draws), int(seed), None, None)])


@api("pymetrix:roc_test")
def roc_test(scores1: Any, scores2: Any, outcomes: Any, outcomes2: Any = None, method: Literal["delong", "bootstrap"] = "delong",
             direction: Literal["above", "below", "auto"] = "above", draws: int = 2000, seed: int = 0, partial: Any = None,
             data: Any = None) -> TestResult:
    """Do two indicators (or models) have the same AUROC? DeLong, DeLong and Clarke-Pearson's (1988) test.

    Paired (``outcomes2`` not given): both score the same observations, so their AUROCs are correlated; the statistic
    (AUC1 - AUC2) / sqrt(V1 + V2 - 2 C) is standard normal. Unpaired (``outcomes2``: the second scores' own outcomes,
    say another set of countries): (AUC1 - AUC2) / sqrt(V1 + V2), Student's t with Welch's degrees of freedom, as
    pROC's ``roc.test``. ``method="bootstrap"`` (paired only): the difference over the standard deviation of its
    stratified bootstrap (``draws``, ``seed``), normal. Two-sided; ``direction`` applies to both.

    ``partial`` (0.2, or a range (0, 0.2) of false-alarm rates) compares the partial AUCs instead, standardised as
    McClish (1989): by the paired bootstrap only, as pROC (DeLong's variance is for the whole area). The
    standardisation is the same linear map for both curves, so the statistic is that of the raw partial areas."""
    if method not in ("delong", "bootstrap"):
        raise SpecificationError("method is 'delong' or 'bootstrap'")
    rng = _partial_range(partial)
    if rng is not None and (method != "bootstrap" or outcomes2 is not None):
        raise SpecificationError("partial AUCs are compared by the paired bootstrap (method='bootstrap', no outcomes2): DeLong's "
                                 "variance is for the whole area, as in pROC")
    names = [_label(scores1, "scores 1"), _label(scores2, "scores 2"), _label(outcomes, "outcomes")]
    if rng is not None:
        frame = _aligned({"scores1": scores1, "scores2": scores2, "outcomes": outcomes}, data)
        y = _outcomes(frame["outcomes"].to_numpy())
        _both(y)
        s1, s2 = frame["scores1"].to_numpy(), frame["scores2"].to_numpy()
        w1, w2 = _auto(s1, y, direction), _auto(s2, y, direction)
        signed = [s1 if w1 == "above" else -s1, s2 if w2 == "above" else -s2]
        areas = [_area(s, y, rng) for s in signed]
        boot = _boot_areas(signed, y, rng, draws, seed)
        diff = float(areas[0] - areas[1])
        sd = float((boot[:, 0] - boot[:, 1]).std(ddof=1))
        stat = diff / sd if sd > 0 else 0.0
        p = float(2 * sps.norm.sf(abs(stat)))
        details = {"partial AUC 1 (standardised)": areas[0], "partial AUC 2 (standardised)": areas[1], "difference": diff,
                   "false-alarm rates": f"{rng[0]:g} to {rng[1]:g}", "events": int(np.sum(y == 1)), "non-events": int(np.sum(y == 0)),
                   "paired": "yes"}
        prov = _provenance("ROC comparison", frame, names, data, {"method": method, "direction": direction, "paired": True,
                                                                  "draws": draws, "partial": list(rng)}, seed=seed)
        return TestResult("Bootstrap test for two correlated partial AUCs", "the two partial AUCs are equal", float(stat), None, p,
                          "normal", details=details, provenance=prov)
    if outcomes2 is None:
        frame = _aligned({"scores1": scores1, "scores2": scores2, "outcomes": outcomes}, data)
        y = _outcomes(frame["outcomes"].to_numpy())
        _both(y)
        s1, s2 = frame["scores1"].to_numpy(), frame["scores2"].to_numpy()
        w1, w2 = _auto(s1, y, direction), _auto(s2, y, direction)
        s1, s2 = (s1 if w1 == "above" else -s1), (s2 if w2 == "above" else -s2)
        aucs, cov = _delong_cov([s1, s2], y)
        diff = float(aucs[0] - aucs[1])
        if method == "delong":
            var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
            stat = diff / np.sqrt(var) if var > 0 else 0.0
            name, dist, df = "DeLong's test for two correlated ROC curves", "normal", None
        else:
            if draws < 10:
                raise SpecificationError("draws: at least 10 bootstrap draws (2000 is usual)")
            diffs = np.array([_auc(s1[r], y[r]) - _auc(s2[r], y[r]) for r in _resamples(y, "stratified", int(draws), int(seed), None, None)])
            sd = float(diffs.std(ddof=1))
            stat = diff / sd if sd > 0 else 0.0
            name, dist, df = "Bootstrap test for two correlated ROC curves", "normal", None
        p = float(2 * sps.norm.sf(abs(stat)))
        details = {"AUROC 1": float(aucs[0]), "AUROC 2": float(aucs[1]), "difference": diff, "correlation of the AUROCs":
                   float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])) if cov[0, 0] > 0 and cov[1, 1] > 0 else float("nan"),
                   "events": int(np.sum(y == 1)), "non-events": int(np.sum(y == 0)), "paired": "yes"}
        used = frame
    else:
        if method != "delong":
            raise SpecificationError("the unpaired test is DeLong's: method='delong'")
        f1 = _aligned({"scores": scores1, "outcomes": outcomes}, data)
        f2 = _aligned({"scores": scores2, "outcomes": outcomes2}, data)
        y1, y2 = _outcomes(f1["outcomes"].to_numpy()), _outcomes(f2["outcomes"].to_numpy())
        _both(y1)
        _both(y2)
        s1, s2 = f1["scores"].to_numpy(), f2["scores"].to_numpy()
        w1, w2 = _auto(s1, y1, direction), _auto(s2, y2, direction)
        a1, v1 = _delong_cov([s1 if w1 == "above" else -s1], y1)
        a2, v2 = _delong_cov([s2 if w2 == "above" else -s2], y2)
        var1, var2 = float(v1[0, 0]), float(v2[0, 0])
        diff = float(a1[0] - a2[0])
        stat = diff / np.sqrt(var1 + var2) if var1 + var2 > 0 else 0.0
        df = float((var1 + var2) ** 2 / (var1 ** 2 / (len(y1) - 1) + var2 ** 2 / (len(y2) - 1))) if var1 + var2 > 0 else float("nan")
        p = float(2 * sps.t.sf(abs(stat), df))
        name, dist = "DeLong's test for two ROC curves (unpaired)", "t"
        details = {"AUROC 1": float(a1[0]), "AUROC 2": float(a2[0]), "difference": diff, "observations 1": len(y1),
                   "observations 2": len(y2), "paired": "no"}
        used = pd.concat([f1.add_suffix(" 1"), f2.add_suffix(" 2")], axis=1)
        names.append(_label(outcomes2, "outcomes 2"))
    prov = _provenance("ROC comparison", used, names, data, {"method": method, "direction": direction, "paired": outcomes2 is None,
                                                             **({"draws": draws} if method == "bootstrap" else {})},
                       seed=seed if method == "bootstrap" else None)
    return TestResult(name, "the two AUROCs are equal", float(stat), df, p, dist, details=details, provenance=prov)


def _holm(p: Sequence[float]) -> list[float]:
    """Holm's (1979) step-down adjustment of several p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[k]))
        adjusted[k] = running
    return adjusted.tolist()


@api("pymetrix:roc_compare")
def roc_compare(scores: Any, outcomes: Any, reference: str | None = None, contrast: Any = None,
                direction: Literal["above", "below", "auto"] = "above", method: Literal["delong", "bootstrap"] = "delong",
                partial: Any = None, draws: int = 2000, seed: int = 0, data: Any = None) -> TestResult:
    """Do several indicators (or models) scored on the same periods have the same AUROC? DeLong, DeLong and
    Clarke-Pearson's (1988) chi-square test of K correlated areas.

    ``scores``: a mapping of names to scores, or a list of series (names of ``data``'s series, with ``data``). With
    the areas theta and their covariance S (DeLong's, from the placements; or, ``method="bootstrap"``, the covariance
    of ``draws`` paired stratified bootstrap draws with ``seed``), a contrast matrix L gives the Wald statistic
    (L theta)' (L S L')^-1 (L theta), chi-square with rank(L) degrees of freedom. By default L compares each area with
    the ``reference`` (default: the first), so the null is that all K are equal (any full set of K - 1 contrasts gives
    the same statistic); ``contrast`` (rows of K weights summing to 0) tests other hypotheses. Each comparison with
    the reference is also given on its own (a normal statistic, as ``roc_test``) with Holm's (1979) adjustment for
    the K - 1 comparisons. ``partial`` (0.2, or (0, 0.2)) compares McClish-standardised partial AUCs instead, by the
    bootstrap only (as pROC). For two scores the statistic is the square of ``roc_test``'s."""
    if method not in ("delong", "bootstrap"):
        raise SpecificationError("method is 'delong' or 'bootstrap'")
    rng = _partial_range(partial)
    if rng is not None and method != "bootstrap":
        raise SpecificationError("partial AUCs are compared by the bootstrap (method='bootstrap'): DeLong's variance is for the whole "
                                 "area, as in pROC")
    if isinstance(scores, Mapping):
        items = {str(k): v for k, v in scores.items()}
    else:
        listed = [scores] if isinstance(scores, str) else list(scores)
        items = {}
        for k, v in enumerate(listed):
            items[_label(v, f"scores {k + 1}")] = v
    names = list(items)
    if len(names) < 2:
        raise SpecificationError("give at least two scores to compare (distinct names)")
    if "__outcomes__" in items:
        raise SpecificationError("'__outcomes__' is reserved")
    frame = _aligned({**items, "__outcomes__": outcomes}, data)
    y = _outcomes(frame["__outcomes__"].to_numpy())
    _both(y)
    ways = [_auto(frame[n].to_numpy(), y, direction) for n in names]
    signed = [frame[n].to_numpy() if w == "above" else -frame[n].to_numpy() for n, w in zip(names, ways)]
    if method == "delong":
        theta, cov = _delong_cov(signed, y)
    else:
        boot = _boot_areas(signed, y, rng, draws, seed)
        theta = np.array([_area(s, y, rng) for s in signed])
        cov = np.atleast_2d(np.cov(boot, rowvar=False))
    k = len(names)
    ref = names[0] if reference is None else reference
    if ref not in names:
        raise SpecificationError(f"the reference {ref!r} is not among the scores: {', '.join(names)}")
    r = names.index(ref)
    if contrast is None:
        L = np.array([np.eye(k)[j] - np.eye(k)[r] for j in range(k) if j != r])
    else:
        L = np.atleast_2d(np.asarray(contrast, float))
        if L.shape[1] != k:
            raise SpecificationError(f"each contrast has one weight per score ({k})")
        if not np.allclose(L.sum(axis=1), 0):
            raise SpecificationError("each contrast's weights sum to 0 (a difference of areas)")
    middle = L @ cov @ L.T
    df = int(np.linalg.matrix_rank(middle))
    if df == 0:
        raise SpecificationError("the contrasts have no variance: the scores rank the cases identically")
    gap = L @ theta
    stat = float(gap @ np.linalg.pinv(middle) @ gap)
    p = float(sps.chi2.sf(stat, df))
    word = "partial AUC (standardised)" if rng is not None else "AUROC"
    details: dict[str, Any] = {f"{word} {n}": float(t) for n, t in zip(names, theta)}
    others = [j for j in range(k) if j != r]
    zs, ps = [], []
    for j in others:
        var = float(cov[j, j] + cov[r, r] - 2 * cov[j, r])
        z = float((theta[j] - theta[r]) / np.sqrt(var)) if var > 0 else 0.0
        zs.append(z)
        ps.append(float(2 * sps.norm.sf(abs(z))))
    for j, z, pv, adj in zip(others, zs, ps, _holm(ps)):
        details[f"{names[j]} - {ref}: difference"] = float(theta[j] - theta[r])
        details[f"{names[j]} - {ref}: z"] = z
        details[f"{names[j]} - {ref}: p-value"] = pv
        details[f"{names[j]} - {ref}: p-value (Holm)"] = adj
    details.update({"reference": ref, "events": int(np.sum(y == 1)), "non-events": int(np.sum(y == 0))})
    if rng is not None:
        details["false-alarm rates"] = f"{rng[0]:g} to {rng[1]:g}"
    prov = _provenance("ROC comparison", frame, [*names, _label(outcomes, "outcomes")], data,
                       {"method": method, "direction": direction, "reference": ref, "contrast": None if contrast is None else L.tolist(),
                        **({"draws": draws} if method == "bootstrap" else {}), **({"partial": list(rng)} if rng is not None else {})},
                       seed=seed if method == "bootstrap" else None, resolved={"direction": dict(zip(names, ways))})
    what = "partial AUCs" if rng is not None else "AUROCs"
    title = (f"DeLong's test of {k} correlated {what}" if method == "delong" else f"Bootstrap test of {k} correlated {what}")
    null = f"the {k} {what} are equal" if contrast is None else "the contrasts of the areas are zero"
    return TestResult(title, null, stat, df, p, "chi-square", details=details, provenance=prov)


# -- event windows -----------------------------------------------------------------------------------------------------


def _window(horizon: Any) -> tuple[int, int]:
    if isinstance(horizon, (tuple, list)):
        first, last = (int(v) for v in horizon)
    else:
        first, last = (0, 0) if int(horizon) == 0 else (1, int(horizon))
    if first < 0 or last < first:
        raise SpecificationError("horizon is a number of periods (8: an event in the next 8), or (first, last), e.g. (5, 12)")
    return first, last


def _one_entity(e: pd.Series, first: int, last: int, post: int, exclude_events: bool, censor: bool) -> pd.DataFrame:
    """The windows of one entity's event series, its rows in time order and evenly spaced."""
    v = e.to_numpy(float)
    n = len(v)
    known = ~np.isnan(v)
    on = known & (v == 1)
    prev = np.concatenate([[np.nan], v[:-1]])
    onset = on & ~(prev == 1)
    labels = np.array([str(i) for i in e.index], dtype=object)
    next_onset = np.full(n, -1)
    upcoming = -1
    for t in range(n - 1, -1, -1):  # the next onset strictly after t
        next_onset[t] = upcoming
        if onset[t]:
            upcoming = t
    dist = np.where(next_onset >= 0, next_onset - np.arange(n), -1)
    status = np.full(n, "calm", dtype=object)
    if first == 0 and last == 0:  # the events themselves are the target
        target = on.astype(float)
        status[on] = "event"
        status[~known] = "unknown"
        include = known.copy()
        return pd.DataFrame({"event": v, "onset": onset.astype(int), "target": np.where(known, target, np.nan), "include": include,
                             "status": status, "periods to event": np.where(on, 0, np.nan), "next event": np.where(on, labels, None)},
                            index=e.index)
    pre = (dist >= first) & (dist <= last)
    too_close = (dist >= 1) & (dist < first)
    after = np.zeros(n, bool)
    if post > 0:
        since = np.full(n, np.inf)
        last_on = -np.inf
        for t in range(n):
            if on[t]:
                last_on = t
            elif t - last_on <= post:
                since[t] = t - last_on
        after = np.isfinite(since)
    unknown = ~known
    if censor:  # the window runs past the data, or through missing values, with no event seen
        for t in range(n):
            if not on[t] and not 1 <= dist[t] <= last:  # an event seen in the window settles it
                window = v[t + 1:t + last + 1]
                if len(window) < last or np.isnan(window).any():
                    unknown[t] = True
    status[too_close] = "too close"
    status[unknown] = "unknown"
    status[after] = "post-event"
    status[pre] = "pre-event"  # a period after one event and before the next is pre-event
    status[on] = "event"
    status[~known] = "unknown"
    include = (status == "calm") | (status == "pre-event") | ((status == "event") & (not exclude_events))
    target = np.where(status == "pre-event", 1.0, 0.0)
    target[~known] = np.nan
    return pd.DataFrame({"event": v, "onset": onset.astype(int), "target": target, "include": include, "status": status,
                         "periods to event": np.where(pre, dist, np.nan),
                         "next event": np.where(pre, labels[np.maximum(next_onset, 0)], None)}, index=e.index)


def _regular(e: pd.Series) -> tuple[pd.Series, pd.Index]:
    """The series on an unbroken calendar from its first period to its last (missing where it had no row), and its
    own index to return to."""
    e = e.sort_index()
    idx = e.index
    if isinstance(idx, pd.PeriodIndex) and len(idx):
        full = pd.period_range(idx.min(), idx.max(), freq=idx.freq)
        return e.reindex(full), idx
    return e, idx


@api("pymetrix:event_windows")
def event_windows(events: Any, horizon: Any = 8, post: int = 0, exclude_events: bool = True, censor: bool = True, data: Any = None) -> pd.DataFrame:
    """The early-warning target and evaluation sample from a 0/1 event series (1 in every period of a crisis).

    A frame with, for each period: ``event``; ``onset`` (1 in an event's first period); ``target``, 1 when an event
    starts within ``horizon`` periods (8: in the next 8; (5, 12): between 5 and 12 ahead, the periods closer than 5
    left out as "too close"; 0: the events themselves); ``include``, whether to evaluate the period; ``status``
    (pre-event, calm, event, post-event, too close, unknown); ``periods to event``; and ``next event``, the period the
    coming event starts. Events' own periods are left out unless ``exclude_events=False``, and the ``post`` periods
    after each event ends (Bussiere and Fratzscher's post-crisis bias); a period after one event and before the next
    is pre-event. ``censor``: a period whose window runs past the data (or through missing values) without an event
    is unknown, so left out. Panel data (entity x period) get windows per entity. With ``data``, ``events`` names its
    series."""
    if post < 0:
        raise SpecificationError("post is a number of periods, 0 or more")
    first, last = _window(horizon)
    e = _named(events, data, "event")
    if not isinstance(e, pd.Series):
        e = pd.Series(e, name="event")
    values = e.dropna().to_numpy()
    if not set(np.unique(values)) <= {0.0, 1.0}:
        raise SpecificationError("events must be 0 or 1 (1 in every period of an event)")
    if isinstance(e.index, pd.MultiIndex):
        parts = []
        for _, g in e.groupby(level=list(range(e.index.nlevels - 1)), sort=False):
            inner = g.droplevel(list(range(e.index.nlevels - 1)))
            regular, own = _regular(inner)
            w = _one_entity(regular.astype(float), first, last, int(post), exclude_events, censor).reindex(own)
            w.index = g.sort_index().index
            parts.append(w)
        out = pd.concat(parts).reindex(e.index)
    else:
        regular, own = _regular(e)
        out = _one_entity(regular.astype(float), first, last, int(post), exclude_events, censor).reindex(own).reindex(e.index)
    out["include"] = out["include"].astype(bool)
    out["onset"] = out["onset"].astype(int)
    return out


# -- many indicators ---------------------------------------------------------------------------------------------------


def _leads(signal: pd.Series, windows: pd.DataFrame) -> pd.DataFrame:
    """Each event: whether a signal came in its pre-event window, the first such signal and the lead time."""
    w = windows.loc[windows["target"] == 1]
    entity = (w.index.droplevel(-1).to_flat_index().astype(str) if isinstance(w.index, pd.MultiIndex) else pd.Index([""] * len(w)))
    rows = []
    frame = pd.DataFrame({"entity": np.asarray(entity), "event": w["next event"].to_numpy(), "periods": w["periods to event"].to_numpy(),
                          "signal": signal.reindex(w.index).to_numpy(), "period": [str(i[-1] if isinstance(i, tuple) else i) for i in w.index]})
    for (ent, ev), g in frame.groupby(["entity", "event"], sort=False):
        seen = g.loc[g["signal"].notna()]
        fired = seen.loc[seen["signal"] == 1]
        first = fired.loc[fired["periods"].idxmax()] if len(fired) else None
        rows.append({"entity": ent, "event starts": ev, "assessed": bool(len(seen)), "called": bool(len(fired)),
                     "first signal": first["period"] if first is not None else "",
                     "lead time": float(first["periods"]) if first is not None else float("nan"), "signals in window": int(len(fired))})
    cols = ["entity", "event starts", "assessed", "called", "first signal", "lead time", "signals in window"]
    return pd.DataFrame(rows, columns=cols)


@dataclass(frozen=True, eq=False)
class EarlyWarning:
    """Candidate early-warning indicators, each judged by how well it signals the coming events: ``ranking`` (one row per
    indicator, best AUROC first: direction, sample, AUROC with its interval and DeLong p-value against the best, the
    chosen threshold, hit and false-alarm rates, noise-to-signal ratio, usefulness, share of events called and average
    lead time); for each indicator its ``rocs``, ``thresholds`` (a ``ThresholdChoice``) and ``leads`` (each event:
    called or not, first signal, lead time); ``windows``, the event windows (``event_windows``); ``data`` the series
    evaluated; and the settings."""

    ranking: pd.DataFrame
    rocs: Mapping[str, ROCAnalysis]
    thresholds: Mapping[str, ThresholdChoice]
    leads: Mapping[str, pd.DataFrame]
    windows: pd.DataFrame
    data: pd.DataFrame
    events: str
    horizon: Any
    post: int
    criterion: str
    mu: float
    alpha: float
    method: str
    provenance: Any = None

    @property
    def indicators(self) -> list[str]:
        """The indicators, best AUROC first."""
        return list(self.ranking.index)

    @property
    def best(self) -> str:
        return self.indicators[0]

    def classification(self, indicator: str | None = None, alpha: float | None = None) -> ClassificationTable:
        """The classification table of ``indicator`` (default the best) at its chosen threshold."""
        return self.thresholds[self._name(indicator)].classification(self.alpha if alpha is None else alpha)

    def compare(self, first: str, second: str, method: Literal["delong", "bootstrap"] = "delong", draws: int = 2000, seed: int = 0) -> TestResult:
        """DeLong's paired test of two indicators' AUROCs, on the periods both are observed."""
        rows = self.windows["include"] & self.data[first].notna() & self.data[second].notna()
        sub = self.data.loc[rows]
        d1, d2 = self.rocs[first].direction, self.rocs[second].direction
        return roc_test(sub[first] if d1 == "above" else -sub[first], sub[second] if d2 == "above" else -sub[second],
                        self.windows.loc[rows, "target"], method=method, draws=draws, seed=seed)

    def _name(self, indicator: str | None) -> str:
        name = self.best if indicator is None else indicator
        if name not in self.rocs:
            raise SpecificationError(f"{name!r} is not among the indicators: {', '.join(self.indicators)}")
        return name

    def table(self) -> Table:
        from ..output import Table

        cover = f"{1 - self.alpha:.0%}"
        frame = self.ranking.rename(columns={"AUROC lower": f"AUROC {cover} lower", "AUROC upper": f"AUROC {cover} upper"})
        h = self.horizon
        window = f"{h[0]} to {h[1]} periods" if isinstance(h, (tuple, list)) else ("the event itself" if h == 0 else f"{h} periods")
        t = Table.from_frame(frame, title=f"Early-warning indicators of {self.events}",
                                notes=(f"Target: an event starting within {window}; the events' own periods" + (f" and the {self.post} after" if self.post else "")
                                       + " left out. Threshold by " + _CRITERION_WORDS[self.criterion] + f", mu = {self.mu:g}. AUROC intervals: "
                                       + ("DeLong." if self.method == "delong" else "bootstrap.") + " p-value: DeLong's paired test against the best, "
                                       "on the periods both are observed. Lead time: periods from the first signal in the window to the event."))
        return Table(t.columns, t.rows, t.index, t.title, t.notes, "indicator")

    def summary(self) -> Table:
        return self.table()

    def leads_table(self, indicator: str | None = None) -> Table:
        from ..output import Table

        name = self._name(indicator)
        return Table.from_frame(self.leads[name].set_index("event starts"), title=f"Events and signals: {name}",
                                notes=("Called: at least one signal in the event's pre-event window. Assessed: the indicator is "
                                       "observed in the window.",))

    def windows_table(self) -> Table:
        from ..output import Table

        frame = self.windows.copy()
        frame.index = [" ".join(map(str, i)) if isinstance(i, tuple) else str(i) for i in frame.index]
        return Table.from_frame(frame, title="Event windows")

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from ..views import _views_to_frame

            return _views_to_frame(self, view)
        return self.ranking.copy()

    def roc_plot(self, indicators: Sequence[str] | None = None) -> Figure:
        """The ROC curves of two indicators (default the two best), each with its chosen threshold marked."""
        names = list(indicators) if indicators is not None else self.indicators[:2]
        first = self._name(names[0])
        second = self._name(names[1]) if len(names) > 1 else None
        return self.rocs[first].plot(self.rocs[second] if second else None, self.thresholds[first].threshold,
                                     self.thresholds[second].threshold if second else None)

    plot = roc_plot

    def threshold_plot(self, indicator: str | None = None) -> Figure:
        """Hit rate, specificity and relative usefulness against the threshold (default the best indicator)."""
        return self.thresholds[self._name(indicator)].plot()

    def signal_plot(self, indicator: str | None = None, entity: Any = None) -> Figure:
        """The indicator over time with its threshold, the events shaded and the pre-event windows as a band; in a
        panel, for one ``entity`` (default the first with an event)."""
        from ..figures import Band, Figure, Line, Panel, Rule, shade_spans

        name = self._name(indicator)
        x, w = self.data[name], self.windows
        title = f"{name}: signals and events"
        if isinstance(x.index, pd.MultiIndex):
            entities = x.index.droplevel(-1).unique()
            if entity is None:
                hit = w.loc[w["onset"] == 1]
                entity = hit.index.droplevel(-1)[0] if len(hit) else entities[0]
            try:
                x, w = (x.xs(entity, level=0), w.xs(entity, level=0)) if x.index.nlevels == 2 else (x.loc[entity], w.loc[entity])
            except KeyError:
                raise SpecificationError(f"no entity {entity!r} in the data") from None
            title += f" ({entity})"
        x = x.sort_index()
        w = w.reindex(x.index)
        thr = self.thresholds[name].threshold
        lo, hi = float(np.nanmin(x.to_numpy())), float(np.nanmax(x.to_numpy()))
        pre = (w["status"] == "pre-event").to_numpy()
        band = Band(pd.Series(np.where(pre, lo, np.nan), index=x.index), pd.Series(np.where(pre, hi, np.nan), index=x.index),
                    "pre-event window", "#E69F00", alpha=0.25, step=True)
        layers = (band, Line(x.rename(name), name, "#0072B2"), Rule(thr, style="--", color="#D55E00"))
        events = pd.Series((w["event"] == 1).astype(float).to_numpy(), index=x.index, name="event")
        shade = shade_spans(events) if isinstance(x.index, pd.PeriodIndex) and events.any() else ()
        way = "at or above" if self.thresholds[name].direction == "above" else "at or below"
        return Figure((Panel(layers, legend_loc="above"),), title=title, shade=shade,
                      footnote=f"Dashed: the threshold, {thr:g} (signal {way}); grey: the events; orange: the pre-event windows.")

    def __repr__(self) -> str:
        return f"<EarlyWarning: {len(self.ranking)} indicators of {self.events}; best {self.best} (AUROC {self.rocs[self.best].auc:.3f})>"

    def _repr_html_(self) -> str:
        return self.table()._repr_html_()


@api("pymetrix:early_warning")
def early_warning(data: Any, indicators: Sequence[str], events: str, horizon: Any = 8, post: int = 0, exclude_events: bool = True,
                  direction: Any = "auto", criterion: Literal["usefulness", "youden", "noise_to_signal"] = "usefulness", mu: float = 0.5,
                  cost_ratio: float | None = None, loss: Literal["sarlin", "alessi_detken"] = "sarlin", min_signals: float | int | None = None,
                  alpha: float = 0.05, method: Literal["delong", "bootstrap"] = "delong", draws: int = 2000, seed: int = 0,
                  resample: Literal["stratified", "cluster", "block"] = "stratified", block: int | None = None,
                  sort: Literal["auroc", "usefulness", "noise_to_signal"] = "auroc") -> EarlyWarning:
    """Evaluate many candidate early-warning indicators of the 0/1 series ``events`` (1 in every period of a crisis) at
    once, and rank them.

    The target is an event starting within ``horizon`` periods (``event_windows``, with ``post`` periods after each
    event and, by default, the events themselves left out; ``horizon=0``: the events themselves). For each indicator,
    on the periods it is observed: its direction (``"auto"``, ``"above"``, ``"below"``, or a mapping by indicator, the
    rest auto), its AUROC with an interval at 1 - ``alpha`` (``roc_analysis``: DeLong or a bootstrap, ``draws`` and
    ``seed``) and DeLong's paired test against the best, the threshold ``choose_threshold`` picks (``criterion``,
    ``mu`` or ``cost_ratio``, ``loss``, ``min_signals``) with its hit rate, false-alarm rate, noise-to-signal ratio
    and usefulness, and from its signals the share of events called (a signal in the pre-event window) and the
    average lead time (periods from the first signal to the event). Sorted by AUROC, usefulness or noise-to-signal.
    A model's fitted probability (a logit of the target on several indicators) is evaluated as one more indicator."""
    frame_all = _frame_of(data)
    names = list(dict.fromkeys([indicators] if isinstance(indicators, str) else indicators))
    if not names:
        raise SpecificationError("give at least one indicator")
    missing = [n for n in [*names, events] if n not in frame_all.columns]
    if missing:
        raise SpecificationError(f"no series {', '.join(map(repr, missing))} in the data")
    if criterion not in CRITERIA:
        raise SpecificationError(f"criterion is one of {', '.join(CRITERIA)}")
    if sort not in ("auroc", "usefulness", "noise_to_signal"):
        raise SpecificationError("sort is 'auroc', 'usefulness' or 'noise_to_signal'")
    _check_loss(loss)
    m = _mu(mu, cost_ratio)
    ways = {n: (direction.get(n, "auto") if isinstance(direction, Mapping) else direction) for n in names}
    for w in ways.values():
        _direction(w)
    windows = event_windows(frame_all[events], horizon=horizon, post=post, exclude_events=exclude_events)
    values = frame_all[names].astype(float)
    rocs, choices, leads, rows = {}, {}, {}, {}
    used_any = pd.Series(False, index=frame_all.index)
    for n in names:
        keep = windows["include"] & values[n].notna() & windows["target"].notna()
        sub = values.loc[keep, n]
        y = windows.loc[keep, "target"].to_numpy(float)
        if not (np.any(y == 1) and np.any(y == 0)):
            raise SpecificationError(f"{n}: its sample needs both pre-event and calm periods")
        used_any |= keep
        s = sub.to_numpy()
        way = _auto(s, y, ways[n])
        signed = s if way == "above" else -s
        roc = _roc(signed, y, sub.index, alpha, method, draws, seed, resample, None, block, None, way, n, sub.to_frame())
        g = _trade_off(s, y, way, m, loss)
        need = _min_count(min_signals, criterion, len(s))
        k = _pick(g, criterion, need)
        thr = float(g["threshold"].iloc[k])
        choice = ThresholdChoice(thr, criterion, way, m, loss, need, g, n, alpha)
        sig = pd.Series(np.where(values[n].isna(), np.nan, _signal(values[n].to_numpy(), thr, way).astype(float)), index=values.index)
        lead = _leads(sig, windows)
        rocs[n], choices[n], leads[n] = roc, choice, lead
        r = g.iloc[k]
        assessed = lead.loc[lead["assessed"]]
        rows[n] = {"direction": way, "observations": len(s), "pre-event periods": int(y.sum()), "events": int(len(assessed)),
                   "AUROC": roc.auc, "AUROC lower": roc.lower, "AUROC upper": roc.upper, "threshold": thr, "hit rate": r["hit rate"],
                   "false-alarm rate": r["false-alarm rate"], "noise-to-signal": r["noise-to-signal"],
                   "absolute usefulness": r["absolute usefulness"], "relative usefulness": r["relative usefulness"],
                   "events called": int(assessed["called"].sum()), "share called": float(assessed["called"].mean()) if len(assessed) else float("nan"),
                   "average lead time": float(assessed.loc[assessed["called"], "lead time"].mean()) if assessed["called"].any() else float("nan")}
    ranking = pd.DataFrame.from_dict(rows, orient="index")
    key = {"auroc": ("AUROC", False), "usefulness": ("absolute usefulness", False), "noise_to_signal": ("noise-to-signal", True)}[sort]
    ranking = ranking.sort_values(key[0], ascending=key[1], kind="stable")
    best = str(ranking.index[0])
    pvals = []
    for n in ranking.index:
        if n == best:
            pvals.append(float("nan"))
            continue
        rows_both = windows["include"] & values[n].notna() & values[best].notna()
        yb = windows.loc[rows_both, "target"].to_numpy(float)
        if not (np.any(yb == 1) and np.any(yb == 0)):
            pvals.append(float("nan"))
            continue
        sb = values.loc[rows_both, best].to_numpy() * (1 if rocs[best].direction == "above" else -1)
        sn = values.loc[rows_both, n].to_numpy() * (1 if rocs[n].direction == "above" else -1)
        aucs, cov = _delong_cov([sb, sn], yb)
        var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
        pvals.append(float(2 * sps.norm.sf(abs((aucs[0] - aucs[1]) / np.sqrt(var)))) if var > 0 else 1.0)
    ranking.insert(ranking.columns.get_loc("AUROC upper") + 1, "p-value against the best", pvals)
    used = pd.concat([values, frame_all[[events]], windows[["target"]]], axis=1).loc[used_any]
    method_record = {"type": "early-warning evaluation", "horizon": list(horizon) if isinstance(horizon, (tuple, list)) else horizon, "post": post,
                     "exclude_events": exclude_events, "direction": dict(direction) if isinstance(direction, Mapping) else direction,
                     "criterion": criterion, "mu": m, "loss": loss, "min_signals": min_signals, "alpha": alpha, "method": method, "sort": sort,
                     **({"draws": draws, "resample": resample, "block": block} if method == "bootstrap" else {})}
    prov = _provenance("early warning", used, [*names, events], data, method_record, seed=seed if method == "bootstrap" else None,
                       dropped=int((~used_any).sum()),
                       resolved={"direction": {n: rocs[n].direction for n in names}, "thresholds": {n: choices[n].threshold for n in names},
                                 "min_signals": {n: choices[n].min_signals for n in names}})
    rocs = {n: _with(r, provenance=prov) for n, r in rocs.items()}  # each indicator's parts come from the same evaluation
    choices = {n: _with(c, provenance=prov) for n, c in choices.items()}
    return EarlyWarning(ranking, rocs, choices, leads, windows, values, events, horizon, int(post), criterion, m, alpha, method, prov)
