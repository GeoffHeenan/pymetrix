"""A settings search for a machine-learning method: every combination of a grid of settings judged by the same
expanding-window cross-validation, the best one refitted on the whole sample.

    tuned = tune_learner("dlog(c) ~ dlog(y) + dlog(c)[-1]", data, RandomForest(seed=1), {"min_leaf": [2, 5, 10], "max_features": [0.3, 0.6]})
    tuned.summary()        # each combination's cross-validated error, best first
    tuned.fit              # the chosen settings, fitted on every period (a FittedLearner)
    tune_learner("recession ~ spread[-1] + pmi[-1]", data, GradientBoostingClassifier(), {"depth": [1, 2, 3]}, score="brier")

Every candidate is fitted exactly as ``Equation(formula).fit(data, method=candidate)`` would fit it: the same
``folds`` expanding windows (each trained on the periods before it and scored on its own later periods), the same
seed, so the cross-validated error in the table is the one that candidate's own summary gives. Regression learners
are ranked by the cross-validated RMSE; classifiers by the log loss (default), the Brier score or the ROC area.

The chosen error is optimistic: it is the smallest of several noisy estimates, so it understates the error of the
chosen settings on new periods, the more so the larger the grid. Judge a tuned learner on periods the search did
not see (``backtest``, or a sample held back with ``span``).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from ._api import api
from .errors import SpecificationError
from .output import Table

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["LearnerTuning", "tune_learner"]

MAX_CANDIDATES = 500
_SCORES = {"rmse": ("cross-validated RMSE", "min"), "log_loss": ("cross-validated log loss", "min"),
           "brier": ("cross-validated Brier score", "min"), "auc": ("cross-validated ROC area", "max")}


@dataclass(frozen=True, eq=False)
class LearnerTuning:
    """A settings search: each combination's cross-validated scores, the one chosen, and its fit on the whole sample."""

    results: pd.DataFrame  # one row per combination: its settings, then its cross-validated scores, and its rank
    best: dict[str, Any]  # the chosen combination's settings
    method: Any  # the chosen settings, as the method
    fit: Any = field(repr=False)  # the chosen settings fitted on every period of the sample
    score: str = "rmse"
    grid: dict[str, list[Any]] = field(default_factory=dict)
    title: str = ""
    provenance: Any = field(default=None, repr=False)

    stage = "estimate"

    @property
    def column(self) -> str:
        return _SCORES[self.score][0]

    def table(self) -> Table:
        """Every combination, best first."""
        frame = self.results.sort_values("rank", kind="stable").set_index("rank")
        return Table(list(frame.columns), [list(row) for row in frame.astype(object).itertuples(index=False, name=None)],
                     index=[str(i) for i in frame.index], index_name="rank", title=f"Settings search: {self.title}", notes=self._notes())

    def summary(self) -> Table:
        return self.table()

    def _notes(self) -> tuple[str, ...]:
        chosen = ", ".join(f"{k}={v!r}" for k, v in self.best.items())
        how = "smallest" if _SCORES[self.score][1] == "min" else "largest"
        folds = getattr(self.method, "folds", None)
        seed = getattr(self.method, "seed", None)
        return (f"{len(self.results)} combinations of {', '.join(self.grid)}, each judged on the same {folds} expanding windows"
                + (f" with seed {seed}" if seed is not None else "") + f"; ranked by the {how} {self.column}.",
                f"Chosen: {chosen}, refitted on every period of the sample (the fit).",
                "The chosen error is the best of several noisy estimates, so it understates the error on new periods: "
                "judge the tuned learner on periods the search did not see.")

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.results

    def plot(self) -> Any:
        from .figures import Bars, Figure, Panel

        frame = self.results.sort_values("rank", kind="stable", ascending=False)
        labels = [", ".join(f"{k}={row[k]}" for k in self.grid) for _, row in frame.iterrows()]
        bars = pd.Series(frame[self.column].to_numpy(float), index=labels)
        return Figure((Panel((Bars(bars, self.column, horizontal=True),), title=f"{self.column} by settings", legend=False),),
                      title=f"Settings search: {self.title}")

    def __repr__(self) -> str:
        value = float(self.results.loc[self.results["rank"] == 1, self.column].iloc[0])
        return f"<LearnerTuning {type(self.method).__name__}: {len(self.results)} combinations, best {self.column} {value:.4g}>"


def _candidates(method: Any, grid: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(grid, dict) or not grid:
        raise SpecificationError("give the grid as settings and their values to try, e.g. {'min_leaf': [2, 5, 10]}")
    names = {f.name for f in fields(method) if f.init}
    unknown = [k for k in grid if k not in names]
    if unknown:
        raise SpecificationError(f"{type(method).__name__} has no setting {', '.join(map(repr, unknown))}; its settings: {', '.join(sorted(names))}")
    if "folds" in grid:
        raise SpecificationError("folds sets the windows every combination is judged on: set it on the method, not in the grid")
    values = {k: list(v) if isinstance(v, (list, tuple, range, np.ndarray)) else [v] for k, v in grid.items()}
    if any(not v for v in values.values()):
        raise SpecificationError("each setting in the grid needs at least one value")
    combos = [dict(zip(values, combo)) for combo in itertools.product(*values.values())]
    if len(combos) > MAX_CANDIDATES:
        raise SpecificationError(f"{len(combos)} combinations: at most {MAX_CANDIDATES}; search a smaller grid")
    return combos


@api("pymetrix:tune_learner")
def tune_learner(formula: Any, data: Dataset, method: Any, grid: dict[str, Any], span: tuple[Any, Any] | None = None,
                 where: str | None = None, score: Literal["auto", "rmse", "log_loss", "brier", "auc"] = "auto") -> LearnerTuning:
    """Fit ``method`` with every combination of the settings in ``grid`` (each setting's values to try), judge each by
    its expanding-window cross-validation (the method's ``folds`` and ``seed``, the same for every combination), and
    refit the best on the whole sample. ``formula`` is the equation (text or an ``Equation``); ``span`` and ``where``
    choose the sample as for ``Equation.fit``. ``score``: ``"rmse"`` for a regression learner (``"auto"``), and for a
    classifier ``"log_loss"`` (``"auto"``), ``"brier"`` or ``"auc"`` (largest best). Returns a ``LearnerTuning``."""
    from .estimation.equation import Equation
    from .ext.classifiers import FittedClassifier

    eq = Equation(formula) if isinstance(formula, str) else formula
    kind = getattr(method, "kind", "")
    if kind not in ("learner", "classifier") or not hasattr(method, "_model"):
        raise SpecificationError(f"the settings search is for machine-learning methods (random forests, boosted trees, classifiers, ...), "
                                 f"not {type(method).__name__}")
    classify = kind == "classifier"
    score = ("log_loss" if classify else "rmse") if score == "auto" else score
    if score not in _SCORES or (score == "rmse") == classify:
        allowed = "'log_loss', 'brier' or 'auc'" if classify else "'rmse'"
        raise SpecificationError(f"a {'classifier' if classify else 'regression learner'} is ranked by {allowed}, not {score!r}")
    combos = _candidates(method, grid)
    rows, fits = [], []
    for combo in combos:
        candidate = replace(method, **combo)
        fit = eq.fit(data, span=span, where=where, method=candidate)
        if classify:
            assert isinstance(fit, FittedClassifier)
            s = fit.scores_of("cv")
            values = {"cross-validated log loss": s["log_loss"], "cross-validated Brier score": s["brier"],
                      "cross-validated ROC area": s["auc"], "cross-validated accuracy": s["accuracy"], "in-sample log loss": fit.scores_of("in-sample")["log_loss"]}
        else:
            st = fit.stats
            values = {"cross-validated RMSE": st["cv_rmse"], "cross-validated R-squared": st["cv_r2"], "in-sample RMSE": st["rmse"]}
        rows.append({**combo, **values})
        fits.append(fit)
    results = pd.DataFrame(rows)
    results.index.name = "combination"  # one row per combination, in the grid's order
    column, way = _SCORES[score]
    key = results[column].to_numpy(float)
    key = np.where(np.isnan(key), np.inf, key if way == "min" else -key)
    order = np.argsort(key, kind="stable")
    rank = np.empty(len(order), int)
    rank[order] = np.arange(1, len(order) + 1)
    results.insert(0, "rank", rank)
    best_at = int(order[0])
    if not np.isfinite(key[best_at]):
        raise SpecificationError(f"no combination has a {column}")
    best = combos[best_at]
    chosen = fits[best_at]
    title = f"{eq.text}, {getattr(method, 'label', type(method).__name__)}"
    return LearnerTuning(results, best, chosen.method, chosen, score, {k: list(v) if isinstance(v, (list, tuple, range, np.ndarray)) else [v]
                                                                       for k, v in grid.items()}, title, _provenance(chosen, grid, score, len(combos), best))


def _provenance(fit: Any, grid: dict[str, Any], score: str, n: int, best: dict[str, Any]) -> Any:
    """The chosen fit's provenance, with the search (grid, score, combinations, the choice) under its method."""
    from ._capture import derived_provenance

    def plain(v: Any) -> Any:
        return v.item() if isinstance(v, np.generic) else v

    return derived_provenance(getattr(fit, "provenance", None), tuning={
        "grid": {k: [plain(x) for x in (v if isinstance(v, (list, tuple, range, np.ndarray)) else [v])] for k, v in grid.items()},
        "score": score, "combinations": n, "chosen": {k: plain(v) for k, v in best.items()}})
