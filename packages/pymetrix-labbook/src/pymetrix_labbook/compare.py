"""Comparing two runs of an analysis (a replay and the original, or a run in another environment), criterion by
criterion.

``compare_runs(a, b, tolerance=1e-8)`` takes two projects (replayed by opening them), two sessions, or two ``Run``
records, and keeps apart what is often run together:

- **fingerprints**: the lab book's internal fingerprints of each fit (coefficients, uncertainty and sample);
- **samples**: the exact sample membership, naming each outcome period dropped or added ("1960Q2 dropped");
- **estimates**: coefficients and their uncertainty (the covariance, else the standard errors), identical,
  numerically equivalent within the stated absolute ``tolerance``, or different;
- **files**: the bytes of the files read (each dataset's source, by the SHA-256 recorded at import) and of any files
  given (an exported design or table);
- **stages**: which stages ran: ``ran``, ``replayed from the archived design`` (a project opened: its steps replayed on
  the data archived in it), ``did not run``, or ``blocked: <reason>`` (a preparation run outside PyMetrix that
  stopped; ``blocked_reason`` words an exception);
- **environment**: what differs between the two environments, as context.

``Comparison.summary`` puts them in one line, under the tolerance: "same sample, numerically equivalent results,
different input bytes"; "different sample (1960Q2 dropped), different results, same input bytes"; "Preparation
blocked: Pandas missing; estimation from raw did not run". It compares; it does not judge which run is right.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["ARCHIVED", "Comparison", "Run", "blocked_reason", "compare_runs", "run_of"]

ARCHIVED = "replayed from the archived design"
_NAMES = {"numpy": "NumPy", "pandas": "Pandas", "scipy": "SciPy", "statsmodels": "statsmodels", "pymetrix": "pymetrix"}


def blocked_reason(error: BaseException | str) -> str:
    """Why a stage could not run, in a few words: "Pandas missing" for ``ModuleNotFoundError: No module named
    'pandas'``; otherwise the error's message."""
    if isinstance(error, ModuleNotFoundError) and error.name:
        top = error.name.split(".")[0]
        return f"{_NAMES.get(top, top)} missing"
    return str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__


@dataclass
class Run:
    """One run, as ``compare_runs`` compares it: ``fits`` (name -> terms, coefficients, standard errors, covariance,
    the periods used and the lab book's fingerprint parts), ``files`` (name -> SHA-256 of its bytes: each dataset's
    source as imported, and files given), ``stages`` (stage -> what happened) and ``environment``."""

    label: str
    fits: dict[str, dict[str, Any]] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)
    stages: dict[str, str] = field(default_factory=dict)
    environment: dict[str, Any] | None = None


def _periods(obj: Any) -> list[str] | None:
    """The periods a fit used: its residuals' index, else its runs of periods expanded (quarterly, monthly, annual)."""
    resid = getattr(obj, "resid", None)
    index = getattr(resid, "index", None)
    if index is not None and len(index):
        return [str(p) for p in index]
    rows = getattr(getattr(obj, "provenance", None), "rows", None)
    if not isinstance(rows, list):
        return None
    import pandas as pd

    out: list[str] = []
    try:
        for start, end in rows:
            first, last = pd.Period(str(start)), pd.Period(str(end))
            if first.freqstr[0] not in "QMAY":
                return None
            out += [str(p) for p in pd.period_range(first, last)]
    except (TypeError, ValueError):
        return None
    return out


def _fit(obj: Any) -> dict[str, Any] | None:
    import numpy as np

    from .recorder import fingerprint, fingerprint_parts

    params = getattr(obj, "params", None)
    names, values = getattr(params, "names", None), getattr(params, "values", None)
    if names is None or values is None:
        return None
    try:
        coef = [float(v) for v in np.ravel(np.asarray(values, dtype=float))]
    except (TypeError, ValueError):
        return None
    out: dict[str, Any] = {"terms": [str(n) for n in names], "coef": coef, "parts": fingerprint_parts(obj),
                           "fingerprint": fingerprint(obj), "nobs": getattr(getattr(obj, "provenance", None), "nobs", None),
                           "periods": _periods(obj)}
    for label in ("cov", "se"):
        value = getattr(params, label, None)
        value = getattr(value, "values", value)
        if value is not None:
            try:
                out[label] = np.asarray(value, dtype=float).tolist()
            except (TypeError, ValueError):
                pass
    return out


def _sha256(path: str | Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run_of(source: Any, label: str = "", stages: Mapping[str, Any] | None = None,
           files: Mapping[str, str | Path] | None = None, trust: bool | None = None) -> Run:
    """A ``Run`` from a session (its stages: ``estimation`` "ran") or a project file (opened, which replays its steps
    on the data archived in it: ``estimation`` "replayed from the archived design"). ``stages`` adds or overrides
    stages (an exception is worded by ``blocked_reason``, as "blocked: …"); ``files``: other files to compare by their
    bytes (name -> path)."""
    from pymetrix import Dataset

    from .environment import current_environment

    if isinstance(source, Run):
        return source
    if isinstance(source, (str, Path)):
        from pymetrix.commands import load_project

        session = load_project(source, trust=trust)
        run = Run(label or Path(source).name, stages={"estimation": ARCHIVED})
    else:
        session = source
        run = Run(label or "session", stages={"estimation": "ran"})
    for name, obj in session.objects.items():
        if isinstance(obj, Dataset):
            vintage = dict(getattr(obj.meta, "vintage", None) or {})
            if vintage.get("sha256"):
                run.files[f"input {name}"] = str(vintage["sha256"])  # the bytes of the file it was imported from
            continue
        fit = _fit(obj)
        if fit is not None:
            run.fits[name] = fit
    for name, path in (files or {}).items():
        run.files[name] = _sha256(path) if Path(path).is_file() else "missing"
    for stage, what in (stages or {}).items():
        run.stages[stage] = f"blocked: {blocked_reason(what)}" if isinstance(what, BaseException) else str(what)
    run.environment = current_environment(distributions=False)
    return run


def _membership(a: list[str] | None, b: list[str] | None, na: Any, nb: Any) -> tuple[bool | None, str]:
    if a is None or b is None:
        if na is not None and na == nb:
            return None, f"N {na} in both; exact membership not available"
        return (False if na is not None and nb is not None else None), f"N {na} → {nb}; exact membership not available"
    dropped = [p for p in a if p not in set(b)]
    added = [p for p in b if p not in set(a)]
    if not dropped and not added:
        return True, f"same membership (N {len(a)})"

    def listed(periods: list[str], what: str) -> str:
        shown = ", ".join(periods[:8]) + (f" and {len(periods) - 8} more" if len(periods) > 8 else "")
        return f"{shown} {what}"

    parts = [listed(dropped, "dropped")] if dropped else []
    parts += [listed(added, "added")] if added else []
    return False, "; ".join(parts) + f" (N {len(a)} → {len(b)})"


def _max_diff(a: Any, b: Any) -> float | None:
    import numpy as np

    try:
        x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    except (TypeError, ValueError):
        return None
    if x.shape != y.shape:
        return None
    if x.size == 0:
        return 0.0
    both_nan = np.isnan(x) & np.isnan(y)
    return float(np.max(np.where(both_nan, 0.0, np.abs(x - y))))


@dataclass
class Comparison:
    """What ``compare_runs`` found, criterion by criterion (see the module docstring)."""

    a: str
    b: str
    tolerance: float
    fingerprints: dict[str, str] = field(default_factory=dict)  # fit -> "same", "differ", "only in <label>"
    samples: dict[str, str] = field(default_factory=dict)  # fit -> "same membership (N 198)", "1960Q2 dropped (N …)"
    estimates: dict[str, str] = field(default_factory=dict)  # fit -> "identical", "numerically equivalent …", "differ …"
    files: dict[str, str] = field(default_factory=dict)  # file -> "same bytes", "different bytes", "only in <label>"
    stages: list[str] = field(default_factory=list)  # "<label>: preparation ran; estimation ran"
    environment: list[str] = field(default_factory=list)  # "numpy 2.5.5 → 2.6.0rc1"
    blocked: list[str] = field(default_factory=list)  # "Preparation blocked: Pandas missing; estimation from raw did not run"
    archived: list[str] = field(default_factory=list)  # the runs replayed from the archived design
    _same_sample: list[bool | None] = field(default_factory=list, repr=False)
    _results: list[str] = field(default_factory=list, repr=False)  # "identical", "equivalent" or "differ" for each fit

    @property
    def summary(self) -> str:
        """The comparison in one line, under the tolerance (see the module docstring)."""
        if self.blocked:
            return "; ".join(self.blocked)
        parts = []
        if self._same_sample:
            if all(s is True for s in self._same_sample):
                parts.append("same sample")
            elif any(s is False for s in self._same_sample):
                changed = [f"{n}: {t.split(' (N')[0]}" if len(self.samples) > 1 else t.split(" (N")[0]
                           for n, t in self.samples.items() if "dropped" in t or "added" in t]
                parts.append(f"different sample ({'; '.join(changed)})" if changed else "different sample")
            else:
                parts.append("sample membership not compared")
        if self._results:
            if all(r == "identical" for r in self._results):
                parts.append("identical results")
            elif all(r in ("identical", "equivalent") for r in self._results):
                parts.append("numerically equivalent results")
            else:
                parts.append("different results")
        compared = [v for v in self.files.values() if v in ("same bytes", "different bytes")]
        if compared:
            parts.append("different input bytes" if "different bytes" in compared else "same input bytes")
        line = ", ".join(parts) or "nothing in common to compare"
        if self.archived:
            line += "; " + "; ".join(f"{label} {ARCHIVED}" for label in self.archived)
        return line

    def __str__(self) -> str:
        lines = [f"Comparing {self.a} with {self.b} (absolute tolerance {self.tolerance:g})", self.summary]
        for title, items in (("Stages", self.stages),
                             ("Internal fingerprints", [f"{k}: {v}" for k, v in self.fingerprints.items()]),
                             ("Sample membership", [f"{k}: {v}" for k, v in self.samples.items()]),
                             ("Coefficients and uncertainty", [f"{k}: {v}" for k, v in self.estimates.items()]),
                             ("File bytes", [f"{k}: {v}" for k, v in self.files.items()]),
                             ("Environment (context)", self.environment)):
            if items:
                lines += ["", f"{title}:"] + [f"  - {x}" for x in items]
        return "\n".join(lines)


def compare_runs(a: Any, b: Any, tolerance: float = 1e-8, fits: list[str] | None = None,
                 trust: bool | None = None) -> Comparison:
    """Compare two runs (projects, sessions or ``Run`` records; see the module docstring) under an absolute numerical
    ``tolerance``; ``fits``: the fits to compare (default: those both runs have)."""
    from .environment import environment_changes

    ra = run_of(a, "a", trust=trust) if not isinstance(a, Run) else a
    rb = run_of(b, "b", trust=trust) if not isinstance(b, Run) else b
    if ra.label == rb.label:
        rb = Run(f"{rb.label} (2)", rb.fits, rb.files, rb.stages, rb.environment)
    out = Comparison(ra.label, rb.label, tolerance)
    for run in (ra, rb):
        if run.stages:
            out.stages.append(f"{run.label}: " + "; ".join(f"{k} {v}" for k, v in run.stages.items()))
        for stage, what in run.stages.items():
            if what.startswith("blocked"):
                reason = what.removeprefix("blocked").lstrip(": ")
                ran = any(v == "ran" for k, v in run.stages.items() if k != stage)
                out.blocked.append(f"{stage.capitalize()} blocked: {reason}"
                                   + ("" if ran or run.fits else "; estimation from raw did not run"))
        if any(v == ARCHIVED for v in run.stages.values()):
            out.archived.append(run.label)
    names = fits if fits is not None else [n for n in ra.fits if n in rb.fits]
    for name in fits if fits is not None else sorted(set(ra.fits) ^ set(rb.fits)):
        if (name in ra.fits) != (name in rb.fits):
            out.fingerprints[name] = f"only in {ra.label if name in ra.fits else rb.label}"
    for name in names:
        fa, fb = ra.fits.get(name), rb.fits.get(name)
        if fa is None or fb is None:
            continue
        out.fingerprints[name] = "same" if fa["fingerprint"] == fb["fingerprint"] else "differ"
        same, text = _membership(fa.get("periods"), fb.get("periods"), fa.get("nobs"), fb.get("nobs"))
        out.samples[name] = text
        out._same_sample.append(same)
        if fa["terms"] != fb["terms"]:
            out.estimates[name] = f"differ: terms {', '.join(fa['terms'])} → {', '.join(fb['terms'])}"
            out._results.append("differ")
            continue
        label = "cov" if "cov" in fa and "cov" in fb else "se"
        coef, unc = _max_diff(fa["coef"], fb["coef"]), _max_diff(fa.get(label), fb.get(label))
        worst = max(d for d in (coef, unc) if d is not None) if coef is not None else None
        what = "covariance" if label == "cov" else "standard errors"
        detail = f"max |Δ| coefficients {coef:.3g}" + (f", {what} {unc:.3g}" if unc is not None else "")
        if worst == 0.0:
            out.estimates[name], verdict = "identical", "identical"
        elif worst is not None and worst <= tolerance:
            out.estimates[name], verdict = f"numerically equivalent ({detail}; tolerance {tolerance:g})", "equivalent"
        else:
            out.estimates[name], verdict = f"differ ({detail})", "differ"
        out._results.append(verdict)
    for name in sorted(set(ra.files) | set(rb.files)):
        if name in ra.files and name in rb.files:
            out.files[name] = "same bytes" if ra.files[name] == rb.files[name] else "different bytes"
        else:
            out.files[name] = f"only in {ra.label if name in ra.files else rb.label}"
    if ra.environment and rb.environment:
        out.environment = environment_changes(ra.environment, rb.environment) or ["same environment"]
    return out
