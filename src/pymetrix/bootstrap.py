"""Bootstrap settings and the engine behind the bands of VARs and VECMs (see docs/design/bootstrap.md).

    var.irf(20, bootstrap=Bootstrap("wild", draws=999, wild_dist="mammen"))
    var.irf(20, bootstrap=Bootstrap("residual", bias_correct=True))    # Kilian's bootstrap-after-bootstrap
    var.fevd(20, bootstrap="block")                                    # moving blocks, Jentsch and Lunsford's length
    vecm.irf(20, bootstrap=Bootstrap("wild", draws=499))
    irf.bootstrap                                                      # what was done: draws, failures, handling

``bootstrap=None`` (every method's default) is what the method did before: a VAR's parametric bootstrap with its
``draws`` and ``seed``, a VECM's residual bootstrap when ``draws`` is given. A ``Bootstrap`` whose ``draws`` or ``seed``
is None takes the method's.

The kinds:

- ``residual``: the centred residuals drawn with replacement (iid errors).
- ``wild``: each period's residual vector times one multiplier, the same for every equation (Gonçalves and Kilian
  2004): valid under conditional heteroskedasticity of unknown form. Multipliers: Rademacher (+1 or -1), Mammen's
  two-point distribution, or the standard normal.
- ``block``: blocks of consecutive residuals, of ``block_length`` (default round(5.03 T^(1/4)), Jentsch and
  Lunsford's rule); moving blocks (Künsch 1989) centred position by position, or stationary blocks (Politis and
  Romano 1994) with geometric lengths, wrapped round the sample.
- ``parametric``: Gaussian errors with the estimated covariance (a VAR's default).
- ``pairs``: whole observations (the current values with their lags and deterministic terms) drawn with replacement:
  a fixed-design scheme, for VARs.

Designs: ``recursive`` rebuilds the series from the sample's first observations with the estimated coefficients and
the drawn errors; ``fixed`` holds the regressors at the data. ``bias_correct=True`` is Kilian's (1998)
bootstrap-after-bootstrap, for VARs in the recursive design. Intervals: ``percentile`` (the draws' quantiles) or
``hall`` (2 x estimate - the draws' quantiles).

The errors of every draw are drawn first, in order, from one stream seeded by ``seed``; the re-estimations then run
here or, with ``workers``, in other processes (``pymetrix._processes``), so the bands do not depend on ``workers``. A
fit that fails is replaced by another draw (up to as many again as requested); explosive draws are kept unless
``explosive="redraw"``. Each result's ``bootstrap`` field holds a ``BootstrapReport``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any, ClassVar, Literal

import numpy as np

from ._random import generator as make_rng
from .errors import PyMetrixError, SpecificationError

__all__ = ["Bootstrap", "BootstrapError", "BootstrapReport", "block_indices", "default_block_length", "interval",
           "kilian_bias", "recursive_var", "resample_errors", "var_draws", "wild_multipliers"]

KINDS = ("residual", "wild", "block", "parametric", "pairs")
WILD = ("rademacher", "mammen", "normal")
_EXPLOSIVE_TOL = 1e-9  # a root of modulus 1 + this or more is explosive (a VECM's unit roots are exactly 1)


class BootstrapError(PyMetrixError, ValueError):
    """No bootstrap draw could be used: every re-estimation failed."""


@dataclass(frozen=True)
class Bootstrap:
    """How the bands' draws are made: ``kind`` residual, wild, block, parametric or pairs; ``draws`` replications
    (None: the method's ``draws``); ``block_length`` for blocks (None: round(5.03 T^(1/4))); ``wild_dist`` the wild
    bootstrap's multipliers; ``seed`` (None: the method's); ``bias_correct`` Kilian's correction; ``workers`` processes
    for the re-estimations; ``design`` recursive or fixed; ``block_type`` moving or stationary; ``interval``
    percentile or hall; ``explosive`` keep or redraw explosive draws."""

    kind: Literal["residual", "wild", "block", "parametric", "pairs"] = "residual"
    draws: int | None = None
    block_length: int | None = None
    wild_dist: Literal["rademacher", "mammen", "normal"] = "rademacher"
    seed: int | None = None
    bias_correct: bool = False
    workers: int | None = None
    design: Literal["recursive", "fixed"] = "recursive"
    block_type: Literal["moving", "stationary"] = "moving"
    interval: Literal["percentile", "hall"] = "percentile"
    explosive: Literal["keep", "redraw"] = "keep"

    code_positional: ClassVar[int] = 1  # generated code gives the kind by position: Bootstrap("wild", ...)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise SpecificationError(f"the bootstrap kind is one of {', '.join(KINDS)}; got {self.kind!r}")
        if self.wild_dist not in WILD:
            raise SpecificationError(f"wild_dist is one of {', '.join(WILD)}; got {self.wild_dist!r}")
        for name, allowed in (("design", ("recursive", "fixed")), ("block_type", ("moving", "stationary")),
                              ("interval", ("percentile", "hall")), ("explosive", ("keep", "redraw"))):
            if getattr(self, name) not in allowed:
                raise SpecificationError(f"{name} is one of {', '.join(allowed)}; got {getattr(self, name)!r}")
        if self.draws is not None and int(self.draws) < 0:
            raise SpecificationError(f"draws is 0 or more; got {self.draws}")
        if self.block_length is not None and int(self.block_length) < 1:
            raise SpecificationError(f"block_length is 1 or more (or None for the automatic length); got {self.block_length}")
        if self.workers is not None and int(self.workers) < 1:
            raise SpecificationError(f"workers is 1 or more; got {self.workers}")

    def procedure(self, block_length: int | None = None) -> str:
        """The procedure in words, e.g. "wild bootstrap (Rademacher multipliers), recursive design"."""
        what = {"residual": "residual bootstrap (iid resampling of the centred residuals)",
                "wild": f"wild bootstrap ({self.wild_dist.capitalize()} multipliers)",
                "block": f"{self.block_type} block bootstrap (blocks of {block_length or self.block_length or 'automatic length'})",
                "parametric": "parametric bootstrap (Gaussian errors)",
                "pairs": "pairs bootstrap (observations resampled)"}[self.kind]
        design = "fixed design" if self.kind == "pairs" else f"{self.design} design"
        extra = "; Kilian's bias correction" if self.bias_correct else ""
        return f"{what}, {design}{extra}"


def resolve(bootstrap: Any, draws: int | None, seed: int | None, default_kind: str) -> Bootstrap | None:
    """The settings a method uses: ``bootstrap`` (a Bootstrap, a kind's name, or None for the method's own kind) with
    its draws and seed filled from the method's ``draws`` and ``seed``. None when there are no draws to make."""
    if bootstrap is None:
        if not draws:
            return None
        return Bootstrap(default_kind, draws=int(draws), seed=int(seed or 0))  # type: ignore[arg-type]
    if isinstance(bootstrap, str):
        bootstrap = Bootstrap(bootstrap)  # type: ignore[arg-type]
    elif isinstance(bootstrap, dict):
        bootstrap = Bootstrap(**bootstrap)
    elif not isinstance(bootstrap, Bootstrap) and hasattr(bootstrap, "reps") and hasattr(bootstrap, "kind"):  # pymetrix.simulation's
        bootstrap = Bootstrap(bootstrap.kind, draws=bootstrap.reps, block_length=bootstrap.block_length, seed=bootstrap.seed)
    if not isinstance(bootstrap, Bootstrap):
        raise SpecificationError(f"bootstrap is a Bootstrap(...) or one of {', '.join(KINDS)}; got {type(bootstrap).__name__}")
    n = bootstrap.draws if bootstrap.draws is not None else (int(draws) if draws else 500)
    if not n:
        return None
    return replace(bootstrap, draws=int(n), seed=int(bootstrap.seed if bootstrap.seed is not None else (seed or 0)))


@dataclass(frozen=True)
class BootstrapReport:
    """What a bootstrap did: the procedure, the draws requested and used, the failures and how they were handled."""

    kind: str
    procedure: str
    requested: int
    succeeded: int
    failed: int = 0  # re-estimations that raised (collinear regressors, a singular covariance, no convergence)
    explosive: int = 0  # draws whose estimate has a root outside the unit circle
    redrawn: int = 0  # extra draws made to replace failed (or, with explosive="redraw", explosive) ones
    handling: str = ""
    seed: int | None = None
    block_length: int | None = None
    wild_dist: str | None = None
    design: str = "recursive"
    bias_correct: bool = False
    bias_shrink: float | None = None  # Kilian's delta: 1 when the full correction keeps the estimate stable
    interval: str = "percentile"
    coverage: float | None = None
    workers: int | None = None
    messages: tuple[str, ...] = ()  # the first few failures' messages
    rank: int | None = None  # a VECM's cointegrating rank, held in every draw
    rank_kept: int | None = None  # the draws with exactly K - rank unit roots

    @property
    def line(self) -> str:
        """One line for a table's notes."""
        text = f"Bootstrap: {self.procedure}; {self.succeeded} of {self.requested} draws used"
        if self.failed or self.explosive:
            text += f"; {self.handling}"
        if self.bias_shrink is not None:
            text += f"; bias correction scaled by {self.bias_shrink:.2f}"
        if self.rank is not None:
            text += f"; rank {self.rank} held in {self.rank_kept} draws"
        return text + ("; Hall's intervals" if self.interval == "hall" else "")

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["messages"] = list(self.messages)
        return {k: v for k, v in out.items() if v is not None and v != []}

    def table(self) -> Any:
        from .output import Table

        rows = [[k.replace("_", " "), str(v)] for k, v in self.to_dict().items()]
        return Table(["setting", "value"], rows, title="Bootstrap", notes=[self.line])

    def __str__(self) -> str:
        return self.line


def provenance_with(provenance: Any, report: BootstrapReport | None) -> Any:
    """A result's provenance: its model's, with the bootstrap's report under ``method["bootstrap"]`` and its seed."""
    if provenance is None or report is None:
        return None
    from datetime import datetime

    method = {**dict(provenance.method or {}), "bootstrap": report.to_dict()}
    return replace(provenance, method=method, seed=report.seed, random_generator=None, created=datetime.now())


# resampling


def default_block_length(T: int) -> int:
    """Jentsch and Lunsford's (2019) rule, as the proxy SVAR's bootstrap: round(5.03 T^(1/4)), at least 2."""
    return int(min(max(2, round(5.03 * T ** 0.25)), max(T, 1)))


def wild_multipliers(rng: np.random.Generator, n: int, dist: str = "rademacher") -> np.ndarray:
    """``n`` multipliers with mean 0 and variance 1: Rademacher (+1, -1), Mammen's two-point or standard normal."""
    if dist == "rademacher":
        return np.where(rng.random(n) < 0.5, -1.0, 1.0)
    if dist == "mammen":
        s5 = np.sqrt(5.0)
        return np.where(rng.random(n) < (s5 + 1) / (2 * s5), -(s5 - 1) / 2, (s5 + 1) / 2)
    if dist == "normal":
        return rng.standard_normal(n)
    raise SpecificationError(f"wild_dist is one of {', '.join(WILD)}; got {dist!r}")


def block_indices(T: int, length: int, rng: np.random.Generator, stationary: bool = False) -> np.ndarray:
    """Positions 0..T-1 drawn in blocks: moving blocks of ``length`` (the last cut to fit), or stationary blocks with
    geometric lengths of mean ``length`` wrapped round the end."""
    length = int(min(max(1, length), T))
    if not stationary:
        starts = rng.integers(0, T - length + 1, -(-T // length))
        return (starts[:, None] + np.arange(length)).ravel()[:T]
    new = rng.random(T) < 1.0 / length
    starts = rng.integers(0, T, T)
    idx = np.empty(T, dtype=int)
    idx[0] = starts[0]
    for t in range(1, T):
        idx[t] = starts[t] if new[t] else (idx[t - 1] + 1) % T
    return idx


def resample_errors(U: np.ndarray, setting: Bootstrap, rng: np.random.Generator, sigma: np.ndarray | None = None,
                    block_length: int | None = None) -> np.ndarray:
    """One draw of the errors (T x K) from residuals ``U``: resampled (residual, block), multiplied (wild) or Gaussian
    with covariance ``sigma`` (parametric)."""
    T, K = U.shape
    kind = setting.kind
    if kind == "parametric":
        chol = np.linalg.cholesky(sigma)  # type: ignore[arg-type]
        return rng.standard_normal((T, K)) @ chol.T
    if kind == "residual":
        Uc = U - U.mean(axis=0)
        return Uc[rng.integers(0, T, T)]
    if kind == "wild":
        return U * wild_multipliers(rng, T, setting.wild_dist)[:, None]
    if kind == "block":
        length = int(block_length or setting.block_length or default_block_length(T))
        if setting.block_type == "stationary":
            return (U - U.mean(axis=0))[block_indices(T, length, rng, stationary=True)]
        length = min(length, T)
        means = np.stack([U[s : T - length + 1 + s].mean(axis=0) for s in range(length)])  # centred by position in the block
        return U[block_indices(T, length, rng)] - means[np.arange(T) % length]
    raise SpecificationError(f"the {kind} bootstrap does not resample errors")


def _parametric_draws(U: np.ndarray, sigma: np.ndarray, rng: np.random.Generator, n: int) -> list[np.ndarray]:
    """Gaussian errors for ``n`` draws, exactly as the VAR's parametric bootstrap has always drawn them."""
    T, K = U.shape
    chol = np.linalg.cholesky(sigma)
    return [rng.standard_normal((T, K)) @ chol.T for _ in range(n)]


def interval(point: np.ndarray, sims: np.ndarray, alpha: float, how: str = "percentile",
             bounds: tuple[float, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The (1 - alpha) band from draws ``sims`` (draws first): percentile, or Hall's (2 x point - the quantiles),
    clipped to ``bounds`` if given."""
    lo, hi = np.quantile(sims, [alpha / 2, 1 - alpha / 2], axis=0)
    if how == "hall":
        lo, hi = 2 * point - hi, 2 * point - lo
    elif how != "percentile":
        raise SpecificationError(f"interval is percentile or hall; got {how!r}")
    if bounds is not None:
        lo, hi = np.clip(lo, *bounds), np.clip(hi, *bounds)
    return lo, hi


# running the draws


def _execute(job: Callable[..., list[Any]], args: tuple, inputs: Sequence[Any], workers: int | None, done: int, total: int) -> list[Any]:
    """``job(*args, inputs)`` in ``workers`` processes (chunks of the inputs, in order) or here, draw by draw."""
    from .progress import report

    if workers and workers > 1 and len(inputs) > 1:
        from ._processes import run_in_processes

        chunks = [list(c) for c in np.array_split(np.arange(len(inputs)), min(workers, len(inputs))) if len(c)]
        jobs = [(job, (*args, [inputs[i] for i in c])) for c in chunks]
        finished = [0]

        def progress(j: int, result: Any) -> None:
            finished[0] += len(result)
            report((done + finished[0]) / total, f"bootstrap draw {done + finished[0]} of {total}")

        results = run_in_processes(jobs, int(workers), progress, what="bootstrap draws")
        if results is not None:
            return [r for part in results for r in part]
    out = []
    for k, item in enumerate(inputs):
        report((done + k) / total, f"bootstrap draw {done + k + 1} of {total}")  # the app's progress bar; Cancel stops here
        out.extend(job(*args, [item]))
    return out


def run_draws(setting: Bootstrap, job: Callable[..., list[Any]], args: tuple, make_inputs: Callable[[int], list[Any]],
              post: Callable[[Any], Any] | None = None, explosive: Callable[[Any], bool] | None = None,
              block_length: int | None = None) -> tuple[list[Any], BootstrapReport]:
    """Run ``setting.draws`` draws: ``make_inputs(n)`` the next n draws' errors (from the one random stream), ``job(*args,
    inputs)`` their re-estimates (or an error message each), ``post`` applied to each success (Kilian's correction),
    ``explosive`` whether it is. Failed fits, and explosive ones under ``explosive="redraw"``, are replaced by further
    draws, up to as many again as requested."""
    n = int(setting.draws or 0)
    kept: list[Any] = []
    failed = n_explosive = redrawn = 0
    messages: list[str] = []
    budget = n
    pending = make_inputs(n)
    done = 0
    while pending:
        outs = _execute(job, args, pending, setting.workers, done, n + redrawn)
        done += len(pending)
        short = 0
        for out in outs:
            if isinstance(out, str):
                failed += 1
                short += 1
                if len(messages) < 5:
                    messages.append(out)
                continue
            if post is not None:
                out = post(out)
            if explosive is not None and explosive(out):
                n_explosive += 1
                if setting.explosive == "redraw":
                    short += 1
                    continue
            kept.append(out)
        take = min(short, budget)
        budget -= take
        redrawn += take
        pending = make_inputs(take) if take else []
    if not kept:
        raise BootstrapError(f"no bootstrap draw could be used: {failed} of {n + redrawn} re-estimations failed"
                             + (f" ({messages[0]})" if messages else ""))
    handling = []
    if failed:
        handling.append(f"{failed} failed fit{'s' * (failed != 1)} redrawn" + ("" if len(kept) >= n else f"; {n - len(kept)} short"))
    if n_explosive:
        handling.append(f"{n_explosive} explosive draw{'s' * (n_explosive != 1)} "
                        + ("redrawn" if setting.explosive == "redraw" else "kept"))
    report = BootstrapReport(
        kind=setting.kind, procedure=setting.procedure(block_length), requested=n, succeeded=len(kept), failed=failed,
        explosive=n_explosive, redrawn=redrawn, handling="; ".join(handling) or "no failures", seed=setting.seed,
        block_length=block_length if setting.kind == "block" else None,
        wild_dist=setting.wild_dist if setting.kind == "wild" else None,
        design="fixed" if setting.kind == "pairs" else setting.design, bias_correct=setting.bias_correct,
        interval=setting.interval, workers=setting.workers, messages=tuple(messages))
    return kept, report


# VARs


def recursive_var(A: np.ndarray, Bd: np.ndarray, D: np.ndarray, start: np.ndarray, E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The series a VAR with lag matrices ``A`` (p, K, K) and deterministic coefficients ``Bd`` gives with errors ``E``
    (T, K), from the presample ``start`` (p, K: y[t0-1], y[t0-2], ...): the current values Y and their lags L (lag-major,
    as the VAR's arrays)."""
    T, K = E.shape
    p = A.shape[0]
    history = list(start[::-1])  # oldest first
    Y = np.empty((T, K))
    for t in range(T):
        y = D[t] @ Bd + E[t]
        for l in range(1, p + 1):
            y = y + A[l - 1] @ history[-l]
        Y[t] = y
        history.append(y)
    hist = np.vstack([start[::-1], Y])
    L = np.hstack([hist[p - l : p - l + T] for l in range(1, p + 1)])
    return Y, L


def _var_chunk(fit: Any, B: np.ndarray, mode: str, inputs: Sequence[Any]) -> list[Any]:
    """Re-estimates of the VAR ``fit`` on the series each input gives: errors (recursive or fixed design) or row
    positions (pairs). Each is (A, sigma, Bd), or the error's message."""
    from .var import _lag_matrices, _reestimate

    a, p = fit.arrays, fit.lags
    T, K = a.Y.shape
    d = a.D.shape[1]
    A, Bd = _lag_matrices(B, d, K, p), B[:d]
    start = a.L[0, : K * p].reshape(p, K)
    out: list[Any] = []
    for item in inputs:
        try:
            if mode == "pairs":
                b = replace(a, Y=a.Y[item], L=a.L[item], D=a.D[item])
                est = _reestimate(fit, b, p, b.Y, b.L)
            elif mode == "fixed":
                Z = np.column_stack([a.D, a.L[:, : K * p]])
                est = _reestimate(fit, a, p, Z @ B + item, a.L)
            else:
                Y, L = recursive_var(A, Bd, a.D, start, item)
                est = _reestimate(fit, a, p, Y, L)
            if not np.all(np.isfinite(est.B)) or not np.all(np.isfinite(est.sigma)):
                raise FloatingPointError("the estimates are not finite")
            out.append((_lag_matrices(est.B, d, K, p), est.sigma, est.B[:d]))
        except Exception as exc:  # noqa: BLE001 - a failed draw is counted and replaced, not fatal
            out.append(f"{type(exc).__name__}: {exc}")
    return out


def _max_root(A: np.ndarray) -> float:
    from .var import _companion_eigenvalues

    return float(np.abs(_companion_eigenvalues(A))[0])


def _shrunk(A: np.ndarray, bias: np.ndarray) -> tuple[np.ndarray, float]:
    """Kilian's step: A - bias if that is stable, otherwise A - delta bias for delta = 0.99, 0.98, ... until it is (and
    A itself if A is not stable)."""
    if _max_root(A) >= 1:
        return A, 0.0
    delta = 1.0
    while delta > 0:
        corrected = A - delta * bias
        if _max_root(corrected) < 1:
            return corrected, delta
        delta = round(delta - 0.01, 2)
    return A, 0.0


def _check_var(fit: Any, setting: Bootstrap) -> None:
    if setting.bias_correct and (setting.design == "fixed" or setting.kind == "pairs"):
        raise SpecificationError("Kilian's bias correction needs the recursive design (under the fixed design least squares is "
                                 "unbiased for the bootstrap's own coefficients): use design='recursive' and not pairs")
    if setting.kind == "pairs" and len(fit.arrays.Y) < 3 * (fit.arrays.D.shape[1] + fit.lags * len(fit.variables)):
        raise SpecificationError("the pairs bootstrap needs many more observations than regressors")


def _var_inputs(fit: Any, setting: Bootstrap, rng: np.random.Generator, block_length: int | None) -> Callable[[int], list[Any]]:
    a, e = fit.arrays, fit.estimate
    T = len(a.Y)
    if setting.kind == "pairs":
        return lambda n: [rng.integers(0, T, T) for _ in range(n)]
    if setting.kind == "parametric":
        return lambda n: _parametric_draws(e.U, e.sigma, rng, n)
    return lambda n: [resample_errors(e.U, setting, rng, e.sigma, block_length) for _ in range(n)]


def kilian_bias(fit: Any, setting: Bootstrap) -> tuple[np.ndarray, np.ndarray, float]:
    """Kilian's (1998) first stage for a fitted VAR: the bootstrap estimate of the lag coefficients' bias, mean(A*) - A,
    and the corrected coefficients A - delta bias with the largest delta (1, 0.99, ...) that keeps them stable.
    Returns (corrected A, bias, delta)."""
    setting = resolve(setting, 500, 0, "residual") or Bootstrap(draws=500, seed=0)
    _check_var(fit, setting)
    rng = make_rng(setting.seed)
    length = default_block_length(len(fit.arrays.Y)) if setting.kind == "block" and not setting.block_length else setting.block_length
    first, _ = run_draws(replace(setting, explosive="keep"), _var_chunk, (fit, fit.estimate.B, _mode(setting)),
                         _var_inputs(fit, setting, rng, length), block_length=length)
    A = fit.coefs
    bias = np.mean([A_ for A_, _, _ in first], axis=0) - A
    corrected, delta = _shrunk(A, bias)
    return corrected, bias, delta


def _mode(setting: Bootstrap) -> str:
    return "pairs" if setting.kind == "pairs" else setting.design


def var_draws(fit: Any, setting: Bootstrap) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], BootstrapReport]:
    """The draws of a fitted VAR (least squares or restricted): (A, sigma, Bd) for each, and the report."""
    _check_var(fit, setting)
    a, e = fit.arrays, fit.estimate
    T, K = a.Y.shape
    p, d = fit.lags, a.D.shape[1]
    rng = make_rng(setting.seed)
    length = (setting.block_length or default_block_length(T)) if setting.kind == "block" else None
    inputs = _var_inputs(fit, setting, rng, length)
    B = e.B
    post = None
    delta = None
    if setting.bias_correct:  # first stage, from the same stream: the bias of the lag coefficients
        first, _ = run_draws(replace(setting, explosive="keep"), _var_chunk, (fit, B, "recursive"), inputs, block_length=length)
        A = fit.coefs
        bias = np.mean([A_ for A_, _, _ in first], axis=0) - A
        corrected, delta = _shrunk(A, bias)
        B = B.copy()
        for l in range(p):
            B[d + l * K : d + (l + 1) * K, :] = corrected[l].T

        def post(out: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            A_, S_, Bd_ = out
            fixed, _ = _shrunk(A_, bias)
            return fixed, S_, Bd_

    draws, report = run_draws(setting, _var_chunk, (fit, B, _mode(setting)), inputs, post=post,
                              explosive=lambda out: _max_root(out[0]) >= 1, block_length=length)
    if delta is not None:
        report = replace(report, bias_shrink=float(delta))
    return draws, report
