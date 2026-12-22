"""Probe for the rare Windows-only NaN in the choice logit's discrete changes (temporary; not for main).

Fits the 1996 ANES multinomial logit as in tests/test_clogit_discrete.py, then computes the discrete changes many
times in one process; on a non-finite result it recomputes every step and prints which first holds a NaN."""

import sys
import warnings

import numpy as np

from pymetrix import Dataset, choice_logit, clogit_effects
from pymetrix import clogit_effects as _f

ce = sys.modules[_f.__module__]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
if "--jvm" in sys.argv:  # Java in the process first, as when the seasonal tests ran earlier in the same worker
    from pymetrix_seasonal import jdemetra
    jdemetra.classes()
    print("JVM started", flush=True)
if "--qt" in sys.argv:
    from PySide6.QtWidgets import QApplication
    _app = QApplication.instance() or QApplication([])
    print("Qt started", flush=True)

frame = Dataset.example("anes96").frame.reset_index()
xs = ["logpopul", "selfLR", "age", "educ", "income", "vote"]
pids = sorted(frame["PID"].unique())
long = frame.loc[frame.index.repeat(len(pids)), ["respondent", "PID", *xs]].reset_index(drop=True)
long["party"] = [f"p{int(v)}" for v in np.tile(pids, len(frame))]
long["chosen"] = (long["party"] == [f"p{int(v)}" for v in long["PID"]]).astype(float)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fit = choice_logit(Dataset.from_frame(long.drop(columns="PID"), entity=["respondent", "party"]), "chosen",
                       case_variables=xs, alternative_constants=True)
np.show_runtime()
theta = np.asarray(fit.values, float)


def bad(a):
    a = np.asarray(a, float)
    return "ok" if np.isfinite(a).all() else f"{int((~np.isfinite(a)).sum())} of {a.size} not finite at {np.argwhere(~np.isfinite(a))[:5].tolist()}"


hits = 0
for i in range(N):
    for at in ("average", "mean"):
        me = clogit_effects(fit, at=at, dummy=True, changes={"educ": 2})
        vals = me.frame.iloc[:, 0].to_numpy()
        if np.isfinite(vals).all():
            continue
        hits += 1
        print(f"iteration {i}, at={at}: {bad(vals)}", flush=True)
        c = ce._cases(fit.design)
        base = c if at == "average" else ce._at_means(c)
        beta, alpha, gamma = ce._split(theta, fit.design)
        print("  theta", bad(theta), "x", bad(np.nan_to_num(base.x)), "z", bad(base.z), "gamma", bad(gamma))
        print("  z@gamma einsum", bad(np.einsum("nv,va->na", base.z, gamma)), "P", bad(ce.choice_probabilities(theta, fit.design, base)))
        plan = ce._discrete_plan(fit.design, list(fit.design["case_variables"]), list(c.z.T), True, {"educ": 2})
        for k, v in ce._choice_discrete(theta, fit.design, base, plan).items():
            print("  ", k, bad(v))
        again = clogit_effects(fit, at=at, dummy=True, changes={"educ": 2}).frame.iloc[:, 0].to_numpy()
        print("  the same call again:", bad(again), flush=True)
        if hits >= 5:
            break
    if hits >= 5:
        break
print(f"done: {hits} non-finite results in {i + 1} iterations", flush=True)
sys.exit(1 if hits else 0)
