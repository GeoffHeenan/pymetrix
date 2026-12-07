"""How tests/fixtures/projects/macro_a25.pymx and macro_a25.json were made: run at 725475d, the commit before the macro
stack moved to pymetrix-macro (pymetrix 0.1.0a25 with stage 1 of the split), as

    python tests/fixtures/projects/make_macro_a25.py tests/fixtures/projects/macro_a25.pymx

A project that loads a template, solves it, estimates it, sweeps a parameter and records two calls (an impulse
response and ``read_mod``); the JSON holds the results it gave then (tests/test_macro_old_project.py)."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from pymetrix import Dataset, templates
from pymetrix.commands import EstimateModel, LoadTemplate, ParameterSweep, Session, save_project
from pymetrix.commands.model_dsge import SolveRationalExpectations

out = Path(sys.argv[1])
nk = templates.new_keynesian()
truth = nk.solve().simulate(160, nk.shock_sd, seed=11)
truth.index = pd.period_range("1985Q1", periods=160, freq="Q")
data = nk.measurement.apply(Dataset.from_frame(truth))
s = Session()
s.objects["data"] = data
s.run(LoadTemplate("new_keynesian", name="nk"))
s.run(SolveRationalExpectations("nk", name="re"))
s.run(EstimateModel("nk", estimate="rho, sd_ei", name="est"))
s.run(ParameterSweep("nk", "phi_pi", "1.2, 3", periods=6, response="y", shock="epi", name="runs"))
s.run_code("irf = re.irf(8)\nmod = read_mod('var y; varexo e; parameters r; r = 0.5; model; y = r*y(-1) + e; end; shocks; var e; stderr 1; end;')")
save_project(s, out)
print(s.script())
est = s["est"]
ref = {
    "est": {n: float(v) for n, v in zip(est.params.names, est.params.values)},
    "est_llf": float(est.stats["loglike"]),
    "irf_y_ey": [float(x) for x in np.asarray(s["irf"].values)[:, 0, 0]],
    "runs": [[float(x) for x in np.asarray(r["y", "epi"])] for r in s["runs"].results],
    "mod_params": {k: float(v) for k, v in s["mod"].model.parameters.values().items()} if callable(getattr(s["mod"].model.parameters, "values", None)) else None,
    "history": [type(r.command).__name__ for r in s.history],
}
print(json.dumps(ref, indent=1, default=str))
(out.parent / (out.stem + ".json")).write_text(json.dumps(ref, indent=1, default=str))
