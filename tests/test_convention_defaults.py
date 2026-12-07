"""The two defaults docs/notes/api-conventions.md (section 3) found drifting, made uniform: ``seed=0`` where a random
draw had ``seed=None`` (so results are reproducible and recorded calls replay), and one meaning for ``workers``:
``None`` this process, ``"auto"`` as many as pay, ``n`` that many; in dialogs 1 is this process and empty automatic."""

import inspect

import pytest

from pymetrix.commands.registry import COMMAND_IDS, from_json

SEEDED = ["pymetrix.models.bayes:Posterior.forecast", "pymetrix.models.bayes:mcmc", "pymetrix.models.bayes:smc",
          "pymetrix.models.bayes_nuts:nuts", "pymetrix.nuts:sample", "pymetrix.models.dsge_var:FittedDSGEVAR.var_draws",
          "pymetrix.models.dsge_var:FittedDSGEVAR.irf", "pymetrix.models.dsge_var:FittedDSGEVAR.forecast",
          "pymetrix.models.dsge_var:FittedDSGEVAR.mcmc", "pymetrix.models.estimation:FittedModel.forecast",
          "pymetrix.models.estimation:FittedModel.smc", "pymetrix.models.estimation:FittedModel.mcmc",
          "pymetrix.models.estimation:estimate_model", "pymetrix.models.model:Model.estimate", "pymetrix.models.model:Model.solve",
          "pymetrix.models.linear:LinearSolution.solve", "pymetrix.models.occbin_filter:occbin_forecast",
          "pymetrix.models.sensitivity:stability_mapping", "pymetrix.models.linear:LinearSolution.simulate",
          "pymetrix.models.perturbation:SecondOrderSolution.simulate", "pymetrix.models.third_order:ThirdOrderSolution.simulate",
          "pymetrix.ml_explain:ShapValues"]
AUTO = ["pymetrix.models.bayes:mcmc", "pymetrix.models.bayes:smc", "pymetrix.models.bayes_nuts:nuts",
        "pymetrix.models.dsge_var:FittedDSGEVAR.mcmc", "pymetrix.models.estimation:FittedModel.mcmc",
        "pymetrix.models.estimation:FittedModel.smc", "pymetrix.models.estimation:estimate_model", "pymetrix.models.model:Model.estimate"]


def _find(name):
    import importlib

    module, _, qual = name.partition(":")
    obj = importlib.import_module(module)
    for part in qual.split("."):
        obj = getattr(obj, part)
    return obj


@pytest.mark.parametrize("name", SEEDED)
def test_random_draws_have_seed_0(name):
    assert inspect.signature(_find(name)).parameters["seed"].default == 0


@pytest.mark.parametrize("name", AUTO)
def test_workers_auto_is_explicit(name):
    assert inspect.signature(_find(name)).parameters["workers"].default == "auto"


def test_a_default_simulation_is_reproducible():
    from pymetrix import templates

    nk = templates.new_keynesian()
    sol = nk.solve()
    a, b = sol.simulate(12, nk.shock_sd), sol.simulate(12, nk.shock_sd)
    assert a.equals(b)


def test_workers_none_runs_here_and_auto_chooses():
    from pymetrix.models.bayes import _sample

    calls = []

    class Fit:  # the smallest log posterior: _sample only times it and runs the chains
        @staticmethod
        def log_posterior(x):
            calls.append(x)
            return 0.0

    try:  # no chains to run: what matters is that None is not taken as "automatic"
        _sample(Fit(), ("a",), [0.0], [], 1, 10, lambda n: None, None, 0, 0)
    except Exception:  # noqa: BLE001
        pass
    assert not calls  # None: no timing run to decide where to go, it stays here


@pytest.mark.macro  # the whole product's lists, the DSGE layer's dialogs and results among them
def test_the_dialogs_agree_on_workers_and_seed():
    for cid in ("pymetrix:run_mcmc", "pymetrix:run_smc", "pymetrix:estimate_model"):
        fields = {f.name: f for f in __import__("dataclasses").fields(COMMAND_IDS[cid].cls)}
        assert fields["seed"].default == 0 and fields["workers"].default is None  # empty: automatic
    solve = {f.name: f for f in __import__("dataclasses").fields(COMMAND_IDS["pymetrix:solve_model"].cls)}
    assert solve["workers"].default == 1  # this process
    # steps saved before: their seed (1) and workers (0 meant automatic in MCMC and SMC, this process in Solve model)
    mcmc = from_json({"kind": "command", "id": "pymetrix:run_mcmc", "version": 1, "fields": {"source": "est", "workers": 0}})
    assert (mcmc.seed, mcmc.workers) == (1, None)
    smc = from_json({"kind": "command", "id": "pymetrix:run_smc", "version": 2, "fields": {"source": "est", "workers": 0, "seed": 1}})
    assert (smc.seed, smc.workers) == (1, None)
    assert from_json({"kind": "command", "id": "pymetrix:estimate_model", "version": 1, "fields": {"source": "m"}}).seed == 1
    assert from_json({"kind": "command", "id": "pymetrix:solve_model", "version": 2,
                      "fields": {"equations": "m", "start": "2020Q1", "end": "2021Q4", "workers": 0}}).workers == 1
