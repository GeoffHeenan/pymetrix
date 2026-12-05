"""Check the 0.1.0a24 corpus with the candidate (environment B).

    QT_QPA_PLATFORM=offscreen envB/bin/python -I tests/upgrade/check_upgrade.py CORPUS_A OUT [item ...]

For each item built by ``build_corpus.py`` in ``CORPUS_A`` (each in a copy of its folder under ``OUT``):

1. ``open``: the 0.1.0a24 project opened with ``load_project(trust=True)``, its results' numbers read back;
2. ``script``: the script 0.1.0a24 wrote, run in a fresh namespace;
3. ``recompute``: the same steps (as 0.1.0a24 ran them) run again in a new session; then the script the candidate writes
   for that session, run in a fresh namespace (``rescript``).

Each is compared with the numbers 0.1.0a24 computed (rtol 1e-10, atol 1e-12). Numbers that differ between 0.1.0a24's
own session and its own script are not compared (they are not reproducible in A). Steps that failed in 0.1.0a24 are
tried again (informational). New warnings (in the candidate, not in 0.1.0a24, on recompute) are listed.
Writes ``OUT/results.json`` and prints a summary.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import traceback
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pymetrix  # noqa: E402
import corpus  # noqa: E402

print(pymetrix.__file__, pymetrix.__version__, flush=True)
assert corpus.which_pymetrix() == "a25", "check with the candidate installed (not 0.1.0a24, not the checkout)"
from build_corpus import command_classes, run_script, run_step  # noqa: E402
from pymetrix.commands import Session  # noqa: E402
from pymetrix.commands.project import load_project  # noqa: E402
from pymetrix.plugins import load  # noqa: E402

load("commands")
RTOL, ATOL = 1e-10, 1e-12


def compare(a: dict, b: dict, skip: set) -> dict:
    """Numbers of ``a`` (0.1.0a24) against ``b``: differences, missing objects and numbers, and counts."""
    out = {"compared": 0, "diffs": [], "missing_objects": [], "missing_numbers": 0, "missing_examples": [],
           "new_numbers": 0}
    for obj, nums in a.items():
        if obj not in b:
            out["missing_objects"].append(obj)
            continue
        other = b[obj]
        for k, v in nums.items():
            if (obj, k) in skip:
                continue
            if k not in other:
                out["missing_numbers"] += 1
                if len(out["missing_examples"]) < 5:
                    out["missing_examples"].append(f"{obj}.{k}")
                continue
            out["compared"] += 1
            if not corpus.close(other[k], v, RTOL, ATOL):
                out["diffs"].append([obj, k, v, other[k]])
        out["new_numbers"] += len(set(other) - set(nums))
    return out


def copy_inputs(src: Path, dst: Path, everything: bool) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    ignore = None if everything else shutil.ignore_patterns("home", "forecasts", "*.pymx", "*.json", "*.html", "*.xlsx")
    shutil.copytree(src, dst, ignore=ignore)


def in_folder(folder: Path, fn):
    here = os.getcwd()
    os.chdir(folder)
    os.environ["PYMETRIX_HOME"] = str(folder / "home")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = fn()
        return result, sorted({f"{w.category.__name__}: {str(w.message)[:300]}" for w in caught})
    finally:
        os.chdir(here)
        import matplotlib.pyplot as plt

        plt.close("all")


def check(item_dir: Path, out: Path, classes: dict) -> dict:
    name = item_dir.name
    a = json.loads((item_dir / f"{name}.json").read_text())
    names = set(a["objects"])
    # numbers 0.1.0a24 did not reproduce in its own script are not compared
    skip = {(o, k) for o, nums in a["numbers"].items() for k, v in nums.items()
            if o in a["script_numbers"] and k in a["script_numbers"][o] and not corpus.close(a["script_numbers"][o][k], v)}
    res: dict = {"item": name, "a_script_error": a.get("script_error"), "a_failures": len(a["failures"]),
                 "a_nonreproducible": len(skip), "stages": {}}

    # 1. open the project
    d = out / name / "open"
    copy_inputs(item_dir, d, everything=True)

    def opening():
        s = load_project(d / f"{name}.pymx", trust=True)
        if s.pending:
            s.compute()
        return s

    try:
        s, w = in_folder(d, opening)
        nums, errs = corpus.session_numbers(s.objects)
        failed = [f"{r.command.__class__.__name__}: {r.error}"[:400] for r in s.history if not r.ok]
        res["stages"]["open"] = {**compare(a["numbers"], nums, skip), "errors": failed, "warnings": w}
    except Exception as e:  # noqa: BLE001
        res["stages"]["open"] = {"fatal": f"{type(e).__name__}: {e}"[:800], "trace": traceback.format_exc()[-2000:]}

    # 1b. open it again with the saved results of slow steps ignored. The candidate's core still says 0.1.0a24, so
    # load_project takes 0.1.0a24's pickled results as its own; after the release commit (0.1.0a25) it will not.
    d = out / name / "open_fresh"
    copy_inputs(item_dir, d, everything=True)
    import pymetrix.commands.project as project_module

    usable = project_module._usable_cache
    project_module._usable_cache = lambda *args, **kwargs: {}
    try:
        s, w = in_folder(d, opening)
        nums, errs = corpus.session_numbers(s.objects)
        failed = [f"{r.command.__class__.__name__}: {r.error}"[:400] for r in s.history if not r.ok]
        res["stages"]["open_fresh"] = {**compare(a["numbers"], nums, skip), "errors": failed, "warnings": w}
    except Exception as e:  # noqa: BLE001
        res["stages"]["open_fresh"] = {"fatal": f"{type(e).__name__}: {e}"[:800], "trace": traceback.format_exc()[-2000:]}
    finally:
        project_module._usable_cache = usable

    # 2. run 0.1.0a24's script
    d = out / name / "script"
    copy_inputs(item_dir, d, everything=False)
    script = (item_dir / f"{name}.py").read_text()
    try:
        ns, w = in_folder(d, lambda: run_script(script))
        nums, _ = corpus.session_numbers({k: ns[k] for k in names if k in ns})
        res["stages"]["script"] = {**compare(a["numbers"], nums, skip), "warnings": w}
    except Exception as e:  # noqa: BLE001
        res["stages"]["script"] = {"fatal": f"{type(e).__name__}: {e}"[:800], "trace": traceback.format_exc()[-2000:]}

    # 3. recompute the steps, then the candidate's own script
    d = out / name / "recompute"
    copy_inputs(item_dir, d, everything=False)

    def recompute():
        s = Session()
        failed = []
        for step in a["steps"]:
            try:
                run_step(s, tuple(step), classes, d)
            except Exception as e:  # noqa: BLE001
                failed.append({"step": step[:2], "error": f"{type(e).__name__}: {e}"[:600]})
        retried = []
        for f in a["failures"]:
            try:
                run_step(s, tuple(f["step"]), classes, d)
                retried.append({"step": f["step"][:2], "now": "runs"})
            except Exception as e:  # noqa: BLE001
                retried.append({"step": f["step"][:2], "now": f"{type(e).__name__}: {e}"[:300]})
        return s, failed, retried

    try:
        (s, failed, retried), w = in_folder(d, recompute)
        nums, _ = corpus.session_numbers({k: v for k, v in s.objects.items() if k in names})
        res["stages"]["recompute"] = {**compare(a["numbers"], nums, skip), "errors": failed, "warnings": w,
                                      "new_warnings": sorted(set(w) - set(a.get("warnings", []))),
                                      "retried_a_failures": retried}
        script_b = s.script()
        (out / name / f"{name}.b.py").write_text(script_b, encoding="utf-8")
        d2 = out / name / "rescript"
        copy_inputs(item_dir, d2, everything=False)
        try:
            ns, w = in_folder(d2, lambda: run_script(script_b))
            nums_b, _ = corpus.session_numbers({k: ns[k] for k in names if k in ns})
            res["stages"]["rescript"] = {**compare(a["numbers"], nums_b, skip), "warnings": w}
        except Exception as e:  # noqa: BLE001
            res["stages"]["rescript"] = {"fatal": f"{type(e).__name__}: {e}"[:800], "trace": traceback.format_exc()[-2000:]}
    except Exception as e:  # noqa: BLE001
        res["stages"]["recompute"] = {"fatal": f"{type(e).__name__}: {e}"[:800], "trace": traceback.format_exc()[-2000:]}
    return res


def main() -> None:
    corpus_a = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    only = sys.argv[3:]
    out.mkdir(parents=True, exist_ok=True)
    print(pymetrix.__file__, pymetrix.__version__, flush=True)
    classes = command_classes()
    results_path = out / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() and only else {}
    for item_dir in sorted(p for p in corpus_a.iterdir() if p.is_dir()):
        if only and item_dir.name not in only:
            continue
        r = check(item_dir, out, classes)
        results[item_dir.name] = r
        line = [item_dir.name]
        for stage, st in r["stages"].items():
            if "fatal" in st:
                line.append(f"{stage}: FATAL {st['fatal'][:200]}")
            else:
                line.append(f"{stage}: {st['compared']} cmp, {len(st['diffs'])} diff, {len(st['missing_objects'])} "
                            f"missing obj, {st['missing_numbers']} missing nums"
                            + (f", {len(st.get('errors', []))} step errors" if st.get("errors") else ""))
        print(" | ".join(line), flush=True)
        results_path.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
