"""Build the upgrade corpus with the published pymetrix 0.1.0a24 (environment A).

    QT_QPA_PLATFORM=offscreen envA/bin/python -I tests/upgrade/build_corpus.py OUT [item ...]

For each item of ``corpus.ITEMS`` it runs the steps in a desktop ``Session`` (in ``OUT/<item>/``, its working
folder), then writes ``<item>.pymx`` (the project), ``<item>.py`` (``Session.script()``), and ``<item>.json``: the
steps as run (How do I pages expanded into their dialogs' commands as 0.1.0a24 builds them), the numbers of every
result, the numbers the script gives when run in a fresh namespace in A itself (a self-check), the warnings, and the
steps that failed in A (left out of the corpus).
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # corpus.py (run with -I, the script's folder is not on the path)

import pymetrix  # noqa: E402
import corpus  # noqa: E402
from pymetrix.commands import COMMANDS, Session  # noqa: E402
from pymetrix.commands.project import save_project  # noqa: E402
from pymetrix.plugins import load  # noqa: E402

load("commands")


def command_classes() -> dict[str, type]:
    by_name = {i.cls.__name__: i.cls for i in COMMANDS.values()}
    try:
        from pymetrix_eviews.app import TranslateEViewsProgram

        by_name["TranslateEViewsProgram"] = TranslateEViewsProgram
    except ImportError:
        pass
    return by_name


def expand(steps: list[tuple], folder: Path) -> list[tuple]:
    """How do I pages as their dialogs' commands (0.1.0a24's table and field rules), with the page's files written."""
    from pymetrix import howto
    from pymetrix.howto import steps as hs

    pages = {p.path.stem: p for p in howto.pages()}
    out = []
    for step in steps:
        if step[0] != "howto":
            out.append(step)
            continue
        page = pages[step[1]]
        hs.write_files(page, folder)
        for name, fields, sub in hs.STEPS[step[1]]:
            if name.startswith("@"):
                out.append(("raw", name))
            else:
                cls = hs.command_class(name)
                out.append(("cmd", name, hs.field_values(cls, fields, sub, "."), step[1]))
    return out


def run_step(session: Session, step: tuple, classes: dict[str, type], folder: Path) -> None:
    if step[0] == "cmd":
        session.run(classes[step[1]](**step[2]))
    elif step[0] == "code":
        session.run_code(step[1])
    elif step[0] == "raw":
        from pymetrix.howto.steps import run_raw

        run_raw(step[1], session, Path("."))
    else:
        raise ValueError(step)


def run_script(script: str) -> dict:
    ns: dict = {"__name__": "__main__"}
    exec(compile(script, "<session script>", "exec"), ns)  # noqa: S102 - the session's own script
    return ns


def build(name: str, steps: list[tuple], out: Path, classes: dict[str, type]) -> dict:
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    here = os.getcwd()
    os.chdir(folder)
    os.environ["PYMETRIX_HOME"] = str(folder / "home")
    record: dict = {"item": name, "version": pymetrix.__version__, "failures": [], "steps": []}
    t0 = time.time()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            steps = expand(steps, folder)
            session = Session()
            for step in steps:
                try:
                    run_step(session, step, classes, folder)
                    record["steps"].append(list(step))
                except Exception as e:  # noqa: BLE001
                    record["failures"].append({"step": list(step), "error": f"{type(e).__name__}: {e}"[:600],
                                               "trace": traceback.format_exc()[-1500:]})
            record["warnings"] = sorted({f"{w.category.__name__}: {str(w.message)[:300]}" for w in caught})
        record["objects"] = {k: type(v).__name__ for k, v in session.objects.items()}
        record["numbers"], record["number_errors"] = corpus.session_numbers(session.objects)
        save_project(session, folder / f"{name}.pymx")
        script = session.script()
        (folder / f"{name}.py").write_text(script, encoding="utf-8")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ns = run_script(script)
            record["script_numbers"], _ = corpus.session_numbers({k: ns[k] for k in session.objects if k in ns})
            record["script_error"] = None
        except Exception as e:  # noqa: BLE001
            record["script_numbers"] = {}
            record["script_error"] = f"{type(e).__name__}: {e}"[:600]
    finally:
        os.chdir(here)
        import matplotlib.pyplot as plt

        plt.close("all")
    record["seconds"] = round(time.time() - t0, 1)
    (folder / f"{name}.json").write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    return record


def main() -> None:
    print(pymetrix.__file__, pymetrix.__version__, flush=True)
    assert corpus.which_pymetrix() == "a24", "build the corpus with the published 0.1.0a24"
    out = Path(sys.argv[1]).resolve()
    only = sys.argv[2:]
    classes = command_classes()
    for name, steps in corpus.ITEMS.items():
        if only and name not in only:
            continue
        r = build(name, steps, out, classes)
        n = sum(len(v) for v in r["numbers"].values())
        print(f"{name}: {len(r['steps'])} steps, {len(r['failures'])} failed, {n} numbers, "
              f"script {'ok' if not r['script_error'] else 'FAILED'}, {r['seconds']}s", flush=True)
        for f in r["failures"]:
            print("   FAIL", f["step"][:2], f["error"][:300], flush=True)
        if r["script_error"]:
            print("   SCRIPT", r["script_error"][:300], flush=True)


if __name__ == "__main__":
    main()
