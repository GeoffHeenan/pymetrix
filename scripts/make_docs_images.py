"""The documentation site's images, rendered from the real app and pymetrix's own figures: nothing is drawn by hand.

    python scripts/make_docs_images.py                 # every image, into build/docs-images/
    python scripts/make_docs_images.py OUT --only estimate-a-var nowcast-gdp     # some pages' (and their charts)
    python scripts/make_docs_images.py --no-app        # the chart gallery only (no PySide6 needed)

What is made, and where each image goes on the site, is in ``docs/images.toml``:

- ``[[app]]``: a dialog or a result window of the desktop app, for a How do I page. The page's steps in the app
  (``STEPS`` in tests/test_how_do_i.py, the dialogs' commands with the fields as the page names them) run on the
  bundled example data and the page's own files; then the dialog of one of the steps opens, filled in as the page
  says, or a result opens on one of its views, and the window is grabbed off-screen (``QT_QPA_PLATFORM=offscreen``,
  at twice the pixels for sharp text). A few are not a step's dialog (``special``): the model editor, a Code window,
  the trust question of a project, the Report panel and the EViews translation panel.
- ``[[gallery]]``: a chart, the figure of a result (``figure_of``) made by a page's steps or a demo project, or an
  expression of them; saved as PNG (at 2x) and SVG.

scripts/build_docs_site.py copies what is there into the site and places it (``--images`` runs this script first).
An image that could not be made is reported and left out; without PySide6 the app's images are all left out, with a
message, and the gallery is still drawn. Settings go to a temporary home folder, so no recent files or saved layout
show. ``manifest.json`` in the output folder lists what was made and what was skipped, and why.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import sys
import tempfile
import time
import tomllib
import traceback
import warnings
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "docs-images"
SPEC = ROOT / "docs" / "images.toml"

WINDOW = (1040, 640)  # a result window's size, in the app's pixels (the image has twice as many)
SCALE = "2"  # QT_SCALE_FACTOR: text and lines drawn at twice the pixels, as on a high-density screen
DPI = 200  # the charts' PNG: matplotlib's 100 dots an inch, twice


def load_spec(path: Path = SPEC) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def _how_do_i():
    """tests/test_how_do_i.py as a module: its STEPS, and how it turns a step into the dialog's command."""
    sys.path.insert(0, str(ROOT / "tests"))
    spec = importlib.util.spec_from_file_location("_how_do_i_steps", ROOT / "tests" / "test_how_do_i.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Pages:
    """Each page's steps in the app, run once, in a folder with the page's files: the session, its commands and the
    folder, by page."""

    def __init__(self) -> None:
        self.T = _how_do_i()
        self.done: dict[str, Any] = {}
        from pymetrix.commands import COMMANDS

        self.by_name = {i.cls.__name__: i.cls for i in COMMANDS.values()}
        with contextlib.suppress(ImportError):
            from pymetrix_eviews.app import TranslateEViewsProgram

            self.by_name["TranslateEViewsProgram"] = TranslateEViewsProgram

    def folder(self, stem: str) -> Path:
        folder = Path(tempfile.mkdtemp(prefix=f"{stem}-"))
        for name, content in self.T._files(self.T.PAGES[stem].text).items():
            (folder / name).write_text(content, encoding="utf-8")
        return folder

    def run(self, stem: str) -> tuple[Any, list, Path]:
        """(the session after the page's steps, [(class name, command)] for each dialog step, the folder)."""
        if stem in self.done:
            return self.done[stem]
        from pymetrix.commands import Session

        T, folder = self.T, self.folder(stem)
        text = T._flat(T.PAGES[stem].text)
        session, commands = Session(), []
        here = os.getcwd()
        os.chdir(folder)  # what the steps write (a store, a report) goes there
        try:
            with warnings.catch_warnings(), T._offline(folder / "home"):
                warnings.simplefilter("ignore")
                for name, fields, sub in T.STEPS.get(stem, []):
                    if name.startswith("@"):
                        T.RAW[name](session, {}, folder)
                        if session.history and name == "@outline":  # its Export report step is a dialog's
                            commands.append(("ExportReport", session.history[-1].command))
                    else:
                        # the page's file names as a reader types them (the steps run in the folder), not the
                        # temporary folder's: the dialogs, and the scripts the windows show, name them so
                        cmd = _relative(T._command(self.by_name[name], fields, sub, session, folder, text), folder)
                        session.run(cmd)
                        commands.append((name, cmd))
        finally:
            os.chdir(here)
        self.done[stem] = (session, commands, folder)
        return self.done[stem]


# the app ---------------------------------------------------------------------------------------------------------

class App:
    def __init__(self) -> None:
        from PySide6 import QtWidgets

        self.qt = QtWidgets
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def pump(self, n: int = 40) -> None:
        for _ in range(n):
            self.app.processEvents()

    def grab(self, widget: Any, path: Path, size: tuple[int, int] | None = None) -> None:
        if size:
            widget.resize(*size)
        widget.show()
        self.pump()
        for edit in widget.findChildren(self.qt.QLineEdit):  # no field's text shown selected, as on opening
            edit.deselect()
        self.pump(5)
        if not widget.grab().save(str(path)):
            raise RuntimeError(f"could not write {path}")
        widget.close()
        widget.deleteLater()
        self.pump(5)

    def dialog_size(self, d: Any, item: dict) -> tuple[int, int]:
        """A size that shows the whole form: a dialog's fields are in a scrolled area, which adjustSize keeps small."""
        d.adjustSize()
        d.show()
        self.pump()
        width, height = d.width(), d.height()
        for area in d.findChildren(self.qt.QScrollArea):
            inner = area.widget()
            if inner is None or not area.isVisible():
                continue
            want = inner.sizeHint()
            width = max(width, want.width() + (d.width() - area.viewport().width()) + 4)
            height = max(height, want.height() + (d.height() - area.viewport().height()) + 4)
        return int(item.get("width", min(max(width, 620), 900))), min(height, int(item.get("height", 1000)))

    def dialog(self, item: dict, pages: Pages, path: Path) -> None:
        from pymetrix.ui.qt import command_dialog

        session, commands, folder = pages.run(item["page"])
        found = [cmd for name, cmd in commands if name == item["dialog"]]
        if not found:
            raise LookupError(f"no {item['dialog']} step in the page's steps")
        cmd = found[int(item.get("occurrence", 1)) - 1]
        here = os.getcwd()
        os.chdir(folder)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                d = command_dialog(type(cmd), session, initial=cmd)
            self.grab(d, path, self.dialog_size(d, item))
        finally:
            os.chdir(here)

    def window(self, item: dict, pages: Pages, path: Path) -> None:
        from pymetrix.ui.qt import object_view

        if "demo" in item:
            session = _demo(item["demo"])
        else:
            session, _, _ = pages.run(item["page"])
        obj = session.objects[item["object"]]
        view = object_view(obj, name=item["object"], code=f"{item['object']} = ...")
        if item.get("view") and not view.select(item["view"]):
            raise LookupError(f"{item['object']} has no view {item['view']!r}: {view.titles()}")
        view.setWindowTitle(item["object"])
        view.resize(*item.get("size", WINDOW))
        view.show()
        self.pump()
        for area in view.findChildren(self.qt.QAbstractItemView):  # the list of views from its top, not scrolled
            area.verticalScrollBar().setValue(0)
        self.grab(view, path)

    def special(self, item: dict, pages: Pages, path: Path) -> None:
        kind = item["special"]
        folder = pages.folder(item["page"])
        if kind == "model_editor":
            from pymetrix.ui.model_editor_qt import ModelEditorWindow

            text = (folder / item["file_in"]).read_text(encoding="utf-8")
            editor = ModelEditorWindow(lambda command: True, text=text, syntax=item["syntax"], name=item["name"])
            self.pump()
            self.grab(editor, path, tuple(item.get("size", (980, 560))))
        elif kind == "code_window":
            from pymetrix.ui.editor_qt import EditorWindow

            editor = EditorWindow(lambda code, first, editor: None, dict, path=str(folder / item["file_in"]),
                                  text=(folder / item["file_in"]).read_text(encoding="utf-8"))
            self.grab(editor, path, tuple(item.get("size", (760, 460))))
        elif kind == "trust_dialog":
            from types import SimpleNamespace

            from pymetrix.ui.qt import trust_dialog

            d = trust_dialog(None, item["name"], SimpleNamespace(steps=list(item["code"])))
            d.adjustSize()
            self.grab(d, path)
        elif kind == "report_panel":
            from pymetrix.ui.report_qt import report_panel

            session, _, _ = pages.run(item["page"])
            panel = report_panel(lambda: session, lambda: None)
            self.grab(panel, path, tuple(item.get("size", (560, 300))))
        elif kind == "translation_panel":
            self.translation_panel(item, pages, path)
        else:
            raise ValueError(f"no such special image: {kind}")

    def translation_panel(self, item: dict, pages: Pages, path: Path) -> None:
        """The EViews translation panel in the main window, after File → Translate EViews program…."""
        from pymetrix.ui.qt import main_window

        session, _, _ = pages.run(item["page"])
        w = main_window(session)
        w.resize(1500, 900)
        w.show()
        self.pump()
        dock = next(d for d in w.findChildren(self.qt.QDockWidget) if d.windowTitle() == item.get("dock", "EViews translation"))
        dock.show()
        dock.raise_()
        self.pump()
        panel = dock.widget()
        if hasattr(panel, "refresh"):
            panel.refresh()
        self.pump()
        panel.setParent(None)  # grabbed on its own, at a readable size
        self.grab(panel, path, tuple(item.get("size", (1000, 420))))
        w.hide()  # not close(): closing asks whether to save the session, and nobody would answer
        w.deleteLater()


def _relative(cmd: Any, folder: Path) -> Any:
    """``cmd`` with the paths into ``folder`` written relative to it (the dialog opens with ``folder`` current)."""
    import dataclasses

    prefix = str(folder) + os.sep
    changes = {f.name: getattr(cmd, f.name).replace(prefix, "") for f in dataclasses.fields(cmd)
               if isinstance(getattr(cmd, f.name), str) and prefix in getattr(cmd, f.name)}
    return dataclasses.replace(cmd, **changes) if changes else cmd


_DEMOS: dict[str, Any] = {}


def _demo(name: str) -> Any:
    if name not in _DEMOS:
        from pymetrix import demo

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _DEMOS[name] = demo(name)
    return _DEMOS[name]


# the chart gallery ----------------------------------------------------------------------------------------------

def chart(item: dict, pages: Pages | None, folder: Path) -> list[Path]:
    """Draw one chart of the gallery: PNG at 2x, and SVG."""
    import pymetrix
    from pymetrix.views import figure_of

    session = _demo(item["demo"]) if "demo" in item else pages.run(item["page"])[0]
    if "figure" in item:  # an expression of the session's objects
        ns = {**vars(pymetrix), "figure_of": figure_of, **session.objects}
        fig = eval(item["figure"], ns)  # noqa: S307 - our own file, docs/images.toml
    else:
        fig = figure_of(session.objects[item["object"]], item.get("view", "Graph"))
    if item.get("title"):
        fig = fig.with_options(title=item["title"])
    out = []
    for suffix, dpi in ((".png", DPI), (".svg", 72)):
        target = folder / f"{item['name']}{suffix}"
        fig.save(str(target), dpi=dpi)
        out.append(target)
    import matplotlib.pyplot as plt

    plt.close("all")
    return out


# the run ---------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", nargs="?", default=str(OUT), help="the folder to write into (default build/docs-images)")
    parser.add_argument("--only", nargs="+", metavar="PAGE", help="only these How do I pages' images and charts")
    parser.add_argument("--no-app", action="store_true", help="the chart gallery only, without the app's windows")
    args = parser.parse_args(argv)

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("QT_SCALE_FACTOR", SCALE)
    os.environ["HOME"] = tempfile.mkdtemp()  # fresh settings: no recent projects, the default layout
    os.environ.setdefault("PYMETRIX_HOME", tempfile.mkdtemp())
    sys.path.insert(0, str(ROOT / "src"))
    import matplotlib

    matplotlib.use("Agg")

    spec = load_spec()
    out = Path(args.out)
    (out / "app").mkdir(parents=True, exist_ok=True)
    (out / "gallery").mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"made": [], "skipped": {}}

    def wanted(item: dict) -> bool:
        return not args.only or item.get("page") in args.only

    started = time.time()
    pages = Pages()
    app = None
    if args.no_app:
        reason = "--no-app"
    elif importlib.util.find_spec("PySide6") is None:
        reason = "PySide6 is not installed (pip install -e \".[qt]\")"
    else:
        reason = ""
        app = App()
    for item in filter(wanted, spec.get("app", [])):
        name = f"app/{item['file']}.png"
        if app is None:
            manifest["skipped"][name] = reason
            continue
        try:
            how = app.special if "special" in item else app.dialog if "dialog" in item else app.window
            how(item, pages, out / name)
            manifest["made"].append(name)
            print(f"   {name}")
        except Exception as exc:  # one image failing leaves the others
            manifest["skipped"][name] = f"{type(exc).__name__}: {exc}"
            print(f"   {name}: skipped, {type(exc).__name__}: {exc}", file=sys.stderr)
            if os.environ.get("PYMETRIX_DOCS_IMAGES_DEBUG"):
                traceback.print_exc()
    if app is None:
        print(f"   the app's images skipped: {reason}")
    for item in filter(wanted, spec.get("gallery", [])):
        try:
            for path in chart(item, pages, out / "gallery"):
                manifest["made"].append(path.relative_to(out).as_posix())
            print(f"   gallery/{item['name']}")
        except Exception as exc:
            manifest["skipped"][f"gallery/{item['name']}.png"] = f"{type(exc).__name__}: {exc}"
            print(f"   gallery/{item['name']}: skipped, {type(exc).__name__}: {exc}", file=sys.stderr)
            if os.environ.get("PYMETRIX_DOCS_IMAGES_DEBUG"):
                traceback.print_exc()
    manifest["seconds"] = round(time.time() - started, 1)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"-> {out}: {len(manifest['made'])} images in {manifest['seconds']} s, {len(manifest['skipped'])} skipped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
