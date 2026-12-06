"""The extension API (1.15): everything a plugin imports from pymetrix, besides the stable modules in ``STABLE``.

A plugin registers its calls, dialogs, results' views, help, report templates, example datasets, workspace, menu and
panels through this module alone, so pymetrix can change its internals without breaking plugins:

    from pymetrix.extension import PluginInfo, api, command, plugin_context, register, register_view

Its other imports come from the stable modules (``STABLE``): the data, tables, figures, errors, estimators, the
state-space engine, the metadata and the session's commands. ``tests`` in a plugin made by ``new_plugin`` checks that.

The app's classes are plain, with no user interface in them, so a plugin can register its workspace, menu and
panels as pymetrix itself is imported, with no window and no Qt.

    from pymetrix.plugins import register
    from pymetrix.extension import AppPanel, MenuLayout, Workspace

    register("workspaces", Workspace("finance", "Finance", ("Finance",), ("Objects", "History"), ("FitDCC",), "risk and returns"))
    register("menus", MenuLayout("Finance", ["FitDCC", None, ("Risk", ["ValueAtRisk", "Backtest VaR"])]))
    register("panels", AppPanel("Assistant", lambda app: MyWidget(app), area="right"))

A plugin that keeps its own record of the work (a lab book, an activity log) registers a ``SessionObserver``: every
session, in scripts, notebooks, the app and the MCP server, then tells it each step run, failed, cancelled, undone or
removed, and each project opened or saved (``SessionEvent``; see ``pymetrix.commands.events``). It may keep files in
the project, in ``session.attachments[key]`` (name -> bytes): they are saved and reopened with it, and kept as they
are when the plugin is missing. Each save notes which recording observers were active (``session.save_log``).

    register("observers", SessionObserver("labbook", handle))   # handle(event), for every SessionEvent

A plugin can add a line about each result a report exports (``ReportNote``): how it was reached, say. The lines go
in a section under the note's heading, before the appendix.

    register("report_notes", ReportNote("tried", "What was tried", lambda session, name: f"{name}: 1 of 23 fitted"))

A panel's ``create(app)`` receives an ``AppInterface``: the session, the selection, opening a dialog filled in,
running a step the way the app does (in the background, with Cancel and Undo, one at a time) and (1.7) opening a demo
project (``open_demo``: the app asks to save unsaved work first). Panels use only this, never the window's own parts,
so they keep working as the app changes. A panel that proposes steps (an assistant) opens each in its dialog inside
``with app.session.proposing(CommandClass, "Claude"):`` (1.9): the step the user then runs is marked
``CommandRecord.proposed_by``, saved with the project, shown in History and noted in the script. A result class tells
the app its stage
(``stage = "forecast"``) and its next steps (``next_steps = (("Label…", "CommandClass", "field", "stage"), ...)``)
as class attributes.

A plugin that translates EViews programs uses the core EViews reader's text helpers (1.10): ``eviews_blank_comments``
and ``eviews_statements`` split a program into statements with their offsets in the text; ``parse_eviews_expression``
parses one expression into a tree of ``EViewsNumber``, ``EViewsName``, ``EViewsCoefficient``, ``EViewsCall``,
``EViewsNegative``, ``EViewsBinary`` and ``EViewsBrackets`` nodes, each with its offset ``at``;
``render_eviews_expression`` writes a tree as ``convert_expression`` does; text that does not read raises
``EViewsExpressionError`` with its place; ``Diagnostic`` and ``line_and_column`` report a problem at a line and column.

    clean = eviews_blank_comments(program)
    for text, at in eviews_statements(clean):
        lhs, _, rhs = text.partition("=")
        tree = parse_eviews_expression(rhs, at + len(lhs) + 1, {"c"})   # offsets in the whole program
        python = render_eviews_expression(tree, frequency="Q")

A plugin that translates programs written for other software (EViews, R) builds on ``pymetrix.translation`` (1.11),
a stable module: the intermediate representation a statement becomes, the report with a row per line, the readable
script and steps mode made from the one representation, the translation panel, and checks for its tests
(``pymetrix.translation.testing``). The plugin reads its language and gives each statement an outcome; a
``Translation`` subclass names its language, its steps' source and its attachments' key. The main names are here
too: ``Translation``, ``TranslationReport``, ``TranslationOutcome``, ``TranslationPanelSpec`` and
``translation_panel``.

    from pymetrix.translation import Outcome, Source, Step, Translation, render, report_rows
    register("panels", AppPanel("R translation", translation_panel(TranslationPanelSpec("R", ...)), area="bottom"))

1.13 makes public what the first-party plugins used from pymetrix's inside: ``capture`` (a block's warnings, for a
result's provenance) and ``blas_threads`` (BLAS limited as ``set_blas_threads`` says, around a solve); ``require``
(an optional library, or an ImportError saying how to install it); ``register_reader`` (a file extension or address
scheme read by the plugin, for Load data) and ``sniff_data_file`` (the period and unit columns Load data would guess);
``eviews_functions`` (the EViews functions a series' formula translates); ``view_sections`` (a result's views, the
plugins' included), ``json_schema`` (a settings or command class's JSON Schema) and ``menu_label`` (a dialog's own
label); and the stable module ``pymetrix.disclosure``, what a project may tell an AI assistant in each mode, so every
assistant sends the same.

1.14 adds what a plugin that compiles official statistics needs from core (``docs/design/official-statistics.md``,
section 3.5), without making ``pymetrix.io`` a stable module. Large Parquet data: ``read_selected(path, columns=,
where=, span=)`` reads only the columns, partition folders and row groups needed (the condition then applied exactly),
recording the read as ``Dataset.read`` does; ``scan_parquet(path)`` (a ``ParquetScan`` of ``ColumnSummary``) reports a
file's columns, rows, row groups and ranges from its footer alone; ``parquet_fingerprint(path)`` identifies its
contents without reading the data.

    part = read_selected("quotes.parquet", columns=["price", "outlet"], where="period >= '2025-01'")

Balancing: ``conversion_matrix(low, high, conversion)`` (``C @ high = low``, as temporal disaggregation and
reconciliation use it) and ``solve_balancing(criterion, constraints, initial, weights=, fixed=)``, the solver behind
``reconcile`` for any linear constraints: a supply and use table's row and column totals, say, by least squares
(``"least-squares"``, variances proportional to the values), ``"weighted"`` (reliability weights) or a criterion's
own matrix.

    balanced = solve_balancing("least-squares", {"rows": supply, "columns": uses}, table, weights=reliability)

Seasonal adjustment as a call, by the methods ``Dataset.seasonal_adjust`` uses (pymetrix-seasonal's X-13 and
TRAMO-SEATS included, when installed): ``seasonal_methods()`` names them, ``seasonal_method(name, **settings)``
builds one, ``seasonally_adjust(series, method)`` adjusts one pandas series, ``seasonal_components(data, name,
method)`` a dataset's series within each entity, and ``seasonal_apply(data, names, method)`` adds the series as
``Dataset.seasonal_adjust`` does.

    adjusted, factor = seasonally_adjust(total, seasonal_method("STL"))

Confidential data (price quotes by outlet, survey microdata): ``Dataset.mark_confidential()`` marks a dataset
(``DatasetMeta.confidential``, kept in Parquet files and projects). ``Provenance.from_data`` then records how many
rows were used and dropped and why, never which (``dropped_rows`` counts by reason; no ``rows`` or ``presample``), with
the rows' labels withheld from warnings and messages, and the fingerprint kept; ``Provenance.from_inputs(...,
inputs=[data])`` marks a result made from such data. ``is_confidential(obj)`` tells a dataset or result so marked, and
``withhold_row_labels(texts, data)`` withholds the data's unit labels from the plugin's own messages.

1.15 adds ``open_archive(path, label="")``: a zip archive (a project, say) opened as pymetrix opens its own, checked
before anything in it is read, so a damaged or hostile file cannot fill the memory or name a file outside itself: too
many files, a file or the whole too large unpacked, a file packed far more tightly than real data, or a path that is
absolute or goes through ``..``, are refused with a ``SpecificationError``, as is a file that is not a zip archive.

    with open_archive(path) as z:
        manifest = json.loads(z.read("manifest.json"))

It also adds the trading calendar pymetrix counts days on (realised volatility, daily data with holidays):
``trading_calendar(index, holidays)`` (every trading day from the first in the index to the last),
``on_trading_calendar(series, holidays)`` (a series on it, a missing trading day a blank), ``next_trading_days(last,
horizon, observed, holidays)`` (the days a forecast covers), ``holiday_dates(holidays, start, end)`` (a list, a
string of dates, a pandas holiday calendar or a ``CustomBusinessDay`` as ISO dates) and ``weekdays_only(index)``.

    closed = holiday_dates(USFederalHolidayCalendar(), "2024-01-01", "2024-12-31")
    rv = on_trading_calendar(rv, closed)   # a missing trading day is a gap; a listed holiday is not a day
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

# the stable modules a plugin may import from, besides this one (their public names: none starting with "_")
STABLE = ("pymetrix", "pymetrix.extension", "pymetrix.errors", "pymetrix.data", "pymetrix.output", "pymetrix.figures",
          "pymetrix.estimation", "pymetrix.statespace", "pymetrix.metadata", "pymetrix.commands",
          "pymetrix.translation", "pymetrix.disclosure")  # pymetrix.translation: 1.11; pymetrix.disclosure: 1.13

# what plugins need from pymetrix's inside, under public names: name -> (module, attribute), loaded on first use
_PUBLIC = {
    "PluginInfo": ("pymetrix.plugins", "PluginInfo"),
    "plugin_context": ("pymetrix.plugins", "plugin_context"),
    "register": ("pymetrix.plugins", "register"),
    "api": ("pymetrix._api", "api"),  # @api("prefix:name"): a recorded, replayable call
    "make_call": ("pymetrix.calls", "make_call"),  # a dialog's call: make_call("prefix:name", output=..., **arguments)
    "Ref": ("pymetrix.codec", "Ref"),  # a workspace object by name, in a call
    "Command": ("pymetrix.commands.registry", "Command"),
    "Widget": ("pymetrix.commands.registry", "Widget"),
    "command": ("pymetrix.commands.registry", "command"),  # @command(menu="Menu/Item..."): a dialog
    "register_view": ("pymetrix.views", "register_view"),
    "figure_views": ("pymetrix.views", "_figure"),  # [("Graph", figure)] from a plot method, or [] without matplotlib
    "frame_table": ("pymetrix.views", "_frame_table"),  # a DataFrame as a Table view
    "views_frame": ("pymetrix.views", "_views_to_frame"),  # one view of a result as a DataFrame (for to_frame(view))
    "report_progress": ("pymetrix.progress", "report"),  # a long call's progress (the app's Cancel checks here too)
    "check_cancelled": ("pymetrix.progress", "check"),
    "add_help_topic": ("pymetrix.help", "add_topic"),
    "ReportTemplate": ("pymetrix.report", "ReportTemplate"),
    "numerical_hessian": ("pymetrix.estimation.numdiff", "hessian"),
    "point_estimate": ("pymetrix.estimation.params", "point"),  # a result's params: names, values and covariance
    "SessionEvent": ("pymetrix.commands.events", "SessionEvent"),  # 1.3: what happened to a session's history
    "SessionObserver": ("pymetrix.commands.events", "SessionObserver"),  # 1.3: register("observers", SessionObserver(...))
    "Actor": ("pymetrix.commands.events", "Actor"),  # 1.5: who took a step (SessionEvent.actor): a person or an agent
    "migration": ("pymetrix.commands.registry", "migration"),  # 1.4: @migration("prefix:dialog", 1), a dialog's old fields
    "call_migration": ("pymetrix._api", "call_migration"),  # 1.4: @call_migration("prefix:name", 1), a call's old arguments
    "renamed_arguments": ("pymetrix._api", "renamed_arguments"),  # 1.4: old keyword names, with a DeprecationWarning
    "random_number_generator": ("pymetrix._random", "generator"),
    "build_mcp_server": ("pymetrix.mcp_server", "build_server"),  # 1.8: pymetrix's MCP tools over a session that lives elsewhere (the app's)
    "MCPPolicy": ("pymetrix.mcp_server", "Policy"),  # 1.8: what those tools may do (code, file writes, network; the root folder)  # a numpy Generator from a seed, with the bit generator the user chose
    # 1.10: the core EViews reader's text helpers, for a plugin that translates EViews programs (offsets count from 0)
    "eviews_blank_comments": ("pymetrix.models.eviews", "_blank"),  # comments as spaces: every offset stays
    "eviews_statements": ("pymetrix.models.eviews", "_statements"),  # [(statement, offset)]; " _" joins lines
    "parse_eviews_expression": ("pymetrix.models.eviews", "_parse"),  # (text, base, vectors, comparison=False) -> a tree
    "render_eviews_expression": ("pymetrix.models.eviews", "_render"),  # a tree as convert_expression writes it
    "walk_eviews_expression": ("pymetrix.models.eviews", "_walk"),  # a tree's nodes, the root first
    "EViewsExpressionError": ("pymetrix.models.eviews", "_Refused"),  # a SpecificationError with .message, .at, .length
    "EViewsNumber": ("pymetrix.models.eviews", "_Num"),  # the tree's nodes: frozen dataclasses, each with .at
    "EViewsName": ("pymetrix.models.eviews", "_Ser"),  # a series or scalar at a lag: .name, .lag, .length
    "EViewsCoefficient": ("pymetrix.models.eviews", "_Coef"),  # c(2): .vector, .index
    "EViewsCall": ("pymetrix.models.eviews", "_Call"),  # .fn ("dlog", "@pch"), .args
    "EViewsNegative": ("pymetrix.models.eviews", "_Neg"),  # .x
    "EViewsBinary": ("pymetrix.models.eviews", "_Bin"),  # .op, .left, .right
    "EViewsBrackets": ("pymetrix.models.eviews", "_Par"),  # .x
    "Diagnostic": ("pymetrix.models.source_check", "Diagnostic"),  # a problem at a line and column (from 1), as check() reports
    "line_and_column": ("pymetrix.models.source_check", "line_and_column"),  # (text, offset) -> (line, column), both from 1
    # 1.11: the translation framework (the stable module pymetrix.translation has the rest), for a plugin that
    # translates programs written for other software
    "Translation": ("pymetrix.translation", "Translation"),  # a translation: script, report, run(session); subclassed per language
    "TranslationReport": ("pymetrix.translation", "TranslationReport"),  # a row per line: status, text, Python, reason
    "TranslationOutcome": ("pymetrix.translation", "Outcome"),  # one statement translated: status, reason, ops
    "TranslationPanelSpec": ("pymetrix.translation", "PanelSpec"),  # what a language's translation panel shows
    "translation_panel": ("pymetrix.translation", "translation_panel"),  # AppPanel(..., translation_panel(spec))
    # 1.12: renames that convert a value (renamed_arguments(alpha=("coverage", complement))), and migrations written
    # from the same renames
    "renamed_call": ("pymetrix._api", "renamed_call"),  # renamed_call("prefix:name", 1, old="new"): a call's migration
    "renamed_fields": ("pymetrix.commands.registry", "renamed_fields"),  # renamed_fields("prefix:dialog", 1, old="new")
    "complement": ("pymetrix._api", "complement"),  # 1 - x (a coverage as a size, and back), for a converting rename
    # 1.13: what the first-party plugins took from pymetrix's inside, under public names (tests/test_plugin_imports.py)
    "capture": ("pymetrix._capture", "capture"),  # with capture() as caught: a block's warnings recorded, then re-issued
    "blas_threads": ("pymetrix.threads", "blas_threads"),  # with blas_threads(): BLAS limited as set_blas_threads says
    "require": ("pymetrix.adapters", "require"),  # an optional library imported, or an ImportError saying how to install it
    "register_reader": ("pymetrix.io.registry", "register_reader"),  # register_reader(".ext" or "scheme", read[, connector])
    "sniff_data_file": ("pymetrix.io.registry", "sniff"),  # a data file's period and unit columns, as Load data guesses them
    "eviews_functions": ("pymetrix.models.eviews", "FUNCTIONS"),  # the EViews functions a series' formula translates: name -> (signature, meaning)
    "view_sections": ("pymetrix.views", "view_sections"),  # a result's views as [(title, Table or Figure)], plugins' views included
    "json_schema": ("pymetrix.schema", "json_schema"),  # the JSON Schema of a settings or command class, or a function's arguments
    "menu_label": ("pymetrix.wording", "menu_label"),  # a dialog's own label from its menu path ("Model/Solve..." -> "Solve...")
    # 1.14: what the official-statistics plugin needs from core (docs/design/official-statistics.md, section 3.5)
    "read_selected": ("pymetrix.io.selection", "read_part"),  # part of a large Parquet file or folder (columns=, where=, span=), the read recorded
    "scan_parquet": ("pymetrix.io.selection", "scan"),  # a Parquet file's columns, rows, row groups and each column's range, from its footer only
    "ParquetScan": ("pymetrix.io.selection", "ParquetScan"),  # what scan_parquet returns (.table(): one row per column)
    "ColumnSummary": ("pymetrix.io.selection", "ColumnSummary"),  # a column as ParquetScan describes it
    "parquet_fingerprint": ("pymetrix.io.selection", "fingerprint"),  # a Parquet file's (folder's) contents identified from its footers
    "conversion_matrix": ("pymetrix.disaggregation", "conversion_matrix"),  # C with C @ high = low: (low, high, "sum"/"average"/"first"/"last")
    "solve_balancing": ("pymetrix.reconciliation", "solve_balancing"),  # a table balanced to row, column and linear totals, moved as little as a criterion says
    "BALANCING_CRITERIA": ("pymetrix.reconciliation", "BALANCING_CRITERIA"),  # the named criteria: "least-squares", "weighted"
    "seasonally_adjust": ("pymetrix.seasonal", "adjust_series"),  # (adjusted, seasonal) of one series, as Dataset.seasonal_adjust computes them
    "seasonal_components": ("pymetrix.seasonal", "seasonal_components"),  # (adjusted, seasonal) of a dataset's series, within each entity
    "seasonal_apply": ("pymetrix.seasonal", "apply"),  # what Dataset.seasonal_adjust does: {name}_sa and {name}_seasonal added
    "seasonal_method": ("pymetrix.seasonal", "method"),  # a registered method by name, with settings: seasonal_method("X13"), plugins' included
    "seasonal_methods": ("pymetrix.seasonal", "methods"),  # the names of the methods there are
    "is_confidential": ("pymetrix._capture", "is_confidential"),  # a dataset marked confidential, or a result (provenance) made from one
    "withhold_row_labels": ("pymetrix._capture", "withhold_labels"),  # (texts, data): texts with the data's unit labels as "[withheld]"
    # 1.15: archives opened with pymetrix's own checks (pymetrix._archive)
    "open_archive": ("pymetrix._archive", "open_archive"),  # a zipfile.ZipFile, refused (SpecificationError) if too many files, too large unpacked or naming paths outside itself
    # 1.15: the trading calendar (pymetrix._calendar), so a plugin counts trading days as pymetrix does
    "trading_calendar": ("pymetrix._calendar", "trading_calendar"),  # (index, holidays=()) -> every trading day from the first to the last, or None undated
    "on_trading_calendar": ("pymetrix._calendar", "on_trading_calendar"),  # (series, holidays=()) -> the series on its trading days, a missing one blank
    "next_trading_days": ("pymetrix._calendar", "next_trading_days"),  # (last, horizon, observed, holidays=()) -> the next trading days
    "holiday_dates": ("pymetrix._calendar", "holiday_dates"),  # (holidays, start=None, end=None) -> sorted ISO dates
    "weekdays_only": ("pymetrix._calendar", "weekdays_only"),  # daily data observed on weekdays only (a weekend is not a gap)
}

__all__ = ["STABLE", "AppInterface", "AppPanel", "ExampleDataset", "MenuLayout", "ReportNote", "Workspace", *_PUBLIC]


def __getattr__(name: str) -> Any:
    if name in _PUBLIC:
        import importlib

        module, attr = _PUBLIC[name]
        value = getattr(importlib.import_module(module), attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pymetrix.extension' has no attribute {name!r}")


@dataclass(frozen=True)
class Workspace:
    """A stage of the work on the app's stage bar: its menus, panels and tool shortcuts."""

    key: str
    title: str
    menus: tuple[str, ...] | None  # the menus besides the ones always shown (None: every menu)
    docks: tuple[str, ...] | None  # the panels shown (None: as arranged)
    tools: tuple[str, ...]  # toolbar shortcuts: command class names, or "@" and an app action
    tip: str


@dataclass(frozen=True)
class ExampleDataset:
    """An example dataset a plugin ships: ``Dataset.example(name)`` reads the Parquet file at ``path``. ``path`` may be
    any path-like object; ``os.fspath`` is called on it only when the dataset is loaded, so it can download data the
    plugin may not redistribute into a cache on first use."""

    name: str
    description: str
    path: Any


@dataclass(frozen=True)
class MenuLayout:
    """The order of a plugin's own top menu: command class names, None for a separator, and (title, [entries]) for a
    submenu, as ``pymetrix.commands.menus.MENU_LAYOUT``. A plugin's dialogs in the core menus go at their end."""

    top: str
    entries: Sequence[Any] = ()
    label: str = ""

    def __post_init__(self) -> None:
        if not self.label:
            object.__setattr__(self, "label", self.top)


@dataclass(frozen=True)
class AppPanel:
    """A docked panel: its title, ``create(app) -> QWidget`` and where it docks first (left, right or bottom)."""

    title: str
    create: Callable[[AppInterface], Any]
    area: str = "right"
    label: str = ""

    def __post_init__(self) -> None:
        if self.area not in ("left", "right", "bottom"):
            from .errors import SpecificationError

            raise SpecificationError(f"a panel docks left, right or bottom, not {self.area!r}")
        if not self.label:
            object.__setattr__(self, "label", self.title)


@dataclass(frozen=True)
class ReportNote:
    """A line about each result a report exports (extension API 1.6): ``note(session, name)`` returns the line for the
    result called ``name``, or None for none. The lines go under ``heading``, before the appendix."""

    name: str
    heading: str
    note: Callable[[Any, str], str | None]


def _qt_owner(callback: Any) -> Any:
    """The Qt object ``callback`` is a method of (a panel's ``refresh``), or None (a plain function, or no Qt)."""
    owner = getattr(callback, "__self__", None)
    if owner is None:
        return None
    try:
        from PySide6.QtCore import QObject
    except ImportError:  # pragma: no cover - no Qt, so no panels
        return None
    return owner if isinstance(owner, QObject) else None


def _alive(obj: Any) -> bool:
    """``obj``'s C++ object is still there (False once Qt has deleted it)."""
    try:
        import shiboken6
    except ImportError:  # pragma: no cover
        return True
    return shiboken6.isValid(obj)


@dataclass
class AppInterface:
    """The desktop app as a plugin's panel sees it."""

    _session: Callable[[], Any]
    _selected: Callable[[], str | None]
    _open_dialog: Callable[[type, Any], Any]
    _run: Callable[[Any], Any]
    _status: Callable[[str], None]
    _listeners: list[Callable[[], None]] = field(default_factory=list)
    _open_demo: Callable[[str], None] | None = None  # 1.7; None: this app cannot open demos (open_demo says so)
    _closed: bool = False  # its window has closed (``_close``)

    @property
    def session(self) -> Any:
        """The open session (it changes when another project opens: read it each time)."""
        return self._session()

    def selected(self) -> str | None:
        """The name of the object selected in the Objects panel, if any."""
        return self._selected()

    def open_dialog(self, command_cls: type, initial: Any = None) -> Any:
        """Open a command's dialog, filled in from ``initial`` (a command); the user runs it, or not."""
        return self._open_dialog(command_cls, initial)

    def run(self, command: Any) -> Any:
        """Run a step as the app does: recorded, in the background with progress and Cancel, undoable, and refused
        while another step runs. Returns its result; raises its error."""
        return self._run(command)

    def status(self, message: str) -> None:
        """A message in the status bar."""
        self._status(message)

    def open_demo(self, name: str) -> None:
        """Open the demo project ``name`` (``pymetrix.demos()``) as it first was, as File → Open demo project does:
        the app asks to save unsaved work first, and nothing changes if the user cancels (extension API 1.7).

        Raises ``NotFoundError`` (with the demos there are) for an unknown name, and ``NotSupportedError`` from an
        interface made without a way to open demos; a panel written for 1.5 too checks for the method, or catches it."""
        if self._open_demo is None:
            from .errors import NotSupportedError

            raise NotSupportedError("this app cannot open demo projects from a panel: use File → Open demo project…")
        self._open_demo(name)

    def on_history_changed(self, callback: Callable[[], None]) -> None:
        """Call ``callback`` whenever a step is run, undone or the session replaced. A method of a Qt object (a
        panel's ``refresh``) is called while that object lives: once it is deleted it is dropped, not called."""
        if self._closed:
            return  # its window has closed: nothing of it follows the history any more
        self._listeners.append(callback)
        owner = _qt_owner(callback)
        if owner is not None:
            owner.destroyed.connect(lambda *_: self._drop(callback))

    def _drop(self, callback: Callable[[], None]) -> None:
        self._listeners[:] = [c for c in self._listeners if c is not callback and c != callback]

    def _close(self) -> None:
        """The app's window has closed: its panels stop following the history (a later window's code, run in the
        console all windows share, must not refresh a closed window's panels, whose widgets Qt may have deleted)."""
        self._closed = True
        self._listeners.clear()

    def _changed(self) -> None:
        if self._closed:
            return
        for callback in list(self._listeners):
            owner = _qt_owner(callback)
            if owner is not None and not _alive(owner):
                self._drop(callback)  # its panel is gone (deleted without the app seeing it): never touch its widgets
                continue
            try:
                callback()
            except Exception:  # noqa: BLE001 - a panel's mistake must not stop the app refreshing
                pass
