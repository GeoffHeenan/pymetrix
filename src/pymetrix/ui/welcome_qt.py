"""The Start window's welcome tour (the records are ``pymetrix.ui.welcome``): a task chooser, the chosen task's card
(its title, a line of copy, its actions and its preview), and Previous and Next.

It never moves on its own: a task changes only when the user picks one (a click, the arrow keys in the chooser,
Previous or Next). The preview fades in over ``FADE_MS``, and changes at once where Edit → Preferences → Reduce
motion is ticked. The card puts its copy and actions beside the preview where there is room for both, and above it
where there is not (a narrow workspace, a large font): never a sideways scroll.

Each action is handed to the window's own operations (``routes``): a demo, a help topic or a dialog. An action that
is cancelled or fails leaves the Start window open, saying why where it failed. Nothing here installs or runs a
plugin; a demo whose dialogs are missing is shown disabled, saying which plugin it needs.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from . import metrics, theme
from .fit import WrapButton, WrapLabel
from .welcome import DEMOS, SLIDES, Action, Slide, asset_path

__all__ = ["ASK_LINK", "FADE_MS", "PreviewImage", "TaskButton", "WelcomeTour", "demo_note"]

FADE_MS = 180  # the preview's fade, in milliseconds
ASK_LINK = "Ask Assistant about this task"
HEADING = "What would you like to do?"
SUBTITLE = "Choose a task to see a preview of the result and find its guide."
PREVIEW_WIDTH = 520  # pixels, at most: a preview is drawn at 900 across, about twice this
COPY_CHARS = 30  # the copy beside the preview needs this many average characters across, or the card stacks
DEMO_CHARS = 32  # a demo's card needs this many average characters across for two columns of them


def demo_note(missing: dict[str, str]) -> str:
    """Why a demo cannot be opened here, in a few words: "Requires the macro plugin." for pymetrix-macro's dialogs."""
    if not missing:
        return ""
    from .._macro import DIALOG_NAMES, PLUGIN

    if all(name in DIALOG_NAMES or PLUGIN in why for name, why in missing.items()):
        return "Requires the macro plugin."
    return "Needs " + ", ".join(sorted(missing)) + ", not available here."


class PreviewImage(QtWidgets.QWidget):
    """A packaged preview, scaled to the width it is given (``PREVIEW_WIDTH`` at most) at its own proportions, sharp
    on a high-density screen. Its alternative text is its accessible description and tooltip."""

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.pixmap = QtGui.QPixmap()
        policy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.setAccessibleName("Preview")

    def set_image(self, path: Any, alt: str) -> bool:
        """Show the image at ``path`` (False, and nothing shown, where it cannot be read)."""
        self.pixmap = QtGui.QPixmap(str(path))
        self.setAccessibleDescription(alt)
        self.setToolTip(alt)
        self.updateGeometry()
        self.update()
        return not self.pixmap.isNull()

    def _ratio(self) -> float:
        return self.pixmap.height() / self.pixmap.width() if not self.pixmap.isNull() else 420 / 900

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt's name
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt's name
        return max(1, round(min(width, PREVIEW_WIDTH) * self._ratio()))

    def sizeHint(self) -> QtCore.QSize:  # noqa: N802 - Qt's name
        width = PREVIEW_WIDTH * 7 // 8
        return QtCore.QSize(width, self.heightForWidth(width))

    def minimumSizeHint(self) -> QtCore.QSize:  # noqa: N802 - Qt's name
        return QtCore.QSize(1, 1)

    def paintEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        if self.pixmap.isNull():
            return
        width = min(self.width(), PREVIEW_WIDTH)
        height = min(self.height(), round(width * self._ratio()))
        width = round(height / self._ratio())
        target = QtCore.QRect((self.width() - width) // 2, 0, width, height)
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawPixmap(target, self.pixmap)
        painter.end()


class TaskButton(WrapButton):
    """One task in the chooser: checkable, one of an exclusive group. As in a group of radio buttons, Tab stops at the
    chosen task only (Qt gives the others no tab focus); the arrow keys move to the task before or after it and choose
    it (Home and End: the first and the last)."""

    def __init__(self, slide: Slide, tour: WelcomeTour) -> None:
        super().__init__(slide.label)
        self.slide, self.tour = slide, tour
        self.setCheckable(True)
        self.setAutoDefault(False)
        self.setAccessibleName(f"{slide.label}: {slide.title}")
        self.setToolTip(slide.title)

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        key = event.key()
        steps = {QtCore.Qt.Key.Key_Left: -1, QtCore.Qt.Key.Key_Up: -1, QtCore.Qt.Key.Key_Right: 1, QtCore.Qt.Key.Key_Down: 1}
        if key in steps:
            self.tour.step(steps[key], focus=True)
        elif key in (QtCore.Qt.Key.Key_Home, QtCore.Qt.Key.Key_End):
            self.tour.show_slide(SLIDES[0 if key == QtCore.Qt.Key.Key_Home else -1].id, focus=True)
        else:
            super().keyPressEvent(event)
            return
        event.accept()


class _Chooser(QtWidgets.QWidget):
    """Buttons (the tasks; Previous, the position and Next) in a row that wraps onto more lines where it is narrow,
    each at its one-line width where it fits and wrapped to the row's width where even one is wider (a large font in a
    narrow workspace): its least width is a button's least, a few characters."""

    def __init__(self, buttons: list[Any], parent: Any = None, name: str = "Tasks") -> None:
        super().__init__(parent)
        self.buttons = buttons
        for b in buttons:
            b.setParent(self)
        policy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.setAccessibleName(name)

    def _gap(self) -> int:
        return metrics.px("tight")

    def _shown(self) -> list[Any]:
        return [b for b in self.buttons if not b.isHidden()]

    def _sizes(self, width: int) -> list[tuple[Any, QtCore.QSize]]:
        out = []
        for b in self._shown():
            hint = b.sizeHint()
            w = min(hint.width(), max(width, 1))
            out.append((b, QtCore.QSize(w, b.heightForWidth(w) if w < hint.width() else hint.height())))
        return out

    def _lines(self, width: int) -> list[list[tuple[Any, QtCore.QSize]]]:
        lines: list[list[tuple[Any, QtCore.QSize]]] = []
        used = 0
        for b, size in self._sizes(width):
            if lines and used + self._gap() + size.width() <= width:
                lines[-1].append((b, size))
                used += self._gap() + size.width()
            else:
                lines.append([(b, size)])
                used = size.width()
        return lines

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt's name
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt's name
        lines = self._lines(width)
        return sum(max(s.height() for _, s in line) for line in lines) + self._gap() * max(len(lines) - 1, 0)

    def sizeHint(self) -> QtCore.QSize:  # noqa: N802 - Qt's name
        shown = self._shown()
        width = sum(b.sizeHint().width() for b in shown) + self._gap() * max(len(shown) - 1, 0)
        return QtCore.QSize(width, self.heightForWidth(width))

    def minimumSizeHint(self) -> QtCore.QSize:  # noqa: N802 - Qt's name
        """A button's least width, and one line's height: the page's scroll area asks its height for its width (a
        least height of every button on a line of its own held the page far taller than its content)."""
        shown = self._shown()
        width = max((b.minimumSizeHint().width() for b in shown), default=0)
        return QtCore.QSize(width, max((b.sizeHint().height() for b in shown), default=0))

    def _place(self) -> None:
        y = 0
        for line in self._lines(self.width()):
            x = 0
            height = max(size.height() for _, size in line)
            for b, size in line:
                rect = QtCore.QRect(x, y, size.width(), height)
                b.setGeometry(QtWidgets.QStyle.visualRect(self.layoutDirection(), self.rect(), rect))
                x += size.width() + self._gap()
            y += height + self._gap()

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        super().resizeEvent(event)
        self._place()

    def event(self, event: Any) -> bool:
        done = super().event(event)
        if event.type() in (QtCore.QEvent.Type.LayoutRequest, QtCore.QEvent.Type.FontChange,
                            QtCore.QEvent.Type.StyleChange):
            self.updateGeometry()
            self._place()
        return done


class _Card(QtWidgets.QFrame):
    """The chosen task: its copy and actions beside its preview where both fit, above it where they do not; under
    them, the full width of the card, a task's own list (the Demos task's demo projects)."""

    def __init__(self, copy: Any, preview: Any, below: Any, parent: Any = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.setBackgroundRole(QtGui.QPalette.ColorRole.AlternateBase)  # set apart from the page, in any theme
        self.setAutoFillBackground(True)
        outer = QtWidgets.QVBoxLayout(self)
        metrics.set_margins(outer, "section")
        metrics.set_spacing(outer, "section")
        self.outer = outer
        top = QtWidgets.QWidget()
        self.box = QtWidgets.QBoxLayout(QtWidgets.QBoxLayout.Direction.TopToBottom, top)
        self.box.setContentsMargins(0, 0, 0, 0)
        metrics.set_spacing(self.box, "section")
        self.copy, self.preview, self.below = copy, preview, below
        self.box.addWidget(copy, 46)
        self.box.addWidget(preview, 54)
        outer.addWidget(top)
        outer.addWidget(below)

    def wide_enough(self, width: int) -> bool:
        """Room for the copy and the preview side by side in ``width`` pixels."""
        m = self.outer.contentsMargins()
        copy = COPY_CHARS * self.fontMetrics().averageCharWidth()
        return width - m.left() - m.right() - self.box.spacing() >= copy + PREVIEW_WIDTH // 2

    def arrange(self, width: int) -> None:
        side = self.wide_enough(width)
        wanted = QtWidgets.QBoxLayout.Direction.LeftToRight if side else QtWidgets.QBoxLayout.Direction.TopToBottom
        if self.box.direction() != wanted:  # the copy and its actions first either way
            self.box.setDirection(wanted)
            self._settle_scroll_area()

    def _settle_scroll_area(self) -> None:
        """The page's least height changes with the direction: its scroll area takes the new one now, not a few turns
        of the event loop later (meanwhile the page would be squashed below its least height)."""
        from .fit import FitScrollArea

        owner = self.parentWidget()
        while owner is not None and not isinstance(owner, FitScrollArea):
            if owner.layout() is not None:
                owner.layout().invalidate()
            owner = owner.parentWidget()
        if owner is not None:
            owner._hold_minimum()
            QtCore.QCoreApplication.sendEvent(owner, QtCore.QEvent(QtCore.QEvent.Type.LayoutRequest))

    def side_by_side(self) -> bool:
        return self.box.direction() == QtWidgets.QBoxLayout.Direction.LeftToRight

    def minimumSizeHint(self) -> QtCore.QSize:  # noqa: N802 - Qt's name
        """As least as tall as stacked, whichever way it is laid out now: the page's least height does not change
        when the card turns (it would be squashed until its scroll area caught up)."""
        least = super().minimumSizeHint()
        m = self.outer.contentsMargins()
        parts = [w.minimumSizeHint().height() for w in (self.copy, self.preview, self.below) if not w.isHidden()]
        stacked = sum(parts) + self.box.spacing() * max(len(parts) - 1, 0) + m.top() + m.bottom() + 2 * self.frameWidth()
        return QtCore.QSize(least.width(), max(least.height(), stacked))

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        self.arrange(event.size().width())
        super().resizeEvent(event)


class _DemoGrid(QtWidgets.QWidget):
    """The demo projects as cards, two columns where two fit side by side (``DEMO_CHARS`` average characters each),
    else one; each card as tall as its row's tallest."""

    def __init__(self, cards: list[Any], parent: Any = None) -> None:
        super().__init__(parent)
        self.cards = cards
        self.grid = QtWidgets.QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        metrics.set_spacing(self.grid, "normal")
        self.columns = 0
        self.setAccessibleName("Demo projects")
        self.arrange(2)

    def columns_for(self, width: int) -> int:
        least = DEMO_CHARS * self.fontMetrics().averageCharWidth()
        return 2 if width >= 2 * least + self.grid.horizontalSpacing() else 1

    def arrange(self, columns: int) -> None:
        if columns == self.columns:
            return
        self.columns = columns
        for card in self.cards:
            self.grid.removeWidget(card)
        for k, card in enumerate(self.cards):
            self.grid.addWidget(card, k // columns, k % columns)
        for c in range(2):
            self.grid.setColumnStretch(c, 1 if c < columns else 0)

    def minimumSizeHint(self) -> QtCore.QSize:  # noqa: N802 - Qt's name
        """A card's: the same whichever number of columns it has now (see ``_Card.minimumSizeHint``); its height for
        its width is what the page's scroll area asks."""
        hints = [c.minimumSizeHint() for c in self.cards]
        return QtCore.QSize(max((h.width() for h in hints), default=0), max((h.height() for h in hints), default=0))

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        super().resizeEvent(event)
        wanted = self.columns_for(event.size().width())
        if wanted != self.columns:
            QtCore.QTimer.singleShot(0, lambda: self._rearrange(wanted))

    def _rearrange(self, columns: int) -> None:
        try:
            self.arrange(columns)
        except RuntimeError:  # closed meanwhile
            pass


class WelcomeTour(QtWidgets.QWidget):
    """The tour. ``routes``: ``demo(name)``, ``topic(id)`` and ``dialog(command name)`` (each the window's own way of
    doing it; a dialog's returns whether it ran a step); ``missing(name)``, what a demo cannot have here
    (``pymetrix.demos.missing``); ``assistant()``, whether the Assistant panel can be asked, and ``ask(slide)``, open its
    Ask with the slide's question; ``reduce_motion()``, whether to change the preview at once."""

    changed = QtCore.Signal(str)  # the slide shown, by id

    def __init__(self, routes: dict[str, Callable[..., Any]], parent: Any = None) -> None:
        super().__init__(parent)
        self.routes = routes
        self.slides = SLIDES
        self.index = 0
        self.unavailable = {s.primary.target: demo_note(routes["missing"](s.primary.target)) for s in SLIDES
                            if s.primary is not None and s.primary.kind == "demo"}  # checked once, as the page opens
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        metrics.set_spacing(layout, "normal")
        heading = WrapLabel(f"<h2>{HEADING}</h2>")
        heading.setTextFormat(QtCore.Qt.TextFormat.RichText)
        subtitle = WrapLabel(SUBTITLE)
        subtitle.setStyleSheet(theme.muted_css())
        layout.addWidget(heading)
        layout.addWidget(subtitle)
        self.group = QtWidgets.QButtonGroup(self)
        self.group.setExclusive(True)
        self.tasks = [TaskButton(s, self) for s in SLIDES]
        for k, b in enumerate(self.tasks):
            self.group.addButton(b, k)
        self.group.idClicked.connect(lambda k: self.show_slide(SLIDES[k].id))
        self.chooser = _Chooser(self.tasks)
        layout.addWidget(self.chooser)

        copy = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(copy)
        column.setContentsMargins(0, 0, 0, 0)
        metrics.set_spacing(column, "normal")
        self.title = WrapLabel()
        self.title.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        big = self.title.font()
        big.setBold(True)
        big.setPointSizeF(big.pointSizeF() * 1.6 if big.pointSizeF() > 0 else 16)
        self.title.setFont(big)
        self.title.LEAST_CHARS = 3  # its font is larger: as narrow as the page's other text at its least
        self.title.setAccessibleName("Task")
        self.copy = WrapLabel()
        self.copy.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.primary, self.secondary = WrapButton(), WrapButton()
        bold = self.primary.font()
        bold.setBold(True)
        self.primary.setFont(bold)
        self.primary.setDefault(True)
        self.primary.clicked.connect(lambda: self.run(self.primary.action))
        self.secondary.clicked.connect(lambda: self.run(self.secondary.action))
        self.actions_row = _Chooser([self.primary, self.secondary], name="Actions")  # side by side where both fit
        self.note = WrapLabel()
        self.note.setStyleSheet(theme.muted_css())
        self.note.setObjectName("welcomeNote")
        self.problem = WrapLabel()
        self.problem.setStyleSheet(theme.css("error"))
        self.problem.setObjectName("welcomeProblem")
        self.ask = WrapLabel(f'<a href="ask" style="color: {theme.name("link")}">{ASK_LINK}</a>')  # readable in any theme
        self.ask.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.ask.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.LinksAccessibleByMouse
                                         | QtCore.Qt.TextInteractionFlag.LinksAccessibleByKeyboard)
        self.ask.setToolTip("opens the Assistant panel's Ask with a question about this task, for you to edit and "
                            "send; nothing is sent until you choose Ask")
        self.ask.linkActivated.connect(lambda _=None: self.ask_assistant())
        self.demo_rows = self._demo_cards()
        self.demo_list = _DemoGrid(list(self.demo_rows.values()))
        for w in (self.title, self.copy, self.actions_row, self.note, self.problem, self.ask):
            column.addWidget(w)
        column.addStretch()

        preview = QtWidgets.QFrame()
        preview.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        preview.setBackgroundRole(QtGui.QPalette.ColorRole.Base)
        preview.setAutoFillBackground(True)
        inside = QtWidgets.QVBoxLayout(preview)
        metrics.set_margins(inside, "normal")
        metrics.set_spacing(inside, "tight")
        caption = WrapLabel("Preview")
        caption.setStyleSheet(theme.muted_css())
        self.image = PreviewImage()
        inside.addWidget(caption)
        inside.addWidget(self.image)
        inside.addStretch()
        self.preview = preview
        self.card = _Card(copy, preview, self.demo_list)
        layout.addWidget(self.card)

        self.previous, self.next = WrapButton("← Previous"), WrapButton("Next →")
        self.previous.setAccessibleName("Previous task")
        self.next.setAccessibleName("Next task")
        self.position = WrapLabel()
        self.position.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.previous.clicked.connect(lambda: self.step(-1))
        self.next.clicked.connect(lambda: self.step(1))
        self.nav = _Chooser([self.previous, self.position, self.next], name="Previous and next")
        layout.addWidget(self.nav)

        self.fade_effect = QtWidgets.QGraphicsOpacityEffect(self.image)
        self.fade_effect.setOpacity(1.0)
        self.image.setGraphicsEffect(self.fade_effect)
        self.fade = QtCore.QPropertyAnimation(self.fade_effect, b"opacity", self)
        self.fade.setDuration(FADE_MS)
        self.fade.setStartValue(0.0)
        self.fade.setEndValue(1.0)
        self.show_slide(SLIDES[0].id)

    # -- the slides

    def current(self) -> Slide:
        return self.slides[self.index]

    def step(self, by: int, focus: bool = False) -> None:
        """The task ``by`` places on (Previous and Next stop at the ends)."""
        self.show_slide(self.slides[max(0, min(len(self.slides) - 1, self.index + by))].id, focus=focus)

    def show_slide(self, id: str, focus: bool = False) -> None:
        """Show the slide ``id``; ``focus``: move the keyboard focus to its task in the chooser."""
        index = next(k for k, s in enumerate(self.slides) if s.id == id)
        changed = index != self.index or not self.title.text()
        self.index = index
        s = self.slides[index]
        self.tasks[index].setChecked(True)
        for k, b in enumerate(self.tasks):
            f = b.font()
            f.setBold(k == index)
            b.setFont(f)
        if focus:
            self.tasks[index].setFocus(QtCore.Qt.FocusReason.OtherFocusReason)
        self.title.setText(s.title)
        self.copy.setText(s.copy)
        primary, secondary, note = s.primary, s.secondary, ""
        if primary is not None and primary.kind == "demo" and self.unavailable.get(primary.target):
            primary, secondary, note = secondary, None, s.note or self.unavailable[primary.target]  # the guide, promoted
        self._set_action(self.primary, primary)
        self._set_action(self.secondary, secondary)
        self.actions_row.updateGeometry()
        self.note.setText(note)
        self.note.setVisible(bool(note))
        self.problem.clear()
        self.problem.setVisible(False)
        self.ask.setVisible(self.assistant_available())
        self.demo_list.setVisible(s.id == DEMOS)  # the Demos task: its list, the card's width, and no preview
        self.preview.setVisible(bool(s.asset))
        if s.asset:
            self.image.set_image(asset_path(s), s.alt)
        self.position.setText(f"{index + 1} of {len(self.slides)}")
        self.position.setAccessibleName(f"Task {index + 1} of {len(self.slides)}: {s.label}")
        self.previous.setEnabled(index > 0)
        self.next.setEnabled(index < len(self.slides) - 1)
        if changed:
            self._fade_in()
            self.changed.emit(s.id)

    def _set_action(self, button: Any, action: Action | None) -> None:
        button.action = action
        button.setVisible(action is not None)
        if action is not None:
            button.setText(action.label)
            button.setToolTip(action.tip)

    def _fade_in(self) -> None:
        """The preview fades in, unless motion is reduced (then it is there at once)."""
        self.fade.stop()
        reduce = self.routes.get("reduce_motion")
        if reduce is not None and reduce():
            self.fade_effect.setOpacity(1.0)
            return
        self.fade.start()

    def stop(self) -> None:
        """Stop the fade (the Start window is closing): nothing left running."""
        self.fade.stop()
        self.fade_effect.setOpacity(1.0)

    # -- the demos

    def _demo_cards(self) -> dict[str, Any]:
        """A card per demo: its title (its name, as Python opens it, in small text under it and in the tooltip), what
        it shows, why it cannot be opened here if so, and Open (greyed where its plugin is missing)."""
        from ..demos import demos, title

        out = {}
        for name, text in demos().items():
            card = QtWidgets.QFrame()
            card.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
            card.setBackgroundRole(QtGui.QPalette.ColorRole.Base)
            card.setAutoFillBackground(True)
            card.setToolTip(f"{name}: pymetrix.demo({name!r}) in Python")
            inside = QtWidgets.QVBoxLayout(card)
            metrics.set_margins(inside, "normal")
            metrics.set_spacing(inside, "tight")
            why = demo_note(self.routes["missing"](name))
            heading = WrapLabel(f"<b>{_escape(title(name))}</b>")
            heading.setTextFormat(QtCore.Qt.TextFormat.RichText)
            code = WrapLabel(_breakable(name))
            code.setTextFormat(QtCore.Qt.TextFormat.RichText)
            code.setStyleSheet(theme.muted_css())
            small = code.font()
            small.setPointSizeF(small.pointSizeF() * 0.85 if small.pointSizeF() > 0 else 8)
            code.setFont(small)
            code.setAccessibleName(f"Demo id {name}")
            description = WrapLabel(text)
            description.setTextFormat(QtCore.Qt.TextFormat.PlainText)
            note = WrapLabel(why)
            note.setStyleSheet(theme.muted_css())
            note.setVisible(bool(why))
            button = WrapButton("Open")
            button.setAccessibleName(f"Open demo {title(name)}")
            button.setToolTip(why or f"open the demo project {name}")
            button.setEnabled(not why)
            button.clicked.connect(lambda _=False, n=name: self.run(Action("demo", n, f"Open demo {n}")))
            for w in (heading, code, description, note):
                inside.addWidget(w)
            inside.addStretch()
            inside.addWidget(button, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
            card.heading, card.code, card.description, card.button, card.note = heading, code, description, button, why
            card.label = description
            out[name] = card
        return out

    # -- doing it

    def run(self, action: Action | None) -> Any:
        """Do ``action`` with the window's own operation for it. A failure is said under the actions (and the Start
        window stays); a cancelled one changes nothing."""
        if action is None:
            return None
        self.problem.setVisible(False)
        try:
            return self.routes[action.kind](action.target)
        except Exception as exc:  # noqa: BLE001 - said on the card; the Start window stays open
            self.problem.setText(f"Could not {action.label[:1].lower()}{action.label[1:].rstrip('…')}: {exc}")
            self.problem.setVisible(True)
            return None

    def assistant_available(self) -> bool:
        """The Assistant panel is there and no course turns it off (asked each time a slide is shown)."""
        available = self.routes.get("assistant")
        return bool(available is not None and available())

    def ask_assistant(self) -> None:
        """Open the Assistant's Ask with this task's question (to edit and send: nothing is sent here)."""
        ask = self.routes.get("ask")
        if ask is not None:
            ask(self.current())


def _escape(text: str) -> str:
    import html

    return html.escape(text)


def _breakable(name: str) -> str:
    """A demo's name with a place to break after each underscore (a narrow window, a large font)."""
    return _escape(name).replace("_", "_\u200b")
