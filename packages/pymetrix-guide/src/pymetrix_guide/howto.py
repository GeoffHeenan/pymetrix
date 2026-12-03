"""The task pages ("How do I…", ``pymetrix.howto``) as case studies: walkthroughs, listed under "How do I" in the
Guide panel.

Nothing is written by hand: pymetrix's ``howto.steps`` holds each page's steps in the app as the dialogs' commands (the
same table ``tests/test_how_do_i.py`` runs), and ``walkthrough(page)`` turns the page into an introduction (its
opening paragraph and "Before you start"), a step for each command of "In the app" (its dialog, filled in as the page
says, the check that its result exists, and the page's words on why and what to look for), a step for each part of
"In the app" that only reads a result, and its "Check the result" to close. A page that cannot be followed this way is
left out, with the reason (``pymetrix.howto.skipped()``).

Typed code (View → Immediate) is a step of the walkthrough too: **Show me** runs it as typed code (``RunCode``), a
recorded step as when it is typed. A page's files (its ``text <file name>`` blocks) are written to
``~/.pymetrix/howto/<page>`` (or under ``$PYMETRIX_HOME``) before a step that reads them is opened or run.
"""

from __future__ import annotations

from typing import Any

from .casestudy import CaseStudy, IntroPage, Step
from .checks import parse_check

__all__ = ["COURSE", "TOPIC", "skipped", "walkthroughs"]

COURSE = "How do I"  # the heading in the panel's list
TOPIC = "howto"  # meta key: the task page's help topic


def _study(w: Any) -> CaseStudy:
    steps = tuple(Step(s.title, s.text, s.command, dict(s.settings), parse_check(s.check) if s.check else None,
                       why=s.why, look=s.look) for s in w.steps)
    page = w.page
    summary = page.summary[:1].upper() + page.summary[1:] if page.summary else ""
    files = tuple((w.folder / name, text) for name, text in w.files.items()) if w.folder is not None else ()
    return CaseStudy(page.title, steps, closing=w.closing, path=page.path, meta={"course": COURSE, TOPIC: page.id},
                     intro=tuple(IntroPage(t, x) for t, x in w.intro), summary=summary, files=files, course=COURSE)


def walkthroughs() -> list[CaseStudy]:
    """Every task page that is a walkthrough, as a case study, in the pages' order ([] with a pymetrix that has none).
    A page whose walkthrough cannot be made is a case study with that problem, so the panel says so."""
    from pymetrix import howto

    if not hasattr(howto, "walkthrough_pages"):  # a pymetrix before the walkthroughs
        return []
    out = []
    for page in howto.walkthrough_pages():
        try:
            out.append(_study(howto.walkthrough(page)))
        except Exception as exc:  # noqa: BLE001 - one page must not take the others with it
            out.append(CaseStudy(page.title, (), path=page.path, problems=(f"the walkthrough could not be made: {exc}",),
                                 meta={"course": COURSE, TOPIC: page.id}, course=COURSE))
    return out


def skipped() -> dict[str, str]:
    """The task pages that are not walkthroughs: page title -> why."""
    from pymetrix import howto

    if not hasattr(howto, "skipped"):
        return {}
    titles = {p.id: p.title for p in howto.pages()}
    return {titles[topic]: why for topic, why in howto.skipped().items()}
