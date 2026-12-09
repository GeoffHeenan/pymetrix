"""The language rules, one module per language (English only for now: docs/design/text-plugin.md, decision 7).

Each module names ``NAME``, ``ABBREVIATIONS``, ``NUMBERED``, ``CAN_END``, ``SENTENCE_STARTERS``, ``STOPWORDS``,
``NEGATORS``, ``is_negator(token)`` and ``syllables(token)``. A second language is a second module registered in ``LANGUAGES``.
"""

from __future__ import annotations

from types import ModuleType

from . import en

LANGUAGES: dict[str, ModuleType] = {"en": en}


def rules(language: str = "en") -> ModuleType:
    """The rules of ``language`` (an ISO 639-1 code)."""
    from pymetrix.errors import SpecificationError

    try:
        return LANGUAGES[language]
    except KeyError:
        raise SpecificationError(f"language {language!r} has no rules yet; there are rules for "
                                 f"{', '.join(sorted(LANGUAGES))} (pymetrix_text.lang)") from None
