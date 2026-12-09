"""Readability and jargon (docs/design/text-plugin.md, section 4, "Complexity").

Flesch-Kincaid grade = 0.39 x words per sentence + 11.8 x syllables per word - 15.59 (Kincaid et al. 1975); Flesch
reading ease = 206.835 - 1.015 x words per sentence - 84.6 x syllables per word (Flesch 1948). Both depend on how
sentences, words and syllables are counted, so the counters are settings, named in provenance:

- ``sentences="rules"``: the plugin's sentence rules and words (``pymetrix_text.rules``); ``"textstat"``: textstat
  0.7's rules (runs of text ending in . ! or ?, those of two words or fewer not counted; punctuation, hyphens included,
  removed before words are split at spaces), rewritten in the plugin so that its numbers can be compared with
  textstat's;
- ``syllables="rules"``: the language's syllable rules; ``"pyphen"``: hyphenation points plus one, as textstat counts
  with pyphen (the ``[readability]`` extra).

The jargon share is the share of words in a jargon list's entries (a ``Dictionary``, from the user's file: a phrase
counts each of its words). The conceptual complexity index (jargon adjusted for how it is spread across topics)
comes in phase 2.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from pymetrix.extension import api

from . import rules
from .corpus import Corpus, _provenance
from .dictionary import Dictionary, _words

MEASURES = ("flesch_kincaid", "reading_ease", "words", "sentences", "syllables", "words_per_sentence",
            "syllables_per_word", "jargon_share")
DEFAULT = ("flesch_kincaid", "reading_ease", "words", "words_per_sentence")
DESCRIPTIONS = {
    "flesch_kincaid": "Flesch-Kincaid grade: 0.39 words per sentence + 11.8 syllables per word - 15.59",
    "reading_ease": "Flesch reading ease: 206.835 - 1.015 words per sentence - 84.6 syllables per word",
    "words": "words in the document", "sentences": "sentences in the document", "syllables": "syllables in the document",
    "words_per_sentence": "words per sentence", "syllables_per_word": "syllables per word",
    "jargon_share": "share of words in the jargon list's entries", "jargon_words": "words in the jargon list's entries",
}


def flesch_kincaid(words: float, sentences: float, syllables: float) -> float:
    """The Flesch-Kincaid grade from the counts."""
    if not words or not sentences:
        return float("nan")
    return 0.39 * words / sentences + 11.8 * syllables / words - 15.59


def reading_ease(words: float, sentences: float, syllables: float) -> float:
    """Flesch reading ease from the counts."""
    if not words or not sentences:
        return float("nan")
    return 206.835 - 1.015 * words / sentences - 84.6 * syllables / words


def counts(text: str, sentences: str = "rules", syllables: str = "rules", language: str = "en") -> tuple[int, int, int]:
    """(words, sentences, syllables) of ``text`` by the counters named."""
    if sentences == "textstat":
        words = rules.textstat_words(text)
        n_sentences = rules.textstat_sentence_count(text)
        tokens = [w.lower() for w in words]
    else:
        pieces = rules.sentences(text, language)
        tokens = [w for s in pieces for w in rules.words(s)]
        words, n_sentences = tokens, len(pieces)
    n_syllables = sum(rules.syllables(t, syllables, language) for t in tokens)
    return len(words), n_sentences, n_syllables


@api("text:complexity")
def complexity(corpus: Corpus, measures: Sequence[str] | None = None, jargon: Dictionary | None = None,
               syllables: str = "rules", sentences: str = "rules", name: str = "") -> Any:
    """Readability and jargon by document: ``measures`` from ``"flesch_kincaid"``, ``"reading_ease"``, ``"words"``,
    ``"sentences"``, ``"syllables"``, ``"words_per_sentence"``, ``"syllables_per_word"`` and ``"jargon_share"``
    (default: the first two, words and words per sentence, and the jargon share when ``jargon`` is given: a
    ``Dictionary`` of jargon, from your own file). ``syllables`` (``"rules"`` or ``"pyphen"``) and ``sentences``
    (``"rules"`` or ``"textstat"``) choose the counters (see the module's notes)."""
    from pymetrix.errors import SpecificationError

    from .results import ComplexityResult

    chosen = tuple(measures) if measures else DEFAULT + (("jargon_share",) if jargon is not None else ())
    unknown = [m for m in chosen if m not in MEASURES]
    if unknown:
        raise SpecificationError(f"no measure {', '.join(map(repr, unknown))}; the measures are {', '.join(MEASURES)}")
    if "jargon_share" in chosen and jargon is None:
        raise SpecificationError("the jargon share needs a jargon list: jargon=Dictionary.read('your_jargon.csv')")
    if syllables not in ("rules", "pyphen") or sentences not in ("rules", "textstat"):
        raise SpecificationError("syllables is 'rules' or 'pyphen'; sentences is 'rules' or 'textstat'")
    matcher = jargon.matcher() if jargon is not None else None
    rows = []
    for d in corpus.documents:
        w, s, y = counts(d.text, sentences, syllables, corpus.language)
        row = {"date": d.date, "flesch_kincaid": flesch_kincaid(w, s, y), "reading_ease": reading_ease(w, s, y),
               "words": float(w), "sentences": float(s), "syllables": float(y),
               "words_per_sentence": w / s if s else np.nan, "syllables_per_word": y / w if w else np.nan}
        if matcher is not None:
            pieces = rules.sentences(d.text, corpus.language)
            jw = sum(end - start for p in pieces for start, end, _, _ in matcher.find(_words(p)))
            plain = sum(len(_words(p)) for p in pieces)
            row["jargon_words"] = float(jw)
            row["jargon_share"] = jw / plain if plain else np.nan
        rows.append((d.id, row))
    frame = pd.DataFrame([r for _, r in rows], index=pd.Index([i for i, _ in rows], name=corpus.level))
    keep = ["date", *dict.fromkeys([*chosen, "words", "sentences", "syllables",
                                     *(["jargon_words"] if matcher is not None else [])])]
    frame = frame[[c for c in keep if c in frame.columns]]
    counters = {"sentences": "the plugin's rules" if sentences == "rules" else "textstat 0.7's rules (rewritten)",
                "syllables": "the plugin's English rules" if syllables == "rules" else "pyphen (hyphenation points + 1)"}
    settings = {**counters, "measures": ", ".join(chosen), **({"jargon": jargon.name} if jargon is not None else {})}
    prov = _provenance({"corpus": corpus.name, "documents": len(corpus), "corpus_fingerprint": corpus.fingerprint,
                        **({"jargon": jargon.record()} if jargon is not None else {})},
                       {**settings, "formulas": "Kincaid et al. (1975); Flesch (1948)"},
                       inputs=[corpus], wraps="pymetrix_text.complexity")
    return ComplexityResult(frame, chosen, name or "complexity", settings, DESCRIPTIONS, prov)
