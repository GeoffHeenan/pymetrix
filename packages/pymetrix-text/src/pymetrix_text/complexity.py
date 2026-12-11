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
counts each of its words).

**Conceptual complexity** (``conceptual_complexity``; phase 2, docs/design/text-plugin.md, section 4 and decision 5)
adjusts the jargon share for how jargon is spread over topics and within each topic. The jargon list's categories are
the topics: each term belongs to one of T fixed topics (monetary policy, inflation, the labour market, ...), a
mapping the user supplies, not a fitted topic model. For a document with N words:

1. the jargon share, J = (jargon words) / N;
2. within each topic t, with W_t its jargon words and s_j its term j's share of them, the concentration
   psi_t = sqrt(sum_j s_j^2) (1 when one term is used, falling as more terms share the count), and the count scaled
   up as jargon disperses, W*_t = W_t / 2^(log10 psi_t): a tenfold fall in psi doubles the count;
3. a coverage weight for the T_d topics the document touches, Phi = log10(T + v) / (log10(T + v) - log10 T_d)
   (v = 90 by default, so that covering all of ten topics doubles the count; 1 for one topic);

and the index is (sum_t W*_t) x Phi / N. It equals the jargon share when a document uses one jargon term of one topic,
and grows as the same amount of jargon is spread over more terms and more topics. The construction follows a 2023
working paper on communicating complex central bank messages (McMahon and Naylor, draft), whose authors' permission
is to be asked before the measure is named after them (decision 5), so it is published under this neutral name.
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


# -- conceptual complexity -------------------------------------------------------------------------------------------------

CONCEPTUAL = ("conceptual_complexity", "jargon_share", "dispersed_jargon_share", "coverage_weight", "topics_covered")
CONCEPTUAL_DESCRIPTIONS = {
    "conceptual_complexity": "conceptual complexity: jargon adjusted for its spread over terms and topics, "
                             "(sum of W*_t) x Phi / words",
    "jargon_share": "share of words in the jargon list's entries, J",
    "dispersed_jargon_share": "jargon words scaled up within each topic as they disperse over terms, sum of W*_t / words",
    "coverage_weight": "the weight for the topics covered, Phi = log10(T + v) / (log10(T + v) - log10 T_d)",
    "topics_covered": "the jargon list's topics the document uses, T_d",
    "jargon_words": "words in the jargon list's entries", "words": "words in the document",
}


def concentration(counts: Sequence[float]) -> float:
    """psi = sqrt(sum of squared shares) of a topic's term counts (1 for one term)."""
    values = np.asarray([c for c in counts if c > 0], dtype=float)
    if not len(values):
        return float("nan")
    shares = values / values.sum()
    return float(np.sqrt((shares ** 2).sum()))


def coverage_weight(covered: int, topics: int, v: float = 90.0) -> float:
    """Phi = log10(T + v) / (log10(T + v) - log10 T_d); 1 when no or one topic is covered."""
    if covered <= 1:
        return 1.0
    top = np.log10(topics + v)
    return float(top / (top - np.log10(covered)))


@api("text:conceptual_complexity")
def conceptual_complexity(corpus: Corpus, jargon: Dictionary, coverage_v: float = 90.0, topics: int = 0,
                          count: str = "words", components: bool = True, name: str = "") -> Any:
    """Conceptual complexity by document: the share of jargon, scaled up as jargon spreads over more terms within a
    topic and over more topics (see the module's notes for the formula). ``jargon`` is a ``Dictionary`` whose
    categories are the topics, each term in one (your file of term and topic: ``Dictionary.read("jargon.csv")``;
    ``Dictionary.example("jargon")`` is a small list written for the example). ``topics`` is T, the number of topics
    (default: the list's categories); ``coverage_v`` is v; ``count``: ``"words"`` (a phrase counts each of its words,
    as the jargon share does) or ``"terms"`` (each use of an entry counts one). ``components`` keeps the jargon
    share, the dispersed share, the coverage weight and the topics covered beside the index; ``by_topic`` keeps each
    document's topics (W_t, the terms used, psi, W*_t)."""
    from pymetrix.errors import SpecificationError

    from .results import ConceptualComplexityResult

    if count not in ("words", "terms"):
        raise SpecificationError(f"count is 'words' or 'terms', not {count!r}")
    if coverage_v < 0:
        raise SpecificationError("coverage_v is 0 or more")
    owners: dict[str, list[str]] = {}
    for category, entries in jargon.entries.items():
        for e in entries:
            owners.setdefault(e, []).append(category)
    shared = sorted(e for e, cats in owners.items() if len(cats) > 1)
    if shared:
        raise SpecificationError(f"each jargon term belongs to one topic; {', '.join(map(repr, shared[:5]))} "
                                 f"{'is' if len(shared) == 1 else 'are'} in several")
    n_topics = int(topics) or len(jargon.categories)
    if n_topics < len(jargon.categories):
        raise SpecificationError(f"topics (T) is at least the jargon list's {len(jargon.categories)} categories")
    matcher = jargon.matcher()
    rows, evidence = [], []
    for d in corpus.documents:
        pieces = rules.sentences(d.text, corpus.language)
        plain = 0
        by_topic: dict[str, dict[str, float]] = {}
        words_in = 0
        for p in pieces:
            tokens = _words(p)
            plain += len(tokens)
            for start, end, entries, cats in matcher.find(tokens):
                weight = float(end - start) if count == "words" else 1.0
                words_in += end - start
                topic = sorted(cats)[0]
                term = "; ".join(entries)
                by_topic.setdefault(topic, {})
                by_topic[topic][term] = by_topic[topic].get(term, 0.0) + weight
        adjusted = 0.0
        jargon_count = 0.0
        for topic, terms in sorted(by_topic.items()):
            w = sum(terms.values())
            psi = concentration(list(terms.values()))
            scale = 2.0 ** np.log10(psi)
            adjusted += w / scale
            jargon_count += w
            evidence.append({"document": d.id, "topic": topic, "jargon": w, "terms_used": len(terms),
                             "concentration": psi, "scale": scale, "adjusted": w / scale,
                             "terms": ", ".join(sorted(terms))})
        covered = len(by_topic)
        phi = coverage_weight(covered, n_topics, coverage_v)
        rows.append((d.id, {"date": d.date,
                            "conceptual_complexity": adjusted * phi / plain if plain else np.nan,
                            "jargon_share": jargon_count / plain if plain else np.nan,
                            "dispersed_jargon_share": adjusted / plain if plain else np.nan,
                            "coverage_weight": phi, "topics_covered": float(covered),
                            "jargon_words": float(words_in), "words": float(plain)}))
    frame = pd.DataFrame([r for _, r in rows], index=pd.Index([i for i, _ in rows], name=corpus.level))
    measures = CONCEPTUAL if components else CONCEPTUAL[:1]
    frame = frame[["date", *measures, "jargon_words", "words"]]
    settings = {"jargon": jargon.name or "jargon list", "topics (T)": n_topics, "coverage v": coverage_v, "count": count,
                "units": "share of words"}
    prov = _provenance({"corpus": corpus.name, "documents": len(corpus), "corpus_fingerprint": corpus.fingerprint,
                        "jargon": jargon.record()},
                       {**settings, "formula": "(sum_t W_t / 2^(log10 psi_t)) x log10(T + v) / (log10(T + v) - log10 T_d)"
                                               " / words",
                        "construction": "after McMahon and Naylor (2023, draft); a neutral name until the authors agree"},
                       inputs=[corpus], wraps="pymetrix_text.conceptual_complexity")
    columns = ["document", "topic", "jargon", "terms_used", "concentration", "scale", "adjusted", "terms"]
    return ConceptualComplexityResult(frame, measures, name or "conceptual complexity", settings,
                                      CONCEPTUAL_DESCRIPTIONS, prov, by_topic=pd.DataFrame(evidence, columns=columns))
