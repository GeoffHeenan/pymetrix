"""The rules the plugin reads text by, in pure Python: words, sentences and syllables (docs/design/text-plugin.md,
sections 3 and 4; decision 6: the plugin's own sentence splitter).

- ``words(text)``: the word tokens, with numbers kept whole ("2.5", "2%", "2026") and hyphenated and contracted words
  as one token ("inflation-targeting", "isn't");
- ``sentences(text)``: the sentences, split at full stops, question and exclamation marks followed by a capital, a
  digit or the end, except after abbreviations ("Mr.", "e.g.", "U.S." before a word that does not start a sentence)
  and initials; numbers such as "2.5" never split; a blank line and each item of a list end a sentence;
- ``syllables(word, counter)``: by the language's rules (``"rules"``) or by hyphenation with pyphen (``"pyphen"``,
  the ``[readability]`` extra), counting as textstat does with pyphen: one more than the hyphenation points.

``textstat_words`` and ``textstat_sentence_count`` count as textstat 0.7 does (its rules, rewritten here, so that the
plugin's readability can be compared with textstat's exactly; textstat is not a dependency).
"""

from __future__ import annotations

import functools
import re

from .lang import rules as language_rules

# a number (with decimals or thousands, a per cent sign), or a word (letters and digits, joined by apostrophes and
# hyphens inside it)
_TOKEN = re.compile(r"\d+(?:[.,]\d+)+%?|[^\W_]+(?:['’\-][^\W_]+)*%?")
_NUMBER = re.compile(r"^\d+(?:[.,]\d+)*%?$")
_YEAR = re.compile(r"^(?:18|19|20|21)\d\d$")
_QUARTER = re.compile(r"^[qh][1-4]$")


def words(text: str) -> list[str]:
    """The word tokens of ``text``, as written (case kept)."""
    return _TOKEN.findall(text)


def kind(word: str) -> str:
    """What a word token is: ``"year"``, ``"quarter"`` (Q1-Q4, H1-H2), ``"number"`` or ``"word"``."""
    t = word.lower()
    if _YEAR.match(t):
        return "year"
    if _QUARTER.match(t):
        return "quarter"
    if _NUMBER.match(t):
        return "number"
    return "word"


# -- sentences ------------------------------------------------------------------------------------------------------

_BLOCKS = re.compile(r"\n[ \t]*\n+")
_ITEM = re.compile(r"^\s*(?:[-*•–]|\(?\d{1,2}[.)]|\(?[a-z][.)])\s+")
_END = re.compile(r"[.!?]+[\"'’”)\]]*(?=\s|$)")
_NEXT = re.compile(r"\s+([\"'‘“(\[]*)(\S+)")


def _boundary(text: str, end: re.Match, rules: object) -> bool:
    after = _NEXT.match(text, end.end())
    if after is None:
        return text[end.end():].strip() == ""
    nxt = after.group(2)
    first = nxt[0]
    if not (first.isupper() or first.isdigit()):
        return False
    mark = end.group(0)
    if not mark.startswith(".") or mark.startswith(".."):
        return True
    start = end.start()
    word_start = start
    while word_start > 0 and not text[word_start - 1].isspace() and text[word_start - 1] not in "([\"'“":
        word_start -= 1
    word = text[word_start:start].lower()
    next_word = re.sub(r"\W+$", "", nxt).lower()
    starts = next_word in rules.SENTENCE_STARTERS
    if word in rules.NUMBERED:  # "No. 5" does not end a sentence; "No. We" does
        return not first.isdigit()
    if word in rules.ABBREVIATIONS:
        return word in rules.CAN_END and starts
    if len(word) == 1 and word.isalpha():  # an initial: "J. Smith"
        return starts
    if re.fullmatch(r"(?:[a-z]\.)+[a-z]", word):  # "a.b.c" initials or an abbreviation not listed
        return starts
    return True


@functools.lru_cache(maxsize=4096)
def _sentences(text: str, language: str) -> tuple[str, ...]:
    rules = language_rules(language)
    out: list[str] = []
    for block in _BLOCKS.split(text.replace("\r\n", "\n").replace("\r", "\n")):
        items: list[list[str]] = []
        for line in block.split("\n"):
            if not items or _ITEM.match(line):
                items.append([line])
            else:
                items[-1].append(line)
        for item in items:
            chunk = " ".join(part.strip() for part in item).strip()
            chunk = _ITEM.sub("", chunk, count=1) if _ITEM.match(chunk) else chunk
            begin = 0
            for end in _END.finditer(chunk):
                if _boundary(chunk, end, rules):
                    piece = chunk[begin:end.end()].strip()
                    if piece:
                        out.append(piece)
                    begin = end.end()
            rest = chunk[begin:].strip()
            if rest:
                out.append(rest)
    return tuple(s for s in out if words(s))


def sentences(text: str, language: str = "en") -> list[str]:
    """The sentences of ``text`` by the plugin's rules (pieces with no word are left out)."""
    return list(_sentences(text, language))


# -- syllables --------------------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _pyphen():
    try:
        import pyphen
    except ImportError as exc:
        raise ImportError('syllables="pyphen" uses pyphen: pip install "pymetrix-text[readability]" (or use '
                          'syllables="rules", the plugin\'s own)') from exc
    return pyphen.Pyphen(lang="en_US")


@functools.lru_cache(maxsize=65536)
def _pyphen_syllables(word: str) -> int:
    return len(_pyphen().positions(word)) + 1


def syllables(word: str, counter: str = "rules", language: str = "en") -> int:
    """The syllables of ``word``: by the language's rules, or ``"pyphen"``'s hyphenation points plus one (lower case,
    as textstat counts with pyphen)."""
    if counter == "pyphen":
        return _pyphen_syllables(word.lower())
    return language_rules(language).syllables(word)


# -- textstat 0.7's counting, rewritten (for the comparison with textstat; not its code) ---------------------------------

_NONCONTRACTION_APOSTROPHE = re.compile(r"'(?!(?:[tsd]|ve|ll|re))")
_PUNCTUATION = re.compile(r"[^\w\s']")
_TEXTSTAT_SENTENCE = re.compile(r"\b[^.!?]+[.!?]*", re.UNICODE)


def textstat_words(text: str) -> list[str]:
    """Words as textstat 0.7 lists them: apostrophes other than in contractions removed, then every other mark of
    punctuation (hyphens included, so "inflation-targeting" is one word), then split at white space."""
    return _PUNCTUATION.sub("", _NONCONTRACTION_APOSTROPHE.sub("", text)).split()


def textstat_sentence_count(text: str) -> int:
    """Sentences as textstat 0.7 counts them: runs of text ending in full stops, question or exclamation marks, less
    those of two words or fewer; at least one for any text."""
    if not text:
        return 0
    found = _TEXTSTAT_SENTENCE.findall(text)
    short = sum(1 for s in found if len(textstat_words(s)) <= 2)
    return max(1, len(found) - short)
