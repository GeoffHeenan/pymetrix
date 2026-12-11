"""English: the rules the plugin applies to English text, in one module (docs/design/text-plugin.md, decision 7).

Everything here was written for pymetrix-text: the abbreviations the sentence splitter does not end a sentence at,
the basic stop words, the negators, and the syllable rules. No published word list is copied. A second language is a
second module beside this one, with the same names (``pymetrix_text.lang``).
"""

from __future__ import annotations

import re

NAME = "English"

# Abbreviations written with a full stop that does not end a sentence (lower case, without the final stop).
ABBREVIATIONS = frozenset({
    # titles
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "rev", "hon", "gov", "gen", "sen", "rep", "messrs",
    # Latin and references
    "e.g", "i.e", "etc", "cf", "viz", "vs", "al", "approx", "ca", "ibid", "op", "no", "nos", "vol", "vols", "p", "pp",
    "fig", "figs", "ed", "eds", "ch", "sec", "para", "art", "est",
    # organisations
    "inc", "ltd", "co", "corp", "plc", "dept", "univ", "assn", "bros",
    # months
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    # places
    "u.s", "u.k", "e.u", "u.n", "u.s.a",
})

# Of those, the ones that stand for a word only before a number ("No. 5", "p. 12", "Vol. 3"): before anything else
# their full stop ends a sentence ("Will you cut rates? No. We will wait.").
NUMBERED = frozenset({"no", "nos", "p", "pp", "vol", "vols", "fig", "figs", "art", "sec", "para", "ch"})

# Of those, the ones that also end sentences ("... in the U.S. The Committee ..."): a sentence ends at one when the
# next word is one that starts sentences (SENTENCE_STARTERS).
CAN_END = frozenset({"etc", "u.s", "u.k", "e.u", "u.n", "u.s.a", "inc", "ltd", "co", "corp", "plc", "jr", "sr"})
SENTENCE_STARTERS = frozenset({
    "the", "this", "that", "these", "those", "it", "its", "we", "our", "they", "their", "he", "she", "i", "in", "on",
    "at", "for", "but", "and", "however", "there", "a", "an", "as", "inflation", "growth", "members", "committee",
})

# A short list of function words, written for the plugin: articles, pronouns, auxiliaries, prepositions and
# conjunctions. Negators and modal verbs are not in it, since tone and temporal rules need them.
STOPWORDS = frozenset("""
a an the and or but if then than so as of at by for from in into on onto to with within without about above below
over under between among through during before after since until upon off out up down via per
i me my mine we us our ours you your yours he him his she her hers it its they them their theirs
this that these those there here who whom whose which what when where why how
is am are was were be been being do does did doing has have had having
also just only very too quite rather such same other another each every both either any all some most more much many
few several own again further once
""".split())

# Words that negate what follows (tone's ``negation`` rule); a token ending in n't negates too.
NEGATORS = frozenset({"not", "no", "never", "neither", "nor", "none", "nobody", "nothing", "nowhere", "without",
                      "cannot", "hardly", "barely", "scarcely"})


def is_negator(word: str) -> bool:
    t = word.lower().replace("’", "'")
    return t in NEGATORS or t.endswith("n't")


# -- syllables ------------------------------------------------------------------------------------------------------

_VOWELS = re.compile(r"[aeiouy]+")
# vowel pairs spoken as two syllables, which the vowel groups count as one: among them "io" ("radio", "scenario";
# not "nation", "region", "union", "billion", "behaviour", where it is one vowel sound), "-tio" ending a word ("ratio",
# "patio"; not "nation", where "-tion" is one syllable) and "-ious" after a consonant that does not soften it
# ("obvious"; not "precious", "religious", "anxious"). A plural in "-ies" adds nothing: "policies" and "economies"
# have the syllables of "policy" and "economy".
_ADD = (re.compile(r"(?<![tcs])ia"), re.compile(r"ciat"), re.compile(r"(?:[^tscgnxl]|(?<!l)l)io(?!u)"), re.compile(r"tios?$"),
        re.compile(r"[^tscgx]ious$"), re.compile(r"(?<![gq])ua"), re.compile(r"iu"), re.compile(r"eo"),
        re.compile(r"[aeiou]ing$"), re.compile(r"ism$"), re.compile(r"ie[rt]$"))
# a final e not spoken ("rate", "measures", "raised"), one inside a word before a suffix ("statement", "closely"), and
# the final e of the first part of a compound ("households", "shareholders", "framework"; not "rework")
_SILENT = (re.compile(r"(?:[^aeiouyl]|[aeiouy]l)e$"), re.compile(r"[^aeiou]es$"), re.compile(r"[^aeioutd]ed$"),
           re.compile(r"[^aeioul]e(?:ments?|ly|ful|fully|ness|less)$"), re.compile(r"^fore"),
           re.compile(r"[aeiouy][^aeiouy]e(?:holds?|holders?|holding|works?|workers?)$"))
_KEEP_ES = re.compile(r"(?:[sxz]|[cs]h|[cg])es$")  # "rises", "taxes", "changes": the -es is spoken
_EXCEPTIONS = {"the": 1, "are": 1, "were": 1, "there": 1, "where": 1, "here": 1, "one": 1, "once": 1, "done": 1,
               "gone": 1, "some": 1, "come": 1, "more": 1, "every": 3, "everything": 4, "different": 3, "business": 2,
               "businesses": 3, "interest": 3, "interesting": 4, "evening": 2, "being": 2, "seeing": 2, "area": 3,
               "idea": 3, "real": 1, "really": 2, "create": 2, "created": 3, "creates": 2, "people": 2, "whole": 1, "while": 1,
               "fire": 1, "hire": 1, "via": 2, "euro": 2, "europe": 2, "pursue": 2, "continue": 3, "value": 2,
               "issue": 2, "issues": 2, "due": 1, "previous": 3, "various": 3, "serious": 3, "period": 3,
               "periods": 3, "quiet": 2, "science": 2, "client": 2, "toward": 2, "towards": 2, "ensure": 2,
               "measure": 2, "measures": 2, "future": 2, "pressure": 2, "pressures": 2, "average": 3, "averages": 4,
               "since": 1, "prices": 2, "rates": 1, "rate": 1, "makes": 1, "made": 1, "therefore": 2, "sometimes": 2}


def _word_syllables(word: str) -> int:
    if word in _EXCEPTIONS:
        return _EXCEPTIONS[word]
    if len(word) <= 3:
        return 1
    count = len(_VOWELS.findall(word))
    silent = 0
    for pattern in _SILENT:
        if pattern.search(word) and not (word.endswith("es") and _KEEP_ES.search(word)):
            silent += 1
    count -= min(silent, 1)
    for pattern in _ADD:
        if pattern.search(word):
            count += 1
    return max(1, count)


def syllables(word: str) -> int:
    """The syllables of a word, by rules (vowel groups, then silent and spoken endings, and a few exceptions). A
    hyphenated word counts its parts; a number counts as one syllable."""
    t = word.lower().replace("’", "'")
    if any(c.isdigit() for c in t):
        return 1
    parts = [re.sub(r"[^a-z]", "", p) for p in t.split("-")]
    return sum(_word_syllables(p) for p in parts if p) or 1
