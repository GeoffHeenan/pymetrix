"""``Corpus``: documents with ids, dates and metadata, read from files, cleaned, selected, split into sentences and
paired (docs/design/text-plugin.md, sections 3-5).

A corpus is immutable: ``clean``, ``where``, ``sentences``, ``pseudonymise`` and ``mark_confidential`` return new
ones, and each is a recorded call (``text:corpus.read``, ``text:corpus.clean``, ...), so a session's steps replay.

**Kept by reference or embedded** (decision 3). ``Corpus.read`` records each file it read with the SHA-256 of its text,
and the corpus's ``fingerprint`` of them all. By default a project keeps only that: opening it reads the files again,
and a file that has changed since (the ``fingerprint`` given no longer matches) is reported with a ``CorpusChanged``
warning; a missing file stops the step with an error naming it. With ``embed=True`` the files are read as pymetrix
reads model files, so the project keeps a copy of each and opens without them (``pymetrix.extension.read_model_file``).
"""

from __future__ import annotations

import csv
import functools
import hashlib
import html.parser
import io
import json
import re
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from pathlib import Path
from typing import Any, ClassVar, Literal

import pandas as pd

from pymetrix.extension import api

from . import rules
from ._version import __version__
from .lang import rules as language_rules

PLUGIN_LABEL = f"pymetrix-text {__version__}"
TEXT_FILES = (".txt", ".md", ".html", ".htm")
TABLE_FILES = (".csv", ".tsv", ".json", ".jsonl", ".ndjson")


class CorpusChanged(UserWarning):
    """A corpus kept by reference has changed since its fingerprint was recorded: a file was edited, added or removed,
    so measures made from it now differ from those made before."""


# -- cleaning ------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Cleaning:
    """How a corpus's words become terms (docs/design/text-plugin.md, section 3, "cleaning keeps numbers and dates").

    ``lowercase``: fold case. ``numbers``: ``"keep"`` numbers as they are ("2.5", "2%"), fold them to ``<num>``
    (``"placeholder"``) or ``"drop"`` them; ``dates`` the same for years (to ``<year>``) and quarters such as Q3 (to
    ``<quarter>``). ``stopwords``: ``"basic"`` (the plugin's own short list of function words, in its language's rules)
    or ``"none"``; ``extra_stopwords`` are left out too. ``min_length``: words shorter than this many characters are
    left out (numbers and dates are not). ``strip_boilerplate``: regular expressions whose matches are taken out of the
    text itself (headers, disclaimers), before anything is counted. Punctuation is never a term.
    """

    lowercase: bool = True
    numbers: Literal["keep", "placeholder", "drop"] = "keep"
    dates: Literal["keep", "placeholder", "drop"] = "keep"
    stopwords: Literal["basic", "none"] = "basic"
    extra_stopwords: tuple[str, ...] = ()
    min_length: int = 2
    strip_boilerplate: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        from pymetrix.errors import SpecificationError

        for name in ("extra_stopwords", "strip_boilerplate"):  # tuples, whatever sequence was given (a saved list)
            value = getattr(self, name)
            object.__setattr__(self, name, (value,) if isinstance(value, str) else tuple(value))
        for name in ("numbers", "dates"):
            if getattr(self, name) not in ("keep", "placeholder", "drop"):
                raise SpecificationError(f"Cleaning.{name} is 'keep', 'placeholder' or 'drop', not {getattr(self, name)!r}")
        if self.stopwords not in ("basic", "none"):
            raise SpecificationError(f"Cleaning.stopwords is 'basic' or 'none', not {self.stopwords!r}; give your own "
                                     "words as extra_stopwords")
        for pattern in self.strip_boilerplate:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise SpecificationError(f"strip_boilerplate: {pattern!r} is not a regular expression ({exc})") from None

    def describe(self) -> str:
        parts = ["lower case" if self.lowercase else "case kept", f"numbers {self.numbers}", f"dates {self.dates}",
                 f"stop words {self.stopwords}" + (f" and {len(self.extra_stopwords)} more" if self.extra_stopwords else ""),
                 f"words of {self.min_length}+ characters"]
        if self.strip_boilerplate:
            parts.append(f"{len(self.strip_boilerplate)} boilerplate pattern(s) removed")
        return ", ".join(parts)


RAW = Cleaning(stopwords="none", min_length=1)  # a corpus not cleaned: its words in lower case, nothing left out
_PLACEHOLDERS = {"number": "<num>", "year": "<year>", "quarter": "<quarter>"}


@functools.lru_cache(maxsize=8192)
def _tokens(text: str, cleaning: Cleaning, language: str) -> tuple[str, ...]:
    stop = language_rules(language).STOPWORDS if cleaning.stopwords == "basic" else frozenset()
    stop = stop | {w.lower() for w in cleaning.extra_stopwords}
    out = []
    for token in rules.words(text):
        token = token.replace("’", "'")
        kind = rules.kind(token)
        if kind != "word":
            mode = cleaning.numbers if kind == "number" else cleaning.dates
            if mode == "drop":
                continue
            out.append(_PLACEHOLDERS[kind] if mode == "placeholder" else token.lower() if cleaning.lowercase else token)
            continue
        if len(token) < cleaning.min_length or token.lower() in stop:
            continue
        out.append(token.lower() if cleaning.lowercase else token)
    return tuple(out)


# -- documents ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Document:
    """One document: its ``id``, ``date`` (a calendar day, or None), ``text`` and ``meta`` (field -> value). In a
    sentence-level corpus, one sentence, with its document's id in ``meta["document"]`` and its place there in
    ``meta["position"]`` (from 1)."""

    id: str
    date: date | None
    text: str
    meta: Mapping[str, Any] = field(default_factory=dict)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def files_fingerprint(sources: Sequence[tuple[str, str]]) -> str:
    """The fingerprint of a corpus's files: their names (not folders) and the SHA-256 of each text, in order."""
    h = hashlib.sha256()
    for path, sha in sources:
        h.update(f"{Path(path).name}\0{sha}\n".encode())
    return h.hexdigest()[:16]


class _HTMLText(html.parser.HTMLParser):
    _BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article", "blockquote"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in ("script", "style"):
            self._skip += 1
        elif tag in self._BLOCK:
            self.parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
        elif tag in self._BLOCK:
            self.parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def html_text(markup: str) -> str:
    """The text of an HTML page: tags taken out, paragraphs and list items as blank-line breaks, scripts left out."""
    parser = _HTMLText()
    parser.feed(markup)
    parser.close()
    text = "".join(parser.parts)
    return re.sub(r"\n\s*\n\s*", "\n\n", re.sub(r"[ \t]+", " ", text)).strip()


def _parse_date(value: Any, fmt: str, where: str) -> tuple[date | None, str]:
    """A calendar day and the time of day ("" if none) from a value."""
    from pymetrix.errors import DataError

    if value is None or (isinstance(value, float) and value != value) or str(value).strip() == "":
        return None, ""
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, date):
        return value, ""
    else:
        text = str(value).strip()
        try:
            moment = datetime.strptime(text, fmt) if fmt else datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            raise DataError(f"{where}: {text!r} is not a date" + (f" written {fmt}" if fmt else " (YYYY-MM-DD; give "
                                                                                              "date_format= for another)")) from None
    time = "" if (moment.hour, moment.minute, moment.second) == (0, 0, 0) else moment.strftime("%H:%M")
    return moment.date(), time


_ISO_IN_NAME = re.compile(r"(\d{4}-\d{2}-\d{2})")


def _date_from_name(stem: str, spec: str) -> date | None:
    from pymetrix.errors import DataError

    fmt = spec.partition(":")[2] if spec.startswith("filename:") else ""
    if fmt:
        try:
            return datetime.strptime(stem, fmt).date()
        except ValueError:
            pass
        width = len(datetime(2000, 12, 28, 10, 10, 10).strftime(fmt))
        for i in range(0, max(1, len(stem) - width + 1)):
            try:
                return datetime.strptime(stem[i:i + width], fmt).date()
            except ValueError:
                continue
        raise DataError(f"file {stem!r}: no date written {fmt} in its name")
    found = _ISO_IN_NAME.search(stem)
    if not found:
        raise DataError(f"file {stem!r}: no date (YYYY-MM-DD) in its name; name the files by date, give "
                        "date='filename:<format>', or read them undated with date=None")
    return date.fromisoformat(found.group(1))


# -- reading -------------------------------------------------------------------------------------------------------------


def _reader(embed: bool) -> Any:
    """How a file's text is read: through pymetrix's model-file reader (the project keeps a copy) when embedded, else
    from the disk (refused while a project that is not trusted opens)."""
    if embed:
        from pymetrix.extension import read_model_file

        return read_model_file

    def read(path: str | Path) -> str:
        from pymetrix.errors import DataError
        from pymetrix.extension import refuse_outside_read

        refuse_outside_read(Path(path))
        file = Path(path)
        if not file.is_file():
            raise DataError(f"{file} is missing: the corpus is kept by reference to its files, so the file must be there; "
                            "put it back, or read the corpus with embed=True so a project keeps a copy")
        return file.read_text(encoding="utf-8")

    return read


def _listing(folder: Path, files: Sequence[str]) -> list[Path]:
    from pymetrix.errors import DataError

    if files:
        return [folder / f for f in files]
    if not folder.is_dir():
        raise DataError(f"{folder} is not a folder (or is missing): give the folder of text files, or the file names "
                        "read before (files=)")
    found = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in TEXT_FILES and not p.name.startswith("."))
    if not found:
        raise DataError(f"{folder} has no .txt, .md or .html files")
    return found


def source_files(source: str | Sequence[str], files: Sequence[str] = ()) -> list[Path]:
    """The files ``Corpus.read`` reads for ``source`` (a folder, a file, or a list of files)."""
    if isinstance(source, (list, tuple)):
        return [Path(s) for s in source]
    path = Path(str(source))
    if path.suffix.lower() in TEXT_FILES + TABLE_FILES and not path.is_dir():
        return [path]
    return _listing(path, files)


def source_fingerprint(source: str | Sequence[str], files: Sequence[str] = ()) -> str:
    """The fingerprint ``Corpus.read`` would record for ``source`` now (as the Load corpus dialog records it)."""
    paths = source_files(source, files)
    return files_fingerprint([(str(p), _digest(p.read_text(encoding="utf-8").lstrip("\ufeff"))) for p in paths])


def _rows(path: Path, content: str) -> list[dict[str, Any]]:
    from pymetrix.errors import DataError

    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        return list(csv.DictReader(io.StringIO(content), delimiter="\t" if suffix == ".tsv" else ","))
    if suffix == ".json":
        data = json.loads(content)
        if isinstance(data, Mapping) and isinstance(data.get("documents"), list):
            data = data["documents"]
        if not isinstance(data, list) or not all(isinstance(r, Mapping) for r in data):
            raise DataError(f"{path.name}: a JSON corpus is a list of objects (or {{\"documents\": [...]}})")
        return [dict(r) for r in data]
    out = []
    for i, line in enumerate(content.splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, Mapping):
                raise DataError(f"{path.name}, line {i}: each line of a JSON Lines corpus is an object")
            out.append(dict(row))
    return out


def _documents_from_rows(rows: list[dict[str, Any]], where: str, text: str, date_column: str | None, id_column: str,
                         meta: Any, date_format: str) -> list[Document]:
    from pymetrix.errors import DataError

    if not rows:
        raise DataError(f"{where}: no documents")
    columns = list(rows[0])
    missing = [c for c in [text, *( [date_column] if date_column else []), *([id_column] if id_column else [])]
               if c not in columns]
    constants = dict(meta) if isinstance(meta, Mapping) else {}
    named = [] if isinstance(meta, Mapping) or meta is None else ([meta] if isinstance(meta, str) else list(meta))
    missing += [c for c in named if c not in columns]
    if missing:
        raise DataError(f"{where}: no column {', '.join(map(repr, missing))}; the columns are {', '.join(columns)}")
    if not named and meta is None:  # every other column is metadata
        named = [c for c in columns if c not in (text, date_column, id_column)]
    docs = []
    for i, row in enumerate(rows, 1):
        when, time = _parse_date(row.get(date_column), date_format, f"{where}, document {i}") if date_column else (None, "")
        if date_column and when is None:
            raise DataError(f"{where}, document {i}: no date; give every document one, or read the corpus undated "
                            "(date=None)")
        values = {**constants, **{c: row.get(c) for c in named}}
        if time:
            values["time"] = time
        docs.append(Document(str(row[id_column]) if id_column else str(i), when, str(row.get(text) or ""), values))
    return docs


def _check_ids(docs: Sequence[Document], where: str) -> None:
    from collections import Counter

    from pymetrix.errors import DataError

    twice = [k for k, n in Counter(d.id for d in docs).items() if n > 1]
    if twice:
        raise DataError(f"{where}: document ids are not unique ({', '.join(twice[:5])}); name an id column (id=) whose "
                        "values differ")


def _load(source: str | Sequence[str], read: Any, *, text: str, date: str | None, id: str, meta: Any, date_format: str,
          files: Sequence[str]) -> tuple[list[Document], list[tuple[str, str]]]:
    """The documents of ``source`` and the files read (path, SHA-256 of the text)."""
    from pymetrix.errors import DataError

    paths = source_files(source, files)
    single_table = len(paths) == 1 and paths[0].suffix.lower() in TABLE_FILES
    sources: list[tuple[str, str]] = []
    docs: list[Document] = []
    if single_table:
        path = paths[0]
        content = read(path).lstrip("\ufeff")
        sources.append((str(path), _digest(content)))
        docs = _documents_from_rows(_rows(path, content), path.name, text, date, id, meta, date_format)
    else:
        if meta is not None and not isinstance(meta, Mapping):
            raise DataError("for a folder of text files, meta= is a mapping of values every document takes "
                            "(meta={'institution': 'Bank of Meridia'})")
        for path in paths:
            if path.suffix.lower() in TABLE_FILES:
                raise DataError(f"{path.name}: read a table of documents on its own, not with other files")
            content = read(path).lstrip("\ufeff")
            sources.append((str(path), _digest(content)))
            body = html_text(content) if path.suffix.lower() in (".html", ".htm") else content
            when = None if date is None else _date_from_name(path.stem, date)
            docs.append(Document(path.stem, when, body.strip(), dict(meta or {})))
    _check_ids(docs, str(source))
    if all(d.date is not None for d in docs):  # by date, and on one day by the time of day where given (HH:MM)
        docs.sort(key=lambda d: (d.date, str(d.meta.get("time", ""))))
    return docs, sources


def _content_fingerprint(docs: Sequence[Document]) -> str:
    h = hashlib.sha256()
    for d in docs:
        h.update(f"{d.id}\0{d.date}\0{json.dumps(dict(d.meta), sort_keys=True, default=str)}\0{d.text}\n".encode())
    return h.hexdigest()[:16]


def _provenance(spec: Mapping[str, Any], method: Mapping[str, Any], *, inputs: Any = (), confidential: bool = False,
                wraps: str = "") -> Any:
    from pymetrix.metadata import Provenance

    return Provenance.from_inputs(dict(spec), {"plugin": PLUGIN_LABEL, **dict(method)}, wraps=wraps, inputs=inputs,
                                  confidential=confidential)


def _derived(base: Any, **method: Any) -> Any:
    from dataclasses import replace as _replace

    from pymetrix.extension import derived_provenance

    if base is None:
        return None
    steps = list(base.method.get("steps", ()))
    steps.append({k: v for k, v in method.items() if v is not None})
    return _replace(derived_provenance(base), method={**dict(base.method), "steps": steps})


# -- the corpus ------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Corpus:
    """Documents (or sentences) with ids, dates and metadata; what the plugin's measures are made from.

    ``level`` is ``"document"`` or ``"sentence"`` (``sentences()``). ``cleaning`` is how words become terms (None: in
    lower case, nothing left out). ``sources`` are the files read, each with the SHA-256 of its text, and ``embedded``
    says whether a project keeps their copies or refers to them (see the module's notes). ``language`` names the rules
    used (``pymetrix_text.lang``; English only for now)."""

    documents: tuple[Document, ...]
    name: str = ""
    level: str = "document"
    cleaning: Cleaning | None = None
    language: str = "en"
    sources: tuple[tuple[str, str], ...] = ()
    embedded: bool = False
    provenance: Any = field(default=None, repr=False)

    stage: ClassVar[str] = "data"
    next_steps: ClassVar[tuple[tuple[str, str, str, str], ...]] = (
        ("Tone…", "TextTone", "corpus", "results"), ("Complexity…", "TextComplexity", "corpus", "results"),
        ("Document-term matrix…", "TextDocumentTerms", "corpus", "results"),
        ("Topic model…", "TextTopicModel", "corpus", "results"))

    def __post_init__(self) -> None:
        language_rules(self.language)
        if self.provenance is None:
            object.__setattr__(self, "provenance", _provenance(
                {"documents": len(self.documents)}, {"made": "Corpus(...)", "fingerprint": self.fingerprint},
                wraps="pymetrix_text.Corpus"))

    # -- reading -------------------------------------------------------------------------------------------------------

    @classmethod
    @api("text:corpus.read")
    def read(cls, source: str | Sequence[str], *, text: str = "text", date: str | None = "date", id: str = "",
             meta: Any = None, date_format: str = "", files: Sequence[str] = (), embed: bool = False,
             fingerprint: str = "", confidential: bool = False, language: str = "en", name: str = "") -> Corpus:
        """Read a corpus: a folder of ``.txt``, ``.md`` or ``.html`` files (one document each, its id the file's
        name), a CSV, JSON or JSON Lines file (one document per row), or a list of text files.

        In a table, ``text`` names the column of text, ``date`` the column of dates (YYYY-MM-DD, or as ``date_format``
        writes them; a time of day is kept as ``meta["time"]``), ``id`` the column of ids (default: the row number),
        and ``meta`` the columns kept as metadata (default: all the others), or values every document takes. In a
        folder, ``date="date"`` takes the date written YYYY-MM-DD in each file's name and ``"filename:%Y%m%d"`` one in
        another format; ``files`` names the files to read (default: every text file in it); ``meta`` is a mapping of
        values every document takes. A document with no date is refused unless ``date=None`` (an undated corpus).

        ``embed=True`` reads the files so that a project keeps a copy of them (and opens without them); by default
        the project refers to them. ``fingerprint``: the fingerprint the corpus had when first read (the Load corpus
        dialog records it): a ``CorpusChanged`` warning says when the files now give another. ``confidential=True``
        marks the corpus and everything made from it as confidential (internal drafts, minutes before release).
        """
        from pymetrix.errors import DataError

        read = _reader(embed)
        try:
            docs, sources = _load(source, read, text=text, date=date, id=id, meta=meta, date_format=date_format,
                                  files=files)
        except (FileNotFoundError, IsADirectoryError, UnicodeDecodeError) as exc:
            raise DataError(f"{source}: {exc}") from None
        now = files_fingerprint(sources)
        if fingerprint and fingerprint != now:
            warnings.warn(CorpusChanged(
                f"the corpus read from {source} has changed since it was first read (fingerprint {fingerprint}, now "
                f"{now}): measures made from it differ from those made then"), stacklevel=3)
        spec = {"source": [str(s) for s in source] if isinstance(source, (list, tuple)) else str(source),
                "files": [{"file": Path(p).name, "sha256": sha} for p, sha in sources], "text": text, "date": date,
                "id": id, "date_format": date_format}
        method = {"kept": "embedded in the project" if embed else "by reference (paths and fingerprints)",
                  "fingerprint": now, "fingerprint_recorded": fingerprint or None, "documents": len(docs)}
        prov = _provenance(spec, method, confidential=confidential, wraps="pymetrix_text.Corpus.read")
        return cls(tuple(docs), name or Path(str(source if not isinstance(source, (list, tuple)) else source[0])).stem,
                   language=language, sources=tuple(sources), embedded=embed, provenance=prov)

    @classmethod
    @api("text:corpus.example", show=lambda arguments: {"name"})
    def example(cls, name: str = "fictional_mpc") -> Corpus:
        """An example corpus shipped with the plugin: ``"fictional_mpc"``, the statements and press conferences of the
        Bank of Meridia, a fictional central bank, 2015-2026, written for the plugin (``pymetrix_text.datasets``)."""
        from .datasets import corpus_path

        path = corpus_path(name)
        content = path.read_text(encoding="utf-8")
        docs = _documents_from_rows(_rows(path, content), path.name, "text", "date", "id", None, "")
        sources = [(str(path), _digest(content))]
        prov = _provenance({"example": name, "files": [{"file": path.name, "sha256": sources[0][1]}]},
                           {"kept": "shipped with the plugin", "fingerprint": files_fingerprint(sources),
                            "documents": len(docs)}, wraps="pymetrix_text.Corpus.example")
        return cls(tuple(docs), name, sources=tuple(sources), embedded=True, provenance=prov)

    # -- what it holds ----------------------------------------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.documents)

    def __iter__(self) -> Iterator[Document]:
        return iter(self.documents)

    def __getitem__(self, key: str | int) -> Document:
        if isinstance(key, int):
            return self.documents[key]
        for d in self.documents:
            if d.id == key:
                return d
        raise KeyError(key)

    @property
    def ids(self) -> list[str]:
        return [d.id for d in self.documents]

    @property
    def fields(self) -> list[str]:
        """The metadata fields, in the order first seen."""
        return list(dict.fromkeys(k for d in self.documents for k in d.meta))

    @property
    def fingerprint(self) -> str:
        """The files' fingerprint for a corpus read from files and not changed since; else one of its documents."""
        derived = bool(self.provenance is not None and self.provenance.method.get("steps"))
        if self.sources and not derived:
            return files_fingerprint(self.sources)
        return _content_fingerprint(self.documents)

    @property
    def dated(self) -> bool:
        return all(d.date is not None for d in self.documents)

    def tokens(self, doc: Document) -> tuple[str, ...]:
        """A document's terms after this corpus's cleaning."""
        return _tokens(doc.text, self.cleaning or RAW, self.language)

    def word_count(self, doc: Document) -> int:
        """A document's words as written (every word and number, nothing left out)."""
        return len(rules.words(doc.text))

    def dates(self, **where: Any) -> list[date]:
        """The documents' dates (each once, in order), of those matching ``where`` (as ``where`` selects them): the
        dates of events, for an event study (``abnormal_returns(..., events=corpus.dates(event="statement"))``)."""
        chosen = self.where(**where) if where else self
        return sorted({d.date for d in chosen.documents if d.date is not None})

    # -- new corpora ---------------------------------------------------------------------------------------------------------

    @api("text:corpus.clean")
    def clean(self, cleaning: Cleaning | None = None, **settings: Any) -> Corpus:
        """The corpus with ``cleaning`` (a ``Cleaning``; or its settings given by name, ``clean(numbers="placeholder")``;
        default ``Cleaning()``): how its words become terms. ``strip_boilerplate`` also takes the matches out of the text
        itself."""
        from pymetrix.errors import SpecificationError

        if cleaning is not None and settings:
            raise SpecificationError("give a Cleaning or its settings by name, not both")
        cleaning = cleaning or Cleaning(**settings)
        docs = self.documents
        if cleaning.strip_boilerplate:
            patterns = [re.compile(p, re.MULTILINE) for p in cleaning.strip_boilerplate]

            def strip(text: str) -> str:
                for p in patterns:
                    text = p.sub("", text)
                return text.strip()

            docs = tuple(replace(d, text=strip(d.text)) for d in docs)
        return replace(self, documents=docs, cleaning=cleaning,
                       provenance=_derived(self.provenance, clean=cleaning.describe()))

    @api("text:corpus.where")
    def where(self, start: str | date | None = None, end: str | date | None = None, ids: Sequence[str] = (),
              **fields: Any) -> Corpus:
        """The documents dated from ``start`` to ``end`` (inclusive; YYYY-MM-DD), with the ``ids`` given, and whose
        metadata ``fields`` match: ``where(role="answer", speaker=["Governor", "Deputy Governor"])``."""
        from pymetrix.errors import SpecificationError

        known = set(self.fields)
        unknown = [f for f in fields if f not in known]
        if unknown:
            raise SpecificationError(f"no metadata field {', '.join(map(repr, unknown))}; the fields are "
                                     f"{', '.join(self.fields) or 'none'}")
        lo = date.fromisoformat(str(start)[:10]) if start else None
        hi = date.fromisoformat(str(end)[:10]) if end else None
        wanted = {f: ({str(x) for x in v} if isinstance(v, (list, tuple, set, frozenset)) else {str(v)})
                  for f, v in fields.items()}
        chosen = set(ids)

        def keep(d: Document) -> bool:
            if (lo or hi) and d.date is None:
                return False
            if lo and d.date < lo or hi and d.date > hi:
                return False
            if chosen and d.id not in chosen:
                return False
            return all(str(d.meta.get(f)) in allowed for f, allowed in wanted.items())

        docs = tuple(d for d in self.documents if keep(d))
        if not docs:
            raise SpecificationError("no document matches: " + ", ".join(
                [*(f"{k}={v!r}" for k, v in fields.items()), *([f"from {start}"] if start else []),
                 *([f"to {end}"] if end else [])]))
        rule = {**{k: v for k, v in fields.items()}, **({"start": str(start)} if start else {}),
                **({"end": str(end)} if end else {}), **({"ids": list(ids)} if ids else {})}
        return replace(self, documents=docs, provenance=_derived(self.provenance, where=rule, documents=len(docs)))

    @api("text:corpus.sentences")
    def sentences(self) -> Corpus:
        """A sentence-level corpus: each sentence a document, by the plugin's sentence rules, with its document's id
        (``meta["document"]``), its place in it (``meta["position"]``, from 1), date and metadata; its id is
        ``<document>#<position>``."""
        from pymetrix.errors import SpecificationError

        if self.level == "sentence":
            raise SpecificationError("the corpus is split into sentences already")
        docs = []
        for d in self.documents:
            for i, s in enumerate(rules.sentences(d.text, self.language), 1):
                docs.append(Document(f"{d.id}#{i}", d.date, s, {**d.meta, "document": d.id, "position": i}))
        return replace(self, documents=tuple(docs), level="sentence",
                       provenance=_derived(self.provenance, sentences="the plugin's rules", sentences_count=len(docs)))

    @api("text:corpus.pair")
    def pair(self, other: Corpus, by: str = "event") -> pd.DataFrame:
        """The documents of this corpus and ``other`` that share a value of the metadata field ``by`` (or the same
        ``"date"``): one row per pair, with the key, both ids and this side's date."""
        rows = []
        right: dict[str, list[Document]] = {}
        for d in other.documents:
            right.setdefault(_key(d, by), []).append(d)
        for d in self.documents:
            for o in right.get(_key(d, by), []):
                rows.append({"key": _key(d, by), "left": d.id, "right": o.id, "date": d.date})
        return pd.DataFrame(rows, columns=["key", "left", "right", "date"])

    @api("text:corpus.pseudonymise")
    def pseudonymise(self, fields: Sequence[str] = ("speaker",), in_text: bool = True, label: str = "") -> Corpus:
        """The corpus with the values of ``fields`` (names of people, outlets) replaced by stable codes ("Speaker 1",
        "Speaker 2", ... in the order they first appear), and, with ``in_text``, each value replaced in the text too
        (whole words). The codes say nothing about the names: no key is kept, so the names cannot be recovered from
        the corpus or its provenance. ``label`` is the codes' word (default: the field's name)."""
        from pymetrix.errors import SpecificationError

        unknown = [f for f in fields if f not in self.fields]
        if unknown:
            raise SpecificationError(f"no metadata field {', '.join(map(repr, unknown))}; the fields are {', '.join(self.fields)}")
        codes: dict[str, dict[str, str]] = {}
        for f in fields:
            word = label or f.replace("_", " ").capitalize()
            seen: dict[str, str] = {}
            for d in self.documents:
                value = d.meta.get(f)
                if value not in (None, "") and str(value) not in seen:
                    seen[str(value)] = f"{word} {len(seen) + 1}"
            codes[f] = seen
        names = sorted({n: c for m in codes.values() for n, c in m.items()}.items(), key=lambda kv: -len(kv[0]))
        pattern = re.compile("|".join(rf"(?<!\w){re.escape(n)}(?!\w)" for n, _ in names)) if names and in_text else None
        lookup = dict(names)
        docs = []
        for d in self.documents:
            meta = {k: (codes[k].get(str(v), v) if k in codes and v not in (None, "") else v) for k, v in d.meta.items()}
            text = pattern.sub(lambda m: lookup[m.group(0)], d.text) if pattern is not None else d.text
            docs.append(replace(d, text=text, meta=meta))
        return replace(self, documents=tuple(docs), provenance=_derived(
            self.provenance, pseudonymised=list(fields), in_text=in_text, codes=sum(len(m) for m in codes.values())))

    @api("text:corpus.mark_confidential")
    def mark_confidential(self) -> Corpus:
        """The corpus marked confidential: results made from it are too, and no text from it is sent to an outside
        assistant (``pymetrix.disclosure``)."""
        prov = self.provenance
        return replace(self, provenance=replace(prov, confidential=True) if prov is not None else prov)

    @api("text:corpus.terms")
    def terms(self, terms: Any = None, **settings: Any) -> Any:
        """The document-term matrix of this corpus, by ``terms`` (a ``Terms``: n-grams, document-frequency cut-offs, a
        vocabulary; or its settings by name, ``terms(ngrams=(1, 2), min_df=2)``), from its words after its cleaning."""
        from pymetrix.errors import SpecificationError

        from .terms import Terms, document_terms

        if terms is not None and settings:
            raise SpecificationError("give a Terms or its settings by name, not both")
        return document_terms(self, terms or Terms(**settings))

    # -- views --------------------------------------------------------------------------------------------------------------

    @property
    def words(self) -> int:
        return sum(self.word_count(d) for d in self.documents)

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """One row per document: id, date, the metadata fields and the text; or one of the views as a frame."""
        if view is not None:
            from pymetrix.extension import views_frame

            return views_frame(self, view)
        rows = [{"id": d.id, "date": d.date, **dict(d.meta), "text": d.text} for d in self.documents]
        return pd.DataFrame(rows, columns=["id", "date", *self.fields, "text"])

    def summary(self) -> Any:
        from pymetrix.output import Table

        dated = [d.date for d in self.documents if d.date is not None]
        counts = [self.word_count(d) for d in self.documents]
        rows = [["documents" if self.level == "document" else "sentences", f"{len(self.documents):,}"],
                ["words", f"{sum(counts):,}"],
                ["words per document", f"{sum(counts) / max(1, len(counts)):.1f}"],
                ["dates", f"{min(dated)} to {max(dated)}" if dated else "undated"],
                ["metadata fields", ", ".join(self.fields) or "none"],
                ["cleaning", self.cleaning.describe() if self.cleaning else "none (words in lower case)"],
                ["kept in a project", "a copy (embedded)" if self.embedded else
                 "by reference to its files" if self.sources else "as made"],
                ["fingerprint", self.fingerprint], ["language", language_rules(self.language).NAME]]
        if self.sources:
            rows.append(["files", f"{len(self.sources)} ({Path(self.sources[0][0]).name}"
                                  f"{', ...' if len(self.sources) > 1 else ''})"])
        notes = ["Made from confidential text: keep it inside."] if getattr(self.provenance, "confidential", False) else []
        return Table(["value"], [[r[1]] for r in rows], index=[r[0] for r in rows], index_name="",
                     title=f"Corpus: {self.name or 'corpus'}", notes=notes)

    def documents_table(self, limit: int = 500) -> Any:
        """The documents: id, date, metadata, words and the text's start (the first ``limit``)."""
        from pymetrix.extension import frame_table

        frame = self.to_frame().head(limit).set_index("id")
        frame.insert(len(frame.columns) - 1, "words", [self.word_count(d) for d in self.documents[:limit]])
        frame["text"] = [t if len(t) <= 120 else t[:117].rstrip() + "..." for t in frame["text"]]
        frame["date"] = frame["date"].astype(str)
        return frame_table(frame, f"{self.name or 'corpus'}: {len(self)} {'sentences' if self.level == 'sentence' else 'documents'}"
                                  + (f" (the first {limit})" if len(self) > limit else ""))

    def by_year(self) -> pd.DataFrame:
        """Documents and words by year (undated documents under "undated")."""
        frame = pd.DataFrame({"year": [str(d.date.year) if d.date else "undated" for d in self.documents],
                              "words": [self.word_count(d) for d in self.documents]})
        out = frame.groupby("year").agg(documents=("words", "size"), words=("words", "sum"))
        return out


def _key(d: Document, by: str) -> str:
    if by == "date":
        return str(d.date)
    if by == "id":
        return d.id
    return str(d.meta.get(by, ""))
