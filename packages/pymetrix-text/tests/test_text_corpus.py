"""Corpora: reading folders and tables, dates, cleaning, selecting, sentences, pairing, pseudonymising, and the
fingerprints a corpus kept by reference is checked by (decision 3)."""

from __future__ import annotations

import json
import warnings
from datetime import date

import pytest

from pymetrix.errors import DataError, SpecificationError
from pymetrix_text import Cleaning, Corpus, CorpusChanged


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "statements"
    d.mkdir()
    (d / "mpc-2024-02-01.txt").write_text("Bank Rate was held at 4 per cent. Inflation fell to 2.5 per cent.", encoding="utf-8")
    (d / "mpc-2024-05-02.md").write_text("Bank Rate was cut. Mr. Smith dissented.", encoding="utf-8")
    (d / "mpc-2024-03-07.html").write_text("<html><head><style>p {}</style></head><body><p>Rates rose.</p>"
                                           "<p>Growth &amp; jobs held up.</p></body></html>", encoding="utf-8")
    (d / "notes.csv").write_text("not read", encoding="utf-8")
    return d


def test_a_folder_of_files(folder):
    c = Corpus.read(str(folder), meta={"institution": "Bank of Meridia"})
    assert c.ids == ["mpc-2024-02-01", "mpc-2024-03-07", "mpc-2024-05-02"]  # sorted by date; the .csv not read
    assert [d.date for d in c] == [date(2024, 2, 1), date(2024, 3, 7), date(2024, 5, 2)]
    assert c["mpc-2024-03-07"].text == "Rates rose.\n\nGrowth & jobs held up."  # HTML's text, its paragraphs kept
    assert c[0].meta == {"institution": "Bank of Meridia"} and c.name == "statements"
    assert len(c.sources) == 3 and not c.embedded and c.fingerprint == c.provenance.method["fingerprint"]
    other = Corpus.read(str(folder), date="filename:%Y-%m-%d", files=("mpc-2024-05-02.md",))
    assert other.ids == ["mpc-2024-05-02"]
    undated = Corpus.read(str(folder), date=None)
    assert not undated.dated and undated.ids == ["mpc-2024-02-01", "mpc-2024-03-07", "mpc-2024-05-02"]
    (folder / "minutes.txt").write_text("No date in the name.", encoding="utf-8")
    with pytest.raises(DataError, match="no date"):
        Corpus.read(str(folder))


def test_tables_of_documents(tmp_path):
    rows = [{"id": "a", "date": "2024-02-01 14:30", "speaker": "Governor", "text": "Rates rose."},
            {"id": "b", "date": "2024-01-15", "speaker": "Deputy", "text": "Rates held."}]
    (tmp_path / "docs.json").write_text(json.dumps({"documents": rows}), encoding="utf-8")
    (tmp_path / "docs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (tmp_path / "docs.csv").write_text("key,when,who,body\na,01/02/2024,Governor,Rates rose.\nb,15/01/2024,Deputy,Rates held.\n",
                                       encoding="utf-8")
    for name in ("docs.json", "docs.jsonl"):
        c = Corpus.read(str(tmp_path / name), id="id")
        assert c.ids == ["b", "a"] and c["a"].meta == {"speaker": "Governor", "time": "14:30"}
    c = Corpus.read(str(tmp_path / "docs.csv"), text="body", date="when", id="key", date_format="%d/%m/%Y", meta=("who",))
    assert c.ids == ["b", "a"] and c["a"].date == date(2024, 2, 1) and c["a"].meta == {"who": "Governor"}
    with pytest.raises(DataError, match="no column 'text'"):
        Corpus.read(str(tmp_path / "docs.csv"))
    (tmp_path / "twice.csv").write_text("id,date,text\na,2024-01-01,x\na,2024-01-02,y\n", encoding="utf-8")
    with pytest.raises(DataError, match="not unique"):
        Corpus.read(str(tmp_path / "twice.csv"), id="id")
    (tmp_path / "gap.csv").write_text("id,date,text\na,2024-01-01,x\nb,,y\n", encoding="utf-8")
    with pytest.raises(DataError, match="document 2: no date"):
        Corpus.read(str(tmp_path / "gap.csv"), id="id")
    assert not Corpus.read(str(tmp_path / "gap.csv"), id="id", date=None).dated
    # on one day, by the time of day: the press conference after the statement whatever the rows' order
    (tmp_path / "day.csv").write_text("id,date,text\npc,2024-01-01T14:30,x\nst,2024-01-01T12:00,y\nold,2023-12-01,z\n",
                                      encoding="utf-8")
    assert Corpus.read(str(tmp_path / "day.csv"), id="id").ids == ["old", "st", "pc"]


def test_a_changed_file_is_reported_and_a_missing_one_named(folder):
    first = Corpus.read(str(folder))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Corpus.read(str(folder), fingerprint=first.fingerprint)  # unchanged: no warning
    (folder / "mpc-2024-02-01.txt").write_text("Bank Rate was raised.", encoding="utf-8")
    with pytest.warns(CorpusChanged, match="has changed since it was first read"):
        changed = Corpus.read(str(folder), fingerprint=first.fingerprint)
    assert changed.fingerprint != first.fingerprint
    with pytest.raises(DataError, match="is missing: the corpus is kept by reference"):
        Corpus.read(str(folder), files=("gone-2024-01-01.txt",))


def test_cleaning_keeps_numbers_and_dates(folder):
    text = "Inflation rose to 2.5% in Q3 2026, and the Committee will not ease. Rates: 4.00."
    c = Corpus.read(str(folder))
    one = Corpus((c[0].__class__("x", date(2026, 1, 1), text),), "x")
    assert one.tokens(one[0]) == ("inflation", "rose", "to", "2.5%", "in", "q3", "2026", "and", "the", "committee", "will",
                                  "not", "ease", "rates", "4.00")  # not cleaned: every word, in lower case
    clean = one.clean(Cleaning(numbers="placeholder", dates="placeholder"))
    assert clean.tokens(clean[0]) == ("inflation", "rose", "<num>", "<quarter>", "<year>", "committee", "will", "not",
                                      "ease", "rates", "<num>")
    dropped = one.clean(numbers="drop", dates="drop", stopwords="none", min_length=1, extra_stopwords=("Committee",))
    assert dropped.tokens(dropped[0]) == ("inflation", "rose", "to", "in", "and", "the", "will", "not", "ease", "rates")
    boiler = one.clean(Cleaning(strip_boilerplate=(r"^Inflation rose to ",)))
    assert boiler[0].text.startswith("2.5%") and boiler.provenance.method["steps"][-1]["clean"].endswith("removed")
    with pytest.raises(SpecificationError):
        Cleaning(numbers="fold")
    with pytest.raises(SpecificationError, match="not a regular expression"):
        Cleaning(strip_boilerplate=("(",))
    assert Cleaning(extra_stopwords=["a", "b"]).extra_stopwords == ("a", "b")


def test_where_sentences_and_pairs():
    c = Corpus.example("fictional_mpc")
    answers = c.where(role="answer", style="direct", start="2020-01-01", end="2022-12-31")
    assert answers.ids and all(d.meta["role"] == "answer" and d.meta["style"] == "direct" for d in answers)
    assert all(date(2020, 1, 1) <= d.date <= date(2022, 12, 31) for d in answers)
    assert len(c.where(role=["question", "answer"])) == 120
    with pytest.raises(SpecificationError, match="no metadata field 'colour'"):
        c.where(colour="red")
    with pytest.raises(SpecificationError, match="no document matches"):
        c.where(role="nobody")
    sentences = c.where(kind="statement").sentences()
    assert sentences.level == "sentence" and sentences[0].id == f"{sentences[0].meta['document']}#1"
    assert sentences[0].meta["position"] == 1 and sentences[0].date == c.where(kind="statement")[0].date
    with pytest.raises(SpecificationError, match="already"):
        sentences.sentences()
    pairs = c.where(role="answer").pair(c.where(role="question"), by="event")
    assert len(pairs) == 20 * 3 * 3 and set(pairs.columns) == {"key", "left", "right", "date"}
    assert c.dates(kind="statement")[0] == date(2015, 2, 7) and len(c.dates(kind="statement")) == 60


def test_pseudonymise_replaces_names_with_codes_and_keeps_no_key():
    c = Corpus.example("fictional_mpc").where(kind="press conference")
    names = {d.meta["speaker"] for d in c if d.meta["role"] == "question"}
    p = c.pseudonymise(("speaker", "outlet"))
    speakers = {d.meta["speaker"] for d in p}
    assert all(s.startswith("Speaker ") for s in speakers) and len(speakers) == len({d.meta["speaker"] for d in c})
    assert not any(n in d.text for n in names for d in p)  # "Ilse Varga, The Meridian Times." in the questions
    assert any(d.text.startswith("Speaker ") for d in p if d.meta["role"] == "question")
    assert p.provenance.method["steps"][-1]["pseudonymised"] == ["speaker", "outlet"]
    assert not any(n in json.dumps(p.provenance.method, default=str) for n in names)
    kept = c.pseudonymise(("speaker",), in_text=False, label="Person")
    assert kept[1].meta["speaker"].startswith("Person ") and kept[1].text == c[1].text


def test_confidential_corpora_mark_their_results(folder):
    from pymetrix.extension import is_confidential
    from pymetrix_text import Dictionary, tone

    c = Corpus.read(str(folder), confidential=True)
    assert is_confidential(c) and is_confidential(c.where(start="2024-03-01"))
    t = tone(c, Dictionary({"hawkish": ["rose"], "dovish": ["cut"]}))
    assert is_confidential(t) and t.data.meta.confidential
    assert is_confidential(Corpus.read(str(folder)).mark_confidential())
