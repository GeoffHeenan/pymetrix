"""Terms, tf-idf and cosine similarity (docs/design/text-plugin.md, section 12, check 1): equal to scikit-learn's
TfidfVectorizer and cosine_similarity to 1e-12 on the example corpus, to a three-document example worked by hand, and
to gensim's TfidfModel with scikit-learn's smoothed idf to 1e-10 (gensim is a test dependency only, decision 2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pymetrix.errors import SpecificationError
from pymetrix_text import Cleaning, Corpus, Document, Terms, similarity


@pytest.fixture(scope="module")
def corpus():
    return Corpus.example("fictional_mpc").clean(Cleaning())


def _ngrams(tokens, lo, hi):
    return [" ".join(tokens[i:i + n]) for n in range(lo, hi + 1) for i in range(len(tokens) - n + 1)]


def _three():
    texts = {"d1": "Rates rise.", "d2": "Rates fall.", "d3": "Growth: rise, rise."}
    return Corpus(tuple(Document(k, None, v) for k, v in texts.items()), "three")


@pytest.mark.reference("pymetrix_text.DocumentTermMatrix", ref="hand calculation (three documents)",
                       what="counts, smoothed idf, l2-normalised tf-idf weights and cosine similarities", tol="1e-12")
def test_tfidf_and_cosine_by_hand():
    dtm = _three().terms().tfidf()
    assert dtm.vocabulary == ("fall", "growth", "rates", "rise") and dtm.ids == ("d1", "d2", "d3")
    one, two = math.log(4 / 2) + 1, math.log(4 / 3) + 1  # idf = ln((1 + n)/(1 + df)) + 1, n = 3, df = 1 or 2
    np.testing.assert_allclose(dtm.idf, [one, one, two, two], rtol=0, atol=1e-12)
    d1, d2, d3 = np.array([0, 0, two, two]), np.array([one, 0, two, 0]), np.array([0, one, 0, 2 * two])  # counts x idf
    expected = np.array([d1 / np.linalg.norm(d1), d2 / np.linalg.norm(d2), d3 / np.linalg.norm(d3)])  # rows of length one
    np.testing.assert_allclose(dtm.matrix.toarray(), expected, rtol=0, atol=1e-12)
    cos = dtm.cosine()
    assert cos.loc["d1", "d3"] == pytest.approx(2 * two / np.sqrt(2) / np.linalg.norm(d3), abs=1e-12)
    assert cos.loc["d1", "d2"] == pytest.approx(two * two / (np.sqrt(2) * two * math.hypot(one, two)), abs=1e-12)
    counts = _three().terms()
    np.testing.assert_array_equal(counts.matrix.toarray(), [[0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 2]])
    raw = counts.tfidf(norm="none", smooth=False, sublinear=True)
    np.testing.assert_allclose(raw.matrix.toarray()[2], [0, math.log(3) + 1, 0, (1 + math.log(2)) * (math.log(1.5) + 1)],
                               rtol=0, atol=1e-12)


@pytest.mark.reference("pymetrix_text.DocumentTermMatrix", ref="scikit-learn TfidfVectorizer and cosine_similarity",
                       what="vocabulary, tf-idf weights (words and pairs, min_df=2) and cosine similarities of the "
                            "example corpus", tol="1e-12")
def test_tfidf_equals_scikit_learn(corpus):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    dtm = corpus.terms(Terms(ngrams=(1, 2), min_df=2, max_df=0.9)).tfidf()
    tokens = [corpus.tokens(d) for d in corpus]
    ref = TfidfVectorizer(analyzer=lambda doc: _ngrams(doc, 1, 2), min_df=2, max_df=0.9)
    X = ref.fit_transform(tokens)
    assert dtm.vocabulary == tuple(ref.get_feature_names_out())
    np.testing.assert_allclose(dtm.matrix.toarray(), X.toarray(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(dtm.cosine().to_numpy(), cosine_similarity(X), rtol=0, atol=1e-12)
    sub = corpus.terms(Terms(min_df=3, max_terms=200)).tfidf(sublinear=True, smooth=False, norm="l1")
    X = TfidfVectorizer(analyzer=list, min_df=3, max_features=200, sublinear_tf=True, smooth_idf=False,
                        norm="l1").fit_transform(tokens)
    np.testing.assert_allclose(sub.matrix.toarray(), X.toarray(), rtol=0, atol=1e-12)


@pytest.mark.reference("pymetrix_text.similarity", ref="scikit-learn TfidfVectorizer and cosine_similarity",
                       what="the cosine similarity of each press conference's answers and questions, idf from both "
                            "sides, from one side and from a reference corpus", tol="1e-12")
def test_similarity_equals_scikit_learn(corpus):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    answers, questions = corpus.where(role="answer"), corpus.where(role="question")
    events = list(dict.fromkeys(d.meta["event"] for d in answers))

    def side(c):
        return [[t for d in c if d.meta["event"] == e for t in c.tokens(d)] for e in events]

    left, right = side(answers), side(questions)
    for fit_on, fit_texts in (("both", left + right), ("left", left), (corpus, [corpus.tokens(d) for d in corpus])):
        ref = TfidfVectorizer(analyzer=list).fit(fit_texts)
        expected = np.diag(cosine_similarity(ref.transform(left), ref.transform(right)))
        sim = similarity(answers, questions, pair_by="event", fit_on=fit_on)
        np.testing.assert_allclose(sim.frame.loc[events, "similarity"], expected, rtol=0, atol=1e-12)
    # a reference corpus sets the weights, so it is an input: named in provenance, its confidentiality carried
    from pymetrix.extension import is_confidential

    sim = similarity(answers, questions, fit_on=corpus.mark_confidential())
    assert sim.provenance.spec["reference_fingerprint"] == corpus.fingerprint and is_confidential(sim)
    counts = similarity(answers, questions, weighting="counts")
    from sklearn.feature_extraction.text import CountVectorizer

    cv = CountVectorizer(analyzer=list).fit(left + right)
    np.testing.assert_allclose(counts.frame.loc[events, "similarity"],
                               np.diag(cosine_similarity(cv.transform(left), cv.transform(right))), rtol=0, atol=1e-12)


@pytest.mark.reference("pymetrix_text.DocumentTermMatrix", ref="gensim TfidfModel (smoothed idf ln((1 + n)/(1 + df)) "
                                                               "+ 1, raw counts, unit length) and gensim cossim",
                       what="tf-idf weights and cosine similarities of the example corpus", tol="1e-10")
def test_tfidf_equals_gensim(corpus):
    gensim = pytest.importorskip("gensim")
    from gensim.corpora import Dictionary as GensimDictionary
    from gensim.matutils import cossim

    tokens = [list(corpus.tokens(d)) for d in corpus]
    vocabulary = GensimDictionary(tokens)
    bows = [vocabulary.doc2bow(t) for t in tokens]
    model = gensim.models.TfidfModel(dictionary=vocabulary, wlocal=lambda tf: tf,
                                     wglobal=lambda df, n: math.log((1 + n) / (1 + df)) + 1, normalize=True)
    weights = [model[b] for b in bows]
    dtm = corpus.terms().tfidf()
    column = {t: j for j, t in enumerate(dtm.vocabulary)}
    dense = dtm.matrix.toarray()
    for i, vector in enumerate(weights):
        ours = {vocabulary[k]: dense[i, column[vocabulary[k]]] for k, _ in vector}
        np.testing.assert_allclose([w for _, w in vector], list(ours.values()), rtol=0, atol=1e-10)
        assert np.count_nonzero(dense[i]) == len(vector)
    cos = dtm.cosine().to_numpy()
    for i, j in ((0, 1), (0, 61), (5, 150), (60, 61)):
        assert cossim(weights[i], weights[j]) == pytest.approx(cos[i, j], abs=1e-10)


def test_settings_and_views(corpus):
    with pytest.raises(SpecificationError):
        Terms(ngrams=(2, 1))
    with pytest.raises(SpecificationError, match="no document-term matrix"):
        corpus.terms(Terms(min_df=1000))
    with pytest.raises(SpecificationError, match="already"):
        corpus.terms().tfidf().tfidf()
    vocab = corpus.terms(Terms(vocabulary=("inflation", "growth", "zzz")))
    assert vocab.vocabulary == ("inflation", "growth", "zzz") and vocab.matrix[:, 2].sum() == 0
    dtm = corpus.terms(ngrams=(1, 2), min_df=2)
    assert dtm.terms == Terms(ngrams=(1, 2), min_df=2) and Terms(ngrams=[1, 2]).ngrams == (1, 2)
    top = dtm.top_terms(5, by="year")
    assert set(top["group"]) == {str(y) for y in range(2015, 2027)} and top["rank"].max() == 5
    assert dtm.to_frame(max_terms=10).shape == (200, 10)
    assert dtm.provenance.method["backend"].startswith("scikit-learn") and dtm.summary().title == "Document-term matrix"


def test_direct_answers_are_closer_to_their_questions(corpus):
    """The example corpus's planted property: answers that take up the question's words are more similar to it."""
    sim = similarity(corpus.where(role="answer"), corpus.where(role="question"), pair_by="event", combine=False)
    frame = sim.frame
    same = [a.rsplit("-a", 1)[1] == q.rsplit("-q", 1)[1] for a, q in zip(frame["left"], frame["right"])]
    style = {d.id: d.meta["style"] for d in corpus}
    own = frame[same].assign(style=[style[i] for i in frame[same]["left"]])
    means = own.groupby("style")["similarity"].mean()
    assert means["direct"] > 2 * means["evasive"]
    assert len(frame) == 20 * 9 and sim.entity == "pair" and set(frame.columns) >= {"key", "date", "similarity", "words"}
    with pytest.raises(SpecificationError, match="share a value"):
        similarity(corpus.where(role="answer"), corpus.where(role="question"), pair_by="speaker")
