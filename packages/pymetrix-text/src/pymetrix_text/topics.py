"""Topic models (docs/design/text-plugin.md, section 4, "Topic models"; phase 2).

``TopicModel`` fits latent Dirichlet allocation (Blei, Ng and Jordan 2003) to a document-term matrix of counts:

- ``engine="variational"`` (the base install): scikit-learn's ``LatentDirichletAllocation``, variational Bayes in
  batch mode (Hoffman, Bach and Blei 2010), one worker;
- ``engine="gibbs"`` (the ``[gibbs]`` extra): tomotopy's collapsed Gibbs sampler (Griffiths and Steyvers 2004), one
  worker, the priors held fixed (no hyperparameter optimisation).

**Reproducible by construction.** A seed is required, and one worker is used, because a multithreaded fit is not
repeatable bit for bit. Provenance records the engine and its version, every setting with the defaults applied, the
vocabulary's fingerprint and the iterations run. The fitted topic-term matrix, the vocabulary and the documents'
shares are the result's own numbers (pymetrix's results-record rule): no library object is kept, so a saved project
shows the same topics after reopening, even with another library version, and ``transform`` works there too.

**Shares of new documents** (``transform``) are found at the fitted topics, deterministically: with the variational
engine, by scikit-learn's own E-step rebuilt from the fitted variational parameters (what its ``transform`` does);
with the Gibbs engine, by the fixed point theta_k = (alpha + sum_w n_w r_wk) / (N + K alpha), r_wk proportional to
theta_k phi_kw, which mirrors the sampler's estimate (n_dk + alpha) / (N + K alpha) with expected counts in place of
sampled ones and does not depend on a seed.

**Diagnostics.** Coherence is UMass (Mimno et al. 2011) as gensim's ``CoherenceModel(coherence="u_mass")`` computes
it: for a topic's top terms w_1, ..., w_n (by weight), the mean over i > j of log((D(w_i, w_j) / N + 1e-12) /
(D(w_j) / N)), with D the number of training documents holding the terms; higher (nearer zero) is more coherent.
Perplexity is exp(-sum_d sum_w n_dw log(sum_k theta_dk phi_kw) / sum n), on the training documents with their shares,
or, in ``TopicModel.compare``, on held-out documents with shares from ``transform`` (an optimistic measure, since
the held-out documents' shares are estimated from the same words).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from pymetrix.extension import api

from .corpus import PLUGIN_LABEL, _derived, _provenance
from .results import TextMeasures

ENGINES = ("variational", "gibbs")
EPSILON = 1e-12  # gensim's, in the UMass confirmation measure


def _gibbs_engine() -> Any:
    try:
        import tomotopy
    except ImportError as exc:
        raise ImportError('engine="gibbs" uses tomotopy (MIT), an optional extra: pip install "pymetrix-text[gibbs]" '
                          '(in a clone, pip install -e "packages/pymetrix-text[gibbs]"); or use engine="variational" '
                          "(scikit-learn), which needs nothing more") from exc
    return tomotopy


def _version(name: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return f"{name} {version(name)}"
    except PackageNotFoundError:
        return name


def vocabulary_fingerprint(vocabulary: Sequence[str]) -> str:
    """The vocabulary identified: the SHA-256 of its terms, in order."""
    return hashlib.sha256("\n".join(vocabulary).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class TopicModel:
    """Latent Dirichlet allocation's settings: ``topics`` (K), ``engine`` (``"variational"``: scikit-learn, the base
    install; ``"gibbs"``: tomotopy, the ``[gibbs]`` extra), the priors ``alpha`` (each document's topic shares) and
    ``eta`` (each topic's terms; None for the engine's default, 1/K for scikit-learn, 0.1 and 0.01 for tomotopy, both
    recorded as used), ``iterations`` (passes over the documents; for Gibbs, sampling sweeps after ``burn_in``) and
    ``seed`` (required)."""

    topics: int = 10
    engine: str = "variational"
    alpha: float | None = None
    eta: float | None = None
    iterations: int = 200
    burn_in: int = 0
    seed: int | None = None

    def __post_init__(self) -> None:
        from pymetrix.errors import SpecificationError

        if int(self.topics) != self.topics or self.topics < 2:
            raise SpecificationError(f"topics is a whole number, 2 or more, not {self.topics!r}")
        if self.engine not in ENGINES:
            raise SpecificationError(f"engine is 'variational' (scikit-learn) or 'gibbs' (tomotopy), not {self.engine!r}")
        for name in ("alpha", "eta"):
            value = getattr(self, name)
            if value is not None and not value > 0:
                raise SpecificationError(f"{name} is a positive number, or None for the engine's default")
        if self.iterations < 1 or self.burn_in < 0:
            raise SpecificationError("iterations is 1 or more; burn_in 0 or more")
        if self.burn_in and self.engine != "gibbs":
            raise SpecificationError("burn_in is for the Gibbs engine")
        if self.seed is not None and (int(self.seed) != self.seed or not 0 <= self.seed < 2**32):
            raise SpecificationError(f"seed is a whole number from 0 to 2**32 - 1, not {self.seed!r}")

    @property
    def provenance(self) -> Any:
        """The settings, in the form results record (a model not yet fitted has no inputs)."""
        return _provenance({}, {**self.settings(), "backend": _backend(self.engine)}, wraps="pymetrix_text.TopicModel")

    def summary(self) -> Any:
        from pymetrix.output import Table

        settings = self.settings()
        return Table(["value"], [[str(v)] for v in settings.values()], index=list(settings), index_name="",
                     title="Topic model (not fitted)",
                     notes=["Fit it to a document-term matrix of counts: model.fit(corpus.terms(min_df=2))."])

    def priors(self) -> tuple[float, float]:
        """(alpha, eta) as the fit uses them, the engine's defaults filled in."""
        if self.engine == "variational":
            default = 1.0 / self.topics
            return (self.alpha or default, self.eta or default)
        return (self.alpha or 0.1, self.eta or 0.01)

    def settings(self) -> dict[str, Any]:
        alpha, eta = self.priors()
        out = {"topics": int(self.topics), "engine": self.engine, "alpha": alpha, "eta": eta,
               "iterations": int(self.iterations), "seed": self.seed}
        if self.engine == "gibbs":
            out["burn_in"] = int(self.burn_in)
        return out

    @api("text:topic_model.fit")
    def fit(self, dtm: Any) -> FittedTopicModel:
        """Fit the topics to ``dtm``, a ``DocumentTermMatrix`` of counts (``corpus.terms(...)``, not its tf-idf): of
        documents, or of sentences (``corpus.sentences().terms(...)``), whose shares ``shares(level="document")``
        then averages within each document."""
        return _fit(self, dtm)

    @api("text:topic_model.compare")
    def compare(self, dtm: Any, topics: Sequence[int] = (5, 10, 15, 20, 25, 30), holdout_every: int = 5,
                n_terms: int = 10) -> TopicComparison:
        """These settings fitted for each number of ``topics``: mean UMass coherence of the top ``n_terms`` terms
        (on all the documents) and perplexity on held-out documents (every ``holdout_every``-th, in date order, left
        out of a second fit). A helper to choose the number of topics, not a choice: read it beside the top terms."""
        from pymetrix.errors import SpecificationError
        from pymetrix.extension import check_cancelled

        _check_counts(dtm)
        grid = sorted({int(k) for k in topics})
        if not grid or grid[0] < 2:
            raise SpecificationError("topics is a list of numbers of topics, each 2 or more")
        if holdout_every < 2:
            raise SpecificationError("holdout_every is 2 or more (every second document held out, or fewer)")
        n = dtm.shape[0]
        held = np.zeros(n, dtype=bool)
        held[holdout_every - 1::holdout_every] = True
        if held.sum() == 0 or held.sum() == n:
            raise SpecificationError(f"{n} documents: too few to hold every {holdout_every}th out")
        train, test = _rows(dtm, ~held), _rows(dtm, held)
        rows = []
        for k in grid:
            check_cancelled()
            model = replace(self, topics=k)
            whole = _fit(model, dtm)
            part = _fit(model, train)
            theta = part._infer(test.matrix)
            rows.append({"topics": k, "coherence": float(np.nanmean(whole.coherence(n_terms).to_numpy())),
                         "perplexity": whole.perplexity(),
                         "heldout_perplexity": _perplexity(test.matrix, theta, part.topic_term)})
        frame = pd.DataFrame(rows).set_index("topics")
        settings = {**self.settings(), "topics": ", ".join(map(str, grid)), "held out": f"every {holdout_every}th document",
                    "coherence": f"UMass, top {n_terms} terms"}
        if self.engine == "variational":  # the default priors depend on the number of topics
            settings.update({k: "1/K" for k in ("alpha", "eta") if getattr(self, k) is None})
        prov = _provenance({"dtm": dtm.corpus, "documents": n, "held_out": int(held.sum()),
                            "vocabulary_fingerprint": vocabulary_fingerprint(dtm.vocabulary)},
                           {**settings, "backend": _backend(self.engine)}, inputs=[dtm],
                           wraps="pymetrix_text.TopicModel.compare")
        return TopicComparison(frame, settings, prov)


def _check_counts(dtm: Any) -> None:
    from pymetrix.errors import SpecificationError

    from .terms import DocumentTermMatrix

    if not isinstance(dtm, DocumentTermMatrix):
        raise SpecificationError(f"a topic model is fitted to a DocumentTermMatrix of counts, not {type(dtm).__name__}")
    if dtm.weighting != "counts":
        raise SpecificationError("fit a topic model to counts (corpus.terms(...)), not to tf-idf weights: LDA models "
                                 "how often each term occurs")


def _rows(dtm: Any, keep: np.ndarray) -> Any:
    index = np.flatnonzero(keep)
    pick = lambda values: tuple(values[i] for i in index) if values else values  # noqa: E731
    return replace(dtm, matrix=dtm.matrix[index], ids=pick(dtm.ids), dates=pick(dtm.dates), meta=pick(dtm.meta),
                   words=pick(dtm.words))


def _backend(engine: str) -> str:
    return _version("scikit-learn") if engine == "variational" else _version("tomotopy")


def _variational_parameters(components: np.ndarray) -> np.ndarray:
    """exp(E[log phi]) under the variational Dirichlet with parameters ``components`` (scikit-learn's
    ``exp_dirichlet_component_``)."""
    from scipy.special import psi

    return np.exp(psi(components) - psi(components.sum(axis=1))[:, None])


def _sklearn_model(components: np.ndarray, alpha: float, eta: float) -> Any:
    """scikit-learn's LDA rebuilt from its fitted variational parameters, for its E-step (``transform``)."""
    from sklearn.decomposition import LatentDirichletAllocation

    k, v = components.shape
    lda = LatentDirichletAllocation(n_components=k, doc_topic_prior=alpha, topic_word_prior=eta, learning_method="batch",
                                    n_jobs=1)
    lda.components_ = components.copy()
    lda.exp_dirichlet_component_ = _variational_parameters(components)
    lda.n_features_in_ = v
    lda.doc_topic_prior_ = alpha
    lda.topic_word_prior_ = eta
    return lda


def _fixed_point(counts: Any, phi: np.ndarray, alpha: float, iterations: int = 500, tol: float = 1e-10) -> np.ndarray:
    """Each row's topic shares at fixed topics ``phi`` (K x V): theta = (alpha + expected counts) / (N + K alpha)."""
    counts = counts.tocsr()
    k = phi.shape[0]
    out = np.full((counts.shape[0], k), np.nan)
    for d in range(counts.shape[0]):
        start, end = counts.indptr[d], counts.indptr[d + 1]
        cols, n = counts.indices[start:end], counts.data[start:end]
        if n.sum() <= 0:
            continue
        p = phi[:, cols]  # K x terms in the document
        theta = np.full(k, 1.0 / k)
        for _ in range(iterations):
            mix = theta @ p
            expected = theta * (p @ (n / np.where(mix > 0, mix, 1.0)))
            new = (alpha + expected) / (n.sum() + k * alpha)
            if np.abs(new - theta).max() < tol:
                theta = new
                break
            theta = new
        out[d] = theta
    return out


def _perplexity(counts: Any, theta: np.ndarray, phi: np.ndarray) -> float:
    counts = counts.tocsr()
    ok = np.isfinite(theta).all(axis=1)
    coo = counts[ok].tocoo()
    if coo.nnz == 0:
        return float("nan")
    prob = np.einsum("ik,ki->i", theta[ok][coo.row], phi[:, coo.col])
    return float(np.exp(-(coo.data * np.log(prob)).sum() / coo.data.sum()))


def umass(binary: Any, top: Sequence[int]) -> float:
    """UMass coherence of the terms ``top`` (column numbers, the highest-ranked first), as gensim computes it."""
    n = binary.shape[0]
    cols = binary[:, list(top)].tocsc()
    df = np.asarray(cols.sum(axis=0)).ravel()
    co = (cols.T @ cols).toarray()
    values = [np.log((co[i, j] / n + EPSILON) / (df[j] / n)) for i in range(1, len(top)) for j in range(i)
              if df[j] > 0]
    return float(np.mean(values)) if values else float("nan")


def _fit(model: TopicModel, dtm: Any) -> FittedTopicModel:
    from pymetrix.errors import SpecificationError
    from pymetrix.extension import report_progress

    _check_counts(dtm)
    if model.seed is None:
        raise SpecificationError("a topic model needs a seed (seed=20261208, say): the fit depends on it, and the seed "
                                 "is recorded so the fit can be repeated")
    counts = dtm.matrix.tocsr().astype(np.float64)
    n, v = counts.shape
    if n < 2 or v < model.topics:
        raise SpecificationError(f"{n} documents and {v} terms: too few for {model.topics} topics")
    alpha, eta = model.priors()
    k = int(model.topics)
    report_progress(0.0, f"fitting {k} topics ({model.engine})")
    empty = np.asarray(counts.sum(axis=1)).ravel() == 0
    extra: dict[str, Any] = {}
    if model.engine == "variational":
        from sklearn.decomposition import LatentDirichletAllocation

        lda = LatentDirichletAllocation(n_components=k, doc_topic_prior=alpha, topic_word_prior=eta,
                                        learning_method="batch", max_iter=int(model.iterations), evaluate_every=-1,
                                        random_state=int(model.seed), n_jobs=1)
        lda.fit(counts)
        components = np.asarray(lda.components_, dtype=float)
        phi = components / components.sum(axis=1, keepdims=True)
        theta = np.asarray(lda.transform(counts), dtype=float)
        extra = {"iterations_run": int(lda.n_iter_), "learning": "batch", "workers": 1}
    else:
        tp = _gibbs_engine()
        vocab = list(dtm.vocabulary)
        mdl = tp.LDAModel(k=k, alpha=alpha, eta=eta, seed=int(model.seed), min_cf=0, min_df=0, rm_top=0)
        mdl.optim_interval = 0  # the priors held as given, so they are what provenance records
        mdl.burn_in = int(model.burn_in)
        placed = []
        for d in range(n):
            start, end = counts.indptr[d], counts.indptr[d + 1]
            words = [vocab[j] for j, c in zip(counts.indices[start:end], counts.data[start:end]) for _ in range(int(c))]
            if words:
                mdl.add_doc(words)
                placed.append(d)
        mdl.train(int(model.burn_in) + int(model.iterations), workers=1)
        used = {w: i for i, w in enumerate(mdl.used_vocabs)}
        index = np.array([used.get(w, -1) for w in vocab])
        totals = np.asarray(mdl.get_count_by_topics(), dtype=float)
        phi = np.empty((k, v))
        for t in range(k):
            dist = np.asarray(mdl.get_topic_word_dist(t), dtype=float)
            row = np.where(index >= 0, dist[np.maximum(index, 0)], eta / (totals[t] + len(used) * eta))
            phi[t] = row / row.sum()
        theta = np.full((n, k), np.nan)
        for d, doc in zip(placed, mdl.docs):  # iterated: tomotopy 0.14 does not index its documents past the first
            theta[d] = np.asarray(doc.get_topic_dist(), dtype=float)
        components = None
        extra = {"iterations_run": int(model.burn_in) + int(model.iterations), "workers": 1,
                 "hyperparameter_optimisation": "off", "simd": str(getattr(tp, "isa", ""))}
    theta[empty] = np.nan
    binary = (counts > 0).astype(np.float64).tocsr()
    order = np.argsort(-phi, axis=1, kind="stable")
    coherence = tuple(umass(binary, order[t, :10]) for t in range(k))
    report_progress(1.0, "fitted")
    settings = {**model.settings(), **extra}
    prov = _provenance({"dtm": dtm.corpus, "documents": n, "terms": v, "level": dtm.level,
                        "vocabulary_fingerprint": vocabulary_fingerprint(dtm.vocabulary),
                        "terms_counted": dtm.terms.describe()},
                       {**settings, "backend": _backend(model.engine),
                        "reference": "Blei, Ng and Jordan (2003)" + ("; Hoffman, Bach and Blei (2010)"
                                                                     if model.engine == "variational" else
                                                                     "; Griffiths and Steyvers (2004)")},
                       inputs=[dtm], wraps="sklearn.decomposition.LatentDirichletAllocation" if model.engine == "variational"
                       else "tomotopy.LDAModel")
    return FittedTopicModel(topic_term=phi, doc_topic=theta, vocabulary=tuple(dtm.vocabulary), ids=tuple(dtm.ids),
                            dates=tuple(dtm.dates), meta=tuple(dtm.meta), words=tuple(dtm.words), level=dtm.level,
                            settings=settings, components=components, coherence_top10=coherence,
                            train_perplexity=_perplexity(counts, theta, phi), corpus=dtm.corpus, provenance=prov)


@dataclass(frozen=True, eq=False)
class FittedTopicModel:
    """A fitted topic model: ``topic_term`` (K x V, each topic's distribution over the ``vocabulary``),
    ``doc_topic`` (each fitted document's topic shares; NaN for a document with no terms), the documents' ``ids``,
    ``dates``, ``meta`` and ``words``, the ``level`` fitted (documents or sentences), ``labels`` (yours, by topic
    number), ``settings`` (the engine's, the defaults filled in) and, for the variational engine, ``components`` (the
    variational parameters, which ``transform`` uses). Its numbers are its own: no library object is kept."""

    topic_term: np.ndarray
    doc_topic: np.ndarray
    vocabulary: tuple[str, ...]
    ids: tuple[str, ...]
    dates: tuple[date | None, ...]
    meta: tuple[Mapping[str, Any], ...] = ()
    words: tuple[int, ...] = ()
    level: str = "document"
    labels: Mapping[int, str] = field(default_factory=dict)
    settings: Mapping[str, Any] = field(default_factory=dict)
    components: np.ndarray | None = field(default=None, repr=False)
    coherence_top10: tuple[float, ...] = ()
    train_perplexity: float = float("nan")
    corpus: str = ""
    provenance: Any = field(default=None, repr=False)

    stage: ClassVar[str] = "results"
    next_steps: ClassVar[tuple[tuple[str, str, str, str], ...]] = (
        ("Topic shares…", "TextTopicShares", "model", "results"), ("Label topics…", "TextLabelTopics", "model", "results"))

    @property
    def topics(self) -> int:
        return int(self.topic_term.shape[0])

    def name_of(self, topic: int) -> str:
        """A topic's label, or "topic k"."""
        return self.labels.get(int(topic), f"topic {topic}")

    def column(self, topic: int) -> str:
        return f"topic_{topic}"

    # -- the topics ------------------------------------------------------------------------------------------------------

    def top_terms(self, n: int = 15) -> pd.DataFrame:
        """Each topic's ``n`` terms of highest probability: one row per topic and rank (topic, label, rank, term,
        weight)."""
        order = np.argsort(-self.topic_term, axis=1, kind="stable")[:, :n]
        rows = [{"topic": t, "label": self.name_of(t), "rank": r + 1, "term": self.vocabulary[j],
                 "weight": float(self.topic_term[t, j])} for t in range(self.topics) for r, j in enumerate(order[t])]
        return pd.DataFrame(rows, columns=["topic", "label", "rank", "term", "weight"])

    @api("text:fitted_topic_model.label")
    def label(self, labels: Mapping[Any, str]) -> FittedTopicModel:
        """The model with topics named: ``label({0: "inflation", 3: "labour market"})`` (topic numbers from 0;
        others keep "topic k"). Labels are yours: the model does not know what a topic is about."""
        from pymetrix.errors import SpecificationError

        named = dict(self.labels)
        for key, value in dict(labels).items():
            try:
                t = int(key)
            except (TypeError, ValueError):
                raise SpecificationError(f"label topics by number (0 to {self.topics - 1}), not {key!r}") from None
            if not 0 <= t < self.topics:
                raise SpecificationError(f"there is no topic {t}: the topics are 0 to {self.topics - 1}")
            if str(value).strip():
                named[t] = str(value).strip()
            else:
                named.pop(t, None)
        return replace(self, labels=named, provenance=_derived(self.provenance, labels={str(k): v for k, v in named.items()}))

    def coherence(self, n: int = 10, dtm: Any = None) -> pd.Series:
        """Each topic's UMass coherence over its top ``n`` terms (see the module's notes), on the training documents'
        terms (computed at the fit for n = 10), or on ``dtm`` (a DocumentTermMatrix whose vocabulary has the terms)."""
        if dtm is None and n == 10 and self.coherence_top10:
            values = list(self.coherence_top10)
        else:
            from pymetrix.errors import SpecificationError

            if dtm is None:
                raise SpecificationError("coherence for other than the top 10 terms needs the counts: coherence(n, dtm)")
            position = {t: i for i, t in enumerate(dtm.vocabulary)}
            binary = (dtm.matrix.tocsr() > 0).astype(np.float64).tocsr()
            order = np.argsort(-self.topic_term, axis=1, kind="stable")[:, :n]
            values = []
            for t in range(self.topics):
                cols = [position.get(self.vocabulary[j], -1) for j in order[t]]
                values.append(umass(binary, cols) if min(cols) >= 0 else float("nan"))
        return pd.Series(values, index=pd.Index([self.name_of(t) for t in range(self.topics)], name="topic"),
                         name="coherence")

    def perplexity(self) -> float:
        """Perplexity on the training documents, with their fitted shares (lower fits better)."""
        return float(self.train_perplexity)

    def statistics(self) -> pd.DataFrame:
        """The fit's diagnostics, a row each (statistic, value, definition): topics, documents, terms, iterations,
        perplexity and mean coherence."""
        rows = [("topics", float(self.topics), "K, the topics fitted"),
                ("documents", float(len(self.ids)), f"the {self.level}s fitted"),
                ("terms", float(len(self.vocabulary)), "the vocabulary's terms"),
                ("iterations", float(self.settings.get("iterations_run", np.nan)), "passes or sweeps run"),
                ("perplexity", self.perplexity(), "exp(-log-likelihood per word) of the training documents"),
                ("coherence", float(np.nanmean(self.coherence_top10)) if self.coherence_top10 else np.nan,
                 "mean UMass coherence of the topics' top 10 terms")]
        return pd.DataFrame(rows, columns=["statistic", "value", "definition"])

    def match(self, other: Any) -> pd.DataFrame:
        """This model's topics matched one to one with ``other``'s (a FittedTopicModel, or a K x V array over the same
        vocabulary) by the Hungarian assignment on the Hellinger distance: a row per topic of this model, with its
        match and their distance (0: the same distribution; 1: no term in common)."""
        from pymetrix.errors import SpecificationError
        from scipy.optimize import linear_sum_assignment

        if isinstance(other, FittedTopicModel):
            position = {t: i for i, t in enumerate(other.vocabulary)}
            missing = [t for t in self.vocabulary if t not in position]
            if missing or len(other.vocabulary) != len(self.vocabulary):
                raise SpecificationError("the two models' vocabularies differ: match models fitted to the same terms")
            theirs = other.topic_term[:, [position[t] for t in self.vocabulary]]
        else:
            theirs = np.asarray(other, dtype=float)
            if theirs.shape[1] != len(self.vocabulary):
                raise SpecificationError(f"other has {theirs.shape[1]} terms; this model has {len(self.vocabulary)}")
        distance = hellinger(self.topic_term, theirs)
        rows, cols = linear_sum_assignment(distance)
        return pd.DataFrame({"topic": rows, "matched": cols, "hellinger": distance[rows, cols]})

    # -- shares ----------------------------------------------------------------------------------------------------------

    def _infer(self, counts: Any) -> np.ndarray:
        alpha = float(self.settings.get("alpha", 1.0 / self.topics))
        counts = counts.tocsr().astype(np.float64)
        if self.components is not None:
            lda = _sklearn_model(self.components, alpha, float(self.settings.get("eta", 1.0 / self.topics)))
            theta = np.asarray(lda.transform(counts), dtype=float)
            theta[np.asarray(counts.sum(axis=1)).ravel() == 0] = np.nan
            return theta
        return _fixed_point(counts, self.topic_term, alpha)

    @api("text:fitted_topic_model.shares")
    def shares(self, level: str = "document", weights: str = "") -> TopicShares:
        """The topic shares as measures by document (``topic_0``, ``topic_1``, ...; each document's add up to 1),
        dated, for ``to_series``. A model fitted to sentences gives them by sentence (``level="sentence"``) or by
        document (``"document"``: the mean of its sentences' shares, by number, or weighted by their words with
        ``weights="words"``)."""
        from pymetrix.errors import SpecificationError

        if level not in ("document", "sentence"):
            raise SpecificationError(f"level is 'document' or 'sentence', not {level!r}")
        if weights not in ("", "words"):
            raise SpecificationError(f"weights is '' (each sentence alike) or 'words', not {weights!r}")
        if level == "sentence" and self.level != "sentence":
            raise SpecificationError("the model was fitted to documents: their shares are by document")
        theta = self.doc_topic
        words = np.asarray(self.words, dtype=float) if self.words else np.ones(len(self.ids))
        if level == "document" and self.level == "sentence":
            frame, ids = _by_document(theta, words, self.meta, self.dates, weights)
            how = "the mean of its sentences' shares" + (", weighted by their words" if weights else "")
        else:
            frame = pd.DataFrame(theta, columns=[self.column(t) for t in range(self.topics)])
            frame.insert(0, "date", list(self.dates))
            frame["words"] = words
            ids = list(self.ids)
            how = "the fitted shares"
        frame.index = pd.Index(ids, name=level)
        return self._measures(frame, level, how, "shares")

    @api("text:fitted_topic_model.transform")
    def transform(self, dtm: Any, level: str = "document", weights: str = "") -> TopicShares:
        """Topic shares of the documents of ``dtm`` (counts), at this model's topics: documents not in the fit (a
        later statement), or a corpus's documents when the model was fitted to its sentences (``dtm`` of sentences and
        ``level="document"``). Terms the model does not know are left out."""
        from pymetrix.errors import SpecificationError

        _check_counts(dtm)
        position = {t: j for j, t in enumerate(self.vocabulary)}
        cols = np.array([position.get(t, -1) for t in dtm.vocabulary])
        known = np.flatnonzero(cols >= 0)
        if not len(known):
            raise SpecificationError("none of the terms of dtm is in the model's vocabulary")
        from scipy.sparse import csr_matrix

        source = dtm.matrix.tocsr()[:, known].tocoo()
        counts = csr_matrix((source.data, (source.row, cols[known][source.col])), shape=(dtm.shape[0], len(self.vocabulary)))
        theta = self._infer(counts)
        words = np.asarray(dtm.words, dtype=float) if dtm.words else np.ones(dtm.shape[0])
        if level == "document" and dtm.level == "sentence":
            frame, ids = _by_document(theta, words, dtm.meta, dtm.dates, weights)
        elif level in ("document", "sentence"):
            frame = pd.DataFrame(theta, columns=[self.column(t) for t in range(self.topics)])
            frame.insert(0, "date", list(dtm.dates))
            frame["words"] = words
            ids = list(dtm.ids)
            level = dtm.level
        else:
            raise SpecificationError(f"level is 'document' or 'sentence', not {level!r}")
        frame.index = pd.Index(ids, name=level)
        unknown = int(np.asarray(dtm.matrix.tocsr()[:, np.flatnonzero(cols < 0)].sum())) if (cols < 0).any() else 0
        out = self._measures(frame, level, "shares at the model's fixed topics", "transform")
        prov = _provenance({"model": dict(self.provenance.spec) if self.provenance is not None else {},
                            "dtm": dtm.corpus, "documents": dtm.shape[0], "terms_not_in_model": unknown},
                           {**dict(self.settings), "made": "transform", "backend": _backend(str(self.settings["engine"]))},
                           inputs=[self, dtm], wraps="pymetrix_text.FittedTopicModel.transform")
        return replace(out, provenance=prov)

    def _measures(self, frame: pd.DataFrame, level: str, how: str, step: str) -> TopicShares:
        terms = self.top_terms(5)
        descriptions = {self.column(t): f"share of {self.name_of(t)} ("
                        + ", ".join(terms[terms["topic"] == t]["term"]) + f"); {how}" for t in range(self.topics)}
        descriptions["words"] = f"words in the {level}"
        measures = tuple(self.column(t) for t in range(self.topics))
        settings = {"engine": self.settings.get("engine"), "topics": self.topics, "level": level, "units": "share",
                    **({"labels": "; ".join(f"{k}: {v}" for k, v in sorted(self.labels.items()))} if self.labels else {})}
        prov = _derived(self.provenance, **{step: how, "level": level})
        return TopicShares(frame, measures, f"topic shares by {level}", settings, descriptions, prov,
                           labels={self.column(t): self.name_of(t) for t in range(self.topics)})

    # -- views -------------------------------------------------------------------------------------------------------------

    def by_period(self) -> pd.DataFrame:
        """Mean topic shares of the fitted documents by year (by quarter for spans under four years): periods down
        the side, topics across."""
        dated = [d for d in self.dates if d is not None]
        if not dated:
            raise ValueError("undated documents: no shares over time")
        frame = pd.DataFrame(self.doc_topic, columns=[self.name_of(t) for t in range(self.topics)])
        span = max(dated).year - min(dated).year
        key = [(str(d.year) if span >= 4 else f"{d.year}Q{(d.month - 1) // 3 + 1}") if d else None for d in self.dates]
        frame["period"] = key
        return frame.dropna(subset=["period"]).groupby("period").mean()

    def summary(self) -> Any:
        from pymetrix.output import Table

        terms = self.top_terms(8)
        coherence = list(self.coherence_top10) or [np.nan] * self.topics
        prevalence = np.nanmean(self.doc_topic, axis=0)
        rows = [[self.name_of(t), f"{prevalence[t]:.3f}", f"{coherence[t]:.2f}",
                 ", ".join(terms[terms["topic"] == t]["term"])] for t in range(self.topics)]
        s = self.settings
        backend = self.provenance.method.get("backend", "") if self.provenance is not None else ""
        notes = [f"Engine: {s.get('engine')} ({backend}); "
                 f"alpha {s.get('alpha'):.4g}, eta {s.get('eta'):.4g}, {s.get('iterations_run')} iterations, "
                 f"seed {s.get('seed')}.",
                 f"Fitted to {len(self.ids):,} {self.level}s and {len(self.vocabulary):,} terms; perplexity "
                 f"{self.perplexity():.1f}. Coherence: UMass over the top 10 terms (nearer zero is more coherent).",
                 f"Made by {PLUGIN_LABEL}."]
        return Table(["mean share", "coherence", "top terms"], [r[1:] for r in rows], index=[r[0] for r in rows],
                     index_name="topic", title=f"Topic model: {self.topics} topics", notes=notes)

    def top_terms_table(self, n: int = 15) -> Any:
        from pymetrix.extension import frame_table

        terms = self.top_terms(n)
        wide = pd.DataFrame({self.name_of(t): list(terms[terms["topic"] == t]["term"]) for t in range(self.topics)},
                            index=pd.Index(range(1, n + 1), name="rank"))
        return frame_table(wide, f"Each topic's {n} most probable terms")

    def plot(self) -> Any:
        """Mean topic shares by period as a heat map (topics down the side)."""
        from pymetrix.figures import Figure, Heatmap, Panel

        table = self.by_period().T
        return Figure((Panel((Heatmap(table, label="mean share", annotate=table.size <= 200, fmt="{:.2f}"),),
                             title="Mean topic shares by period"),),
                      title=f"Topic model: {self.topics} topics", footnote=f"{PLUGIN_LABEL}.")


def hellinger(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The Hellinger distance between each row of ``a`` and each row of ``b`` (distributions): a matrix."""
    ra, rb = np.sqrt(np.asarray(a, dtype=float)), np.sqrt(np.asarray(b, dtype=float))
    return np.sqrt(np.clip(1.0 - ra @ rb.T, 0.0, None))


def _by_document(theta: np.ndarray, words: np.ndarray, meta: Sequence[Mapping[str, Any]], dates: Sequence[Any],
                 weights: str) -> tuple[pd.DataFrame, list[str]]:
    """Sentence shares averaged within each document (by ``meta["document"]``), in the order documents first appear."""
    from pymetrix.errors import SpecificationError

    if not meta or any("document" not in m for m in meta):
        raise SpecificationError("these are not sentences of documents (corpus.sentences()): nothing to average")
    k = theta.shape[1]
    groups: dict[str, list[int]] = {}
    for i, m in enumerate(meta):
        groups.setdefault(str(m["document"]), []).append(i)
    rows = []
    for doc, members in groups.items():
        sub = theta[members]
        ok = np.isfinite(sub).all(axis=1)
        w = (words[members] if weights == "words" else np.ones(len(members)))[ok]
        values = (sub[ok] * w[:, None]).sum(axis=0) / w.sum() if ok.any() and w.sum() > 0 else np.full(k, np.nan)
        rows.append({"date": dates[members[0]], **{f"topic_{t}": float(values[t]) for t in range(k)},
                     "words": float(words[members].sum()), "sentences": float(len(members))})
    return pd.DataFrame(rows), list(groups)


@dataclass(frozen=True, eq=False)
class TopicShares(TextMeasures):
    """Topic shares by document (or sentence): ``topic_0``, ``topic_1``, ... (each row adds up to 1), the date and the
    words; ``labels`` names each column's topic."""

    labels: Mapping[str, str] = field(default_factory=dict)

    title: ClassVar[str] = "Topic shares"

    def plot(self) -> Any:
        """The topics' mean shares by period, stacked as a heat map (topics down the side)."""
        from pymetrix.figures import Figure, Heatmap, Panel

        if "date" not in self.frame.columns or self.frame["date"].isna().any():
            raise ValueError("undated documents: nothing to draw over time")
        from .series import to_series

        span = self.frame["date"]
        freq = "Y" if (max(span).year - min(span).year) >= 4 else "Q"
        data = to_series(self, freq=freq).frame[list(self.measures)]
        table = data.T
        table.index = [self.labels.get(c, c) for c in table.index]
        table.columns = [str(c) for c in table.columns]
        return Figure((Panel((Heatmap(table, label="mean share", annotate=table.size <= 200, fmt="{:.2f}"),),
                             title=f"Mean topic shares by {'year' if freq == 'Y' else 'quarter'}"),),
                      title=f"{self.title}: {self.name}", footnote=f"{PLUGIN_LABEL}.")


@dataclass(frozen=True, eq=False)
class TopicComparison:
    """Topic models with several numbers of topics compared: by number of topics, mean UMass coherence (on all the
    documents), perplexity on the training documents and on held-out ones."""

    frame: pd.DataFrame
    settings: Mapping[str, Any] = field(default_factory=dict)
    provenance: Any = field(default=None, repr=False)

    stage: ClassVar[str] = "results"

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The numbers, a row per number of topics; or one of the views as a frame."""
        if view is None:
            return self.frame.copy()
        from pymetrix.extension import views_frame

        return views_frame(self, view)

    def summary(self) -> Any:
        from pymetrix.output import Table

        f = self.frame
        rows = [[f"{r.coherence:.3f}", f"{r.perplexity:.1f}", f"{r.heldout_perplexity:.1f}"] for r in f.itertuples()]
        notes = [f"{k}: {v}" for k, v in self.settings.items()]
        notes.append("Coherence: higher (nearer zero) is more coherent. Perplexity: lower fits better; held-out "
                     "perplexity uses shares estimated from the held-out documents' own words, so it is optimistic. "
                     "Choose the number of topics by reading the topics too.")
        return Table(["coherence", "perplexity", "held-out perplexity"], rows, index=[str(k) for k in f.index],
                     index_name="topics", title="Topic models compared", notes=notes)

    def plot(self) -> Any:
        from pymetrix.figures import Figure, Line, Panel

        f = self.frame
        return Figure((Panel((Line(f["coherence"], "coherence"),), title="Mean UMass coherence", xlabel="topics"),
                       Panel((Line(f["heldout_perplexity"], "held out"), Line(f["perplexity"], "training")),
                             title="Perplexity", xlabel="topics")),
                      columns=1, title="Topic models compared", footnote=f"{PLUGIN_LABEL}.")


__all__ = ["FittedTopicModel", "TopicComparison", "TopicModel", "TopicShares", "hellinger"]
