# Text as data for policy communication: the `pymetrix-text` plugin

> **Status (11 December 2026).** A proposal for the owner, accepted; phases 1 and 2 built (below). The owner decided
> on 3 December that a text-as-data toolkit starts as a first-party plugin ([plugin-split.md](plugin-split.md),
> "Decisions"); this note scopes it. Its outputs are ordinary pymetrix datasets that feed the core's estimators, so
> the plugin needs little from the core (section 9). The owner accepted all twelve recommendations in section 15 on 8
> December 2026. **Phase 1 (section 14) is built** in `packages/pymetrix-text`, with validation checks 1, 2, 5 and 9
> (9 December 2026). **Phase 2 is built** (11 December 2026): `TopicModel` (scikit-learn's variational engine in the
> base install, tomotopy's Gibbs engine as the `[gibbs]` extra), document and sentence level, `shares`, `transform`,
> `compare`, labels, the topic views and dialogs, `conceptual_complexity` under that neutral name (decision 5), and
> checks 3, 4 and 6, with the how-to page *Measure central bank communication and use it in a regression*. Left from
> phase 2: refitting on replay is not compared with the saved topics (a replayed step refits and replaces them), and
> check 6's comparison with the paper's own numbers waits for public replication files. Phases 3-4 are not built.
> Facts marked *(verify)* below are still unchecked.

Design note, 8 December 2026 · a scoping note: what economists who study central bank and policy communication
compute from text, how it maps onto pymetrix, and a staged plan · builds on the extension API
([plugins.md](plugins.md), `pymetrix.plugins.API` 1.16), recorded calls ([commands.md](commands.md)), provenance
([provenance.md](provenance.md)) and results that keep their own numbers ([results-record.md](results-record.md)) ·
scope taken from the owner's review of recent papers by Michael McMahon and co-authors

## The question

Central banks are judged by what they say as much as by what they do, and a growing literature measures that
speech: what monetary policy committees and governors talk about, how hard their statements are to read, whether
they speak about the past or the future, how closely their answers follow journalists' questions, and whether any
of this moves markets or expectations. The measures are built from text and then used as time series: in a
regression of bond yields on statement tone, a local projection of expectations on a surprise in forward guidance,
an event study around press conferences. How should pymetrix let an economist go from a folder of statements to
those series, with the same provenance and replay as the rest of their work, without turning pymetrix into a
general natural-language toolkit?

## Short answer

- **A plugin that ends in datasets.** `pymetrix-text` reads a corpus (documents with dates and metadata), cleans
  it, and computes document-level and sentence-level measures: term counts and tf-idf, cosine similarity, topic
  shares from LDA, dictionary tone, readability and conceptual complexity, and temporal orientation (the share of
  sentences about the future or the past). Each measure arrives as a pymetrix `Dataset` dated by the documents, and
  `to_series` turns it into a regular monthly or quarterly series. From there the core's regressions, VARs, local
  projections, shrinkage estimators and the finance plugin's event studies take over unchanged.
- **Light base, heavy extras.** The base install needs scikit-learn (BSD-3; already pymetrix's `[ml]` extra) and
  nothing else beyond pymetrix's own dependencies: tokenising, sentence splitting, syllable counts, dictionary
  matching, date expressions and tense rules are written in the plugin, in pure Python. Collapsed Gibbs sampling for
  LDA (`tomotopy`, MIT), part-of-speech tagging (`spaCy`, MIT) and transformer embeddings (`sentence-transformers`,
  Apache-2.0, with PyTorch) are optional extras. Nothing GPL is a dependency; the tools the temporal-orientation
  paper used (SUTime, GPL and Java; the Tense-Mood-Voice tool) are not wrapped.
- **No copyrighted text or word lists bundled.** The example corpus is written for the plugin: the statements of a
  fictional central bank. Published dictionaries such as Loughran–McDonald are read from a file the user downloads
  under its own terms. A script, not the package, can fetch public statements whose publisher's terms allow it.
- **Reproducible by construction.** Every step is a recorded call (`text:...`); topic models take a seed and record
  the engine, its version and every setting; results keep their numbers (the topic–term matrix, the vocabulary), so
  a saved project reopens with the same topics without refitting.
- **Validation** against outside references: textstat for readability, scikit-learn and gensim for tf-idf and LDA
  on fixed and simulated corpora, a hand-annotated sample for the temporal tagger, and, where the authors' data are
  public, a published figure.
- **Size:** about 35–50 developer days in four phases (section 14); phase 1 (corpus, terms, similarity, tone,
  readability, series, dialogs) about 10–12.

## Conventions in this note

*(verify)* marks a fact about a paper, a word list or a library's terms that comes from the owner's summary, a
secondary source or memory, to be checked against the primary document before it is coded or tested. The Crystal Ball
and Getting Through papers were read in full on 8 December 2026 for sections 4 and 7; other papers were not; library licences and versions were read from PyPI on 8 December 2026. **Gap** marks something
pymetrix does not provide.

## 1. What the papers compute

The owner's review of McMahon's recent work gives the scope. The measures, and what each needs:

| Measure | What it is | Needs |
| --- | --- | --- |
| **Similarity** | cosine similarity of tf-idf vectors, e.g. between what a governor says and what journalists ask at the same press conference (Byrne, Goodhead, McMahon and Parle, "The Central Bank Crystal Ball", 2023) | a document-term matrix; documents paired by event |
| **Topics** | LDA (Blei, Ng and Jordan 2003) at document or sentence level; topic shares by date; topic shares within future- or past-oriented sentences | a document-term matrix; a seeded, recorded fit |
| **Tone** | counts of words from a dictionary (positive and negative, hawkish and dovish, uncertainty), as shares or net tone | a user-supplied word list; matching that respects phrases and negation |
| **Readability** | Flesch–Kincaid grade, Flesch reading ease, words per sentence, word count | sentence splitting and syllable counts |
| **Jargon** | the share of words in a jargon list | a user-supplied or derived jargon list |
| **Conceptual complexity** | McMahon and Naylor (2023), "Getting through: communicating complex central bank messages": jargon share, adjusted for how dispersed the jargon is within each of ten fixed topics and for how many topics a document covers (section 4) | a jargon dictionary mapping terms to topics |
| **Temporal orientation** | the share of sentences referring to the future and to the past, per document, and topic shares within each; the paper tagged tense with the Tense-Mood-Voice tool and date expressions with SUTime *(verify which paper, and how the two were combined)* | sentence splitting, tense, date expressions resolved against the document's date |
| **Embeddings, text regression** | dense sentence or document vectors; a penalised regression of an outcome on the text (Gentzkow, Kelly and Taddy 2019 survey both) | optional heavy libraries |

All of them are, in the end, a number per document (or per sentence, then per document) on a date. That is the
point of contact with pymetrix.

## 2. What pymetrix has (read from the code, 8 December 2026)

| Need | Where | Status |
| --- | --- | --- |
| Dated datasets with entity axes (a panel of documents by date) | `Dataset`, `Dataset.from_frame(df, time=, freq=, entity=)` | exists |
| Conversion to a lower frequency | `Dataset.to_freq(freq, how=)` | exists, but a period with any sub-period missing becomes NaN; documents on irregular dates need an aggregation that averages what is there (section 6) |
| Lasso, ridge, elastic net with time-series cross-validation; random forests, boosting | `pymetrix.ext.sklearn` (`Lasso`, `ElasticNet`, `Ridge`, `time_series_folds`), through `Equation.fit(method=...)` | exists, on named series in a formula: right for tens of topic shares or tone indices, not for a 20,000-column sparse document-term matrix |
| Local projections, with external instruments | `pymetrix.projections.LocalProjection` | exists |
| VARs, BVARs, local projections of a text index | `VAR`, `BVAR`, `LocalProjection` | exists |
| Event studies of returns around dates | `pymetrix_finance.events.abnormal_returns` (market model, Patell, BMP, Corrado tests) | exists (finance plugin) |
| Staggered and treatment event studies | `pymetrix.treatment.event_study`, `staggered` | exists |
| Seeded random numbers, streams for processes | `random_number_generator`, `seed_sequence` (extension) | exists |
| Recorded calls, dialogs, views, help topics, example datasets, menus, workspaces | `api`, `command`, `register_view`, `add_help_topic`, `ExampleDataset`, `MenuLayout`, `Workspace` (extension) | exists |
| Provenance from inputs, data fingerprints, captured warnings, confidentiality | `input_provenance`, `fingerprint`, `capture`, `is_confidential` (extension 1.13–1.16) | exists |
| Optional libraries imported with an install message | `require` (extension 1.13) | exists |
| Text columns in a dataset; sparse matrices as estimator inputs | `Dataset` holds numeric series (`select_dtypes("number")` in its conversions); estimators take dense designs | **gap**, by design: the plugin keeps text and sparse matrices in its own objects (section 3) |

[plugin-split.md](plugin-split.md) left three things to check when this plugin was scoped: text columns in a
`Dataset`, sparse document-term matrices as inputs to the core's estimators, and the plugin's own extras. This note
answers: text stays out of `Dataset`; sparse matrices stay in the plugin, which hands the core dense, named,
low-dimensional series; heavy libraries are extras (section 8).

## 3. Design principles

1. **Text in, series out.** The plugin owns everything with words in it (`Corpus`, `DocumentTermMatrix`, fitted
   topic models, dictionaries). What leaves it is a `Dataset`. A user who never opens the plugin's objects can
   still use its measures in any core estimator.
2. **Two levels, one key.** Every document has an id, a date and metadata; every sentence has its document's id and
   date and its position. Sentence-level measures aggregate to documents by stated rules (share of sentences, mean,
   or weighted by length), then to periods.
3. **Cleaning keeps numbers and dates.** Policy text is full of "2 per cent", "2.5%", "Q3", "by mid-2027". The
   default cleaning lowercases and strips punctuation but keeps numbers and date expressions as tokens (optionally
   folded to placeholders such as `<num>` and `<year>`), because the temporal tagger and some dictionaries need them.
4. **Every choice is a setting.** Stop-word lists, n-gram ranges, document-frequency cut-offs, the dictionary, the
   topic count, priors, seeds and iterations are fields of frozen dataclasses, shown in forms and saved by the codec,
   as other plugins' settings are.
5. **Pure Python where the method is rules; libraries where it is estimation.** Rules (tokenising, sentence
   splitting, syllables, dictionaries, tense and date patterns) are small, testable and free of licence questions
   when written in the plugin. Estimation (LDA, embeddings) uses established libraries.

## 4. Proposed API

Names are proposals; signatures are sketched, not final. The package is `pymetrix_text`; recorded call ids use the
prefix `text:`.

### Corpus

```python
from pymetrix_text import Corpus, Cleaning

corpus = Corpus.read("statements/", date="filename:%Y-%m-%d",            # a folder of .txt (or .md, .html) files
                     meta={"institution": "Fictional CB", "event": "statement"})
corpus = Corpus.read("speeches.csv", text="text", date="date",            # CSV, JSON or JSON Lines
                     id="id", meta=("speaker", "institution", "event"))
corpus = Corpus.example("fictional_mpc")                                  # the bundled example (section 10)

corpus = corpus.clean(Cleaning(lowercase=True, numbers="keep",            # "keep", "placeholder" or "drop"
                               dates="keep", stopwords="basic",           # "basic" (the plugin's own list), "none", or a file
                               min_length=2, strip_boilerplate=()))       # regular expressions for headers, disclaimers
corpus.where(event="press conference", speaker="Governor")               # a sub-corpus
corpus.sentences()                                                        # a sentence-level corpus, keyed to its documents
corpus.pair(other, by="event")                                            # documents matched by a metadata field or date
corpus.summary()                                                          # documents, sentences, words by date and by field
corpus.to_frame()                                                         # one row per document: id, date, metadata, text
```

- `Corpus` is immutable; `clean`, `where`, `sentences` return new ones and are recorded calls (`text:corpus.read`,
  `text:corpus.clean`, ...).
- **Dates** are calendar days (`datetime.date`); a time of day, where given, is kept in metadata. A document with
  no date is refused unless `date=None` is asked for, in which case measures come back undated.
- **Reading** uses only the standard library for text, CSV and JSON. PDF reading (`pypdf`, BSD-3) is an extra, with
  a warning that extracted text needs checking.
- **Sentence splitting** is the plugin's own rule set (abbreviations such as "Mr.", "e.g.", "U.S.", numbers such as
  "2.5", list items), tested on the example corpus; `pysbd` (MIT, pure Python, no dependencies) is a candidate to
  adopt instead if its rules prove better on policy text (question 6).

### Terms, tf-idf and similarity

```python
from pymetrix_text import Terms, similarity

dtm = corpus.terms(Terms(ngrams=(1, 2), min_df=5, max_df=0.9, vocabulary=None))   # DocumentTermMatrix (scipy sparse)
tfidf = dtm.tfidf(norm="l2", smooth=True, sublinear=False)
dtm.top_terms(n=20, by="date")                                                      # a table

sim = similarity(corpus.where(role="answer"), corpus.where(role="question"),
                 pair_by="event", weighting="tfidf", fit_on="both")                 # Dataset: one row per pair, dated
```

`DocumentTermMatrix` holds the sparse counts, the vocabulary, the document ids and dates, and the settings. It
wraps scikit-learn's `CountVectorizer` and `TfidfTransformer` (with `scikit-learn>=1.5`, the release that fixed
PYSEC-2024-110 in `TfidfVectorizer`, as pymetrix's `[ml]` extra already requires), with the plugin's tokeniser
passed in so cleaning is the same everywhere. `fit_on` says which documents set the idf weights: both sides, one
side, or a separate reference corpus; the paper's choice is to be checked *(verify)*.

### Topic models

```python
from pymetrix_text import TopicModel

lda = TopicModel(topics=10, engine="variational",         # scikit-learn's online variational Bayes (base install)
                 alpha=None, eta=None,                    # priors; None = the engine's default, recorded as used
                 iterations=200, seed=20261208)           # or engine="gibbs": tomotopy's collapsed Gibbs (extra)
fit = lda.fit(dtm)                                         # FittedTopicModel
fit.top_terms(n=15); fit.label({0: "inflation", 3: "labour market"})
fit.shares(level="document")                               # Dataset: topic shares per document, dated
fit.transform(new_dtm)                                     # shares for documents not in the fit, at fixed topics
fit.coherence(); fit.perplexity()                          # diagnostics, in statistics()
```

- **Sentence level.** `lda.fit(corpus.sentences().terms(...))` fits on sentences; `fit.shares(level="document")`
  then averages sentence shares within each document (or `weights="words"`).
- **Reproducibility.** A seed is required (the dialog fills one in, and the call records it); one worker thread by
  default, because a multithreaded fit is not bit-for-bit repeatable. Provenance records the engine, its version,
  every setting including the defaults applied, the vocabulary's fingerprint and the iterations run. The fitted
  topic–term matrix and vocabulary are the result's own numbers (results-record rule), so a saved project shows the
  same topics after reopening even on another library version; refitting on replay is checked against them, and a
  difference is reported rather than silently accepted.
- **Choosing the number of topics** is left to the user, with coherence and held-out perplexity over a grid as a
  helper (`TopicModel.compare(dtm, topics=range(5, 31, 5))`), not an automatic choice.

### Dictionaries and tone

```python
from pymetrix_text import Dictionary, tone

lm = Dictionary.read("LoughranMcDonald_MasterDictionary.csv",            # the user's own copy (section 10)
                     categories={"positive": "Positive", "negative": "Negative", "uncertainty": "Uncertainty"})
hawk = Dictionary({"hawkish": ["tighten*", "inflationary pressure*"], "dovish": ["accommodat*", "ease*"]})
t = tone(corpus, lm, measure="net", per="words", negation=3)              # Dataset: per document, each category and net tone
```

Entries may be words, prefixes (`tighten*`) or phrases; `negation=3` reverses a word's category when "not", "no",
"never" and similar occur in the three words before it (a common rule; its use is a setting, off by default). The
dictionary's file fingerprint and categories go into provenance, so a result says exactly which list made it.

### Complexity

```python
from pymetrix_text import complexity, conceptual_complexity

c = complexity(corpus, measures=("flesch_kincaid", "reading_ease", "words", "words_per_sentence", "jargon_share"),
               jargon=Dictionary.read("jargon.txt"), syllables="rules")    # "rules" (the plugin's) or "pyphen" (extra)
cc = conceptual_complexity(corpus, jargon=Dictionary.read("jargon.csv"),   # term -> one of T topics (user's file)
                           coverage_v=90, components=True)                  # McMahon and Naylor (2023); Dataset
```

Flesch–Kincaid grade is 0.39 × words per sentence + 11.8 × syllables per word − 15.59; reading ease is 206.835 −
1.015 × words per sentence − 84.6 × syllables per word (Kincaid et al. 1975; Flesch 1948). The numbers depend on how
sentences and syllables are counted, so the counters are settings and are named in provenance.

**The conceptual complexity index.** Checked against the paper (McMahon and Naylor, "Getting through:
communicating complex central bank messages", August 2023 draft, section 3.3.2). It has three features, all from a
jargon dictionary in which each term belongs to one of T = 10 fixed topics (monetary policy; inflation; output,
production and supply side; private demand; fiscal policy; open economy; labour market; financial markets; financial
stability and macroprudential policy; other). The topics are this fixed mapping, not a fitted topic model.

1. The proportion of jargon, PoJ_d = (jargon words) / (all words).
2. Within each topic t, a Herfindahl-type concentration of the jargon terms used, psi_t = sqrt(sum_j s_j,t^2), with
   s_j,t each term's share of the topic's jargon count W_t; the topic's count is scaled up as jargon disperses,
   W*_t = W_t / Psi_t with Psi_t = 2^(log10 psi_t) (so a tenfold fall in psi doubles the count).
3. A topic-coverage weight, Phi_d = log10(T + v) / (log10(T + v) - log10 T_d), with T_d the number of topics the
   document covers and v a setting; the paper uses v = 90, so covering all ten topics doubles the count.

The index is MNCC_d = (sum_t W*_t) x Phi_d / (all words); it equals PoJ_d when a document uses one jargon term in one
topic. The function returns the index and each feature (`components=True`), with the paper's equation beside the code.

Two cautions. The draft is marked preliminary and not to be cited without the authors' permission, so the help page
names the measure only once the authors agree, or a published version exists (question 5). And the paper's jargon
dictionary merges the A-Z glossaries of the Economist, the Guardian and Investopedia, whose terms are not ours to
redistribute; the plugin reads a jargon file the user supplies (term, topic), and ships only a small self-written
example.

### Temporal orientation

```python
from pymetrix_text import temporal

tt = temporal(corpus, method="rules", anchor="date", horizon_days=0)   # TemporalResult
tt.sentences()                    # each sentence: future / past / present-or-none, and the evidence (tense cue, date)
tt.shares()                       # Dataset: per document, share of sentences with future and with past references
tt.topic_shares(fit)              # Dataset: topic shares within future-oriented and within past-oriented sentences
```

The approach is set out in section 7.

### Series and the core

```python
from pymetrix_text import to_series

m = to_series(t, freq="M", how="mean", weights="words", fill="none")   # Dataset on a monthly axis
q = to_series(tt.shares(), freq="Q", how="mean")
e = to_series(t, freq="D", how="last", fill="carry")                    # the latest statement's tone, carried to the next
data = to_series(t, freq="M", onto=macro)                               # the measures added to an existing monthly dataset
```

`to_series` averages (or sums, or takes the last of) the documents in each period, with a count series `n_docs`
beside each measure, so empty periods are visible; `fill="carry"` holds a statement's value until the next one,
for measures that describe a stance in force; `onto=` adds the measures to an existing dataset of that frequency
(through `Dataset.add_series`, since a `Dataset` has no join). The result is an ordinary dataset; for example:

```python
from pymetrix import Equation, LocalProjection
from pymetrix.ext.sklearn import ElasticNet

Equation("d10y ~ tone_net + surprise").fit(data)
LocalProjection(response="exp_infl_1y", shock="future_share", horizons=12, controls=("infl", "rate")).fit(data)
Equation("gdp_nowcast_err ~ topic_0 + topic_1 + ... + topic_9").fit(data, method=ElasticNet())
```

and, with the finance plugin, `abnormal_returns(returns, events=corpus.dates(event="statement"), market="mkt")`
takes the statement dates directly.

### Embeddings and text regression (extras)

```python
from pymetrix_text import embed, TextRegression

v = embed(corpus, model="<a local sentence-embedding model>", level="sentence", device="cpu", batch=32)
sim = similarity(a, b, pair_by="event", weighting="embedding", embeddings=v)
reg = TextRegression(target="surprise", features="tfidf", method="elastic_net", folds=5, seed=1).fit(dtm, data)
reg.coefficients(); reg.predictions()       # Dataset of fitted values; terms with their coefficients
```

`embed` runs a model locally through `sentence-transformers`; the model is named by the user, downloaded once by
that library and its name, revision and licence (as the model card gives it) recorded. Nothing is sent to an outside
service. `TextRegression` fits scikit-learn's penalised regressions on the sparse matrix directly (the core's
`Equation` path needs named series, section 2), using the core's expanding-window folds so cross-validation never
uses the future; it returns a result with `coefficients()`, `statistics()` and `observations()` like the core's
learners.

## 5. Objects and results

| Object | Holds | Saved in a project as |
| --- | --- | --- |
| `Corpus` | documents (id, date, metadata, text), sentences when split, the cleaning applied | by reference (source paths and fingerprints, the reading and cleaning recipe) by default, or embedded on request (question 3) |
| `DocumentTermMatrix` | sparse counts, vocabulary, ids, dates, settings | recomputed from its corpus on opening (it is fast and deterministic) |
| `FittedTopicModel` | topic–term matrix, vocabulary, document–topic shares, labels, diagnostics, provenance | its numbers (results-record rule); the library object in `backend_result`, never saved |
| `Dictionary` | categories and entries; the file's fingerprint | its entries, so a project does not depend on the file being present |
| `TemporalResult`, tone, complexity, similarity results | per-sentence and per-document values with evidence | their numbers |
| Measures as data | `Dataset` (documents on a daily axis with an entity axis for the document, or periods after `to_series`) | as any dataset |

Each result registers views (`register_view`): a table of top terms by topic, a heat map of topic shares over time,
a line chart of each measure with document counts, a sentence browser for the temporal tagger and tone (each
sentence with its label and the words that set it, which is how a user checks a rule), and the Provenance tab.

## 6. Dates and frequencies

Documents arrive on irregular dates: eight statements a year, speeches whenever they are given, several on one
day. Document-level measures are a dataset with a daily time axis and an entity axis `document` (so two speeches
on one day are two rows). `Dataset.to_freq` is not the right tool to go further: it sets a period to missing when
any sub-period is missing, which for documents is almost always. `to_series` (above) is the plugin's own
aggregation, with the counts beside it. Whether the core should gain the same option (`to_freq(...,
complete=False)` with a count) is question 9; the plugin does not wait for it.

## 7. Temporal orientation without SUTime

### What the paper used

Checked against the paper (Byrne, Goodhead, McMahon and Parle, "The Central Bank Crystal Ball", Central Bank of
Ireland Research Technical Paper 1/RT/23, section 3): SUTime (Chang and Manning 2012; Stanford CoreNLP's rule-based
temporal tagger; Java; GPL-3.0-or-later, as is its Python wrapper `sutime` on PyPI) for numerical and categorical
references to time, extended with central bank phrases ("short-term", "long-run") and named historical episodes
("Great Depression", "Bretton Woods era") tagged by their dates; and the Tense-Mood-Voice tool of Ramm et al. (2017),
run on the MATE parser's part-of-speech tags, which classifies each verbal complex's tense by rules. A sentence is
future (past) if it has at least one future (past) reference of any kind; it may be both. A document's orientation is
the share of its sentences that are future (past). Temporal topics come from sentence-level LDA (K = 15, collapsed
Gibbs sampling, 1,000 burn-in and 2,000 iterations): a topic's future (past) share is its mean share over the
document's future (past) sentences. The market regressions use an elastic net (alpha 0.99, lambda by 10-fold
cross-validation, controls left unpenalised) summarised over 500 bootstrap draws, with adjusted R^2 from OLS on the
selected variables in each draw; the speech-question similarity is the cosine of tf-idf-weighted document-term
vectors. The tools' licences and the way the TMV tool's tense labels were mapped to past and future in detail are
still to be read *(verify)*. Neither can be a
dependency of a BSD-licensed plugin without changing what users may do with it, and SUTime would bring a Java
runtime, which pymetrix needs only for the optional JDemetra+ bridge.

### The proposal: rules in pure Python, two cue types

For each sentence, with the document's date as the anchor:

1. **Date expressions.** A small grammar written in the plugin finds years ("2027", "in 2019"), quarters ("Q3",
   "the third quarter of 2026"), months ("by June", "in March 2025"), relative expressions ("next year", "last
   quarter", "over the coming months", "in the medium term", "recently", "so far this year") and policy phrases
   ("at its next meeting", "since the last meeting"). Each is resolved to an interval relative to the anchor and
   classed as past, present or future. Unresolvable expressions ("in due course") are classed by a short list, with
   "none" as the default.
2. **Tense cues.** Without a parser: future from modal and periphrastic forms ("will", "shall", "'ll", "is
   expected to", "is projected to", "is likely to", "going to", "should" in its predictive sense only when followed
   by a verb of change, kept as a separate "conditional" flag); past from auxiliaries with participles ("has
   risen", "had been") and a past-tense verb list (irregular verbs listed; regular "-ed" forms checked against a
   short exclusion list of adjectives). With the `[nlp]` extra, spaCy's part-of-speech tags replace the verb
   heuristics (`method="pos"`), using the same cue rules.
3. **Combination.** A sentence is future-oriented if it has a future date or a future tense cue and no stronger
   past signal; past likewise; a sentence with both is "both" and counted in each share (the setting
   `conflicts="both" | "date" | "tense"` says which wins). Every label carries its evidence (the matched words and
   the resolved interval), shown in the sentence browser.

### What is lost

- SUTime's full normalisation (TIMEX3 values for durations, sets such as "every quarter", and anchoring chains
  across sentences): the plugin resolves single expressions against the document date only.
- A parse-based tense, mood and voice analysis: clause boundaries, reported speech ("the Committee noted that
  inflation would..."), subjunctive and conditional mood, and future-in-the-past are approximated by rules and will
  be the main source of errors.
- Other languages: the rules are English only. A second language is a second rule set (question 7).
- Comparability with published numbers: shares will differ from the paper's by the tagger's disagreement rate,
  which the validation measures and the help page states.

### How it is validated

1. **A hand-annotated sample.** About 400 sentences drawn from public statements and the example corpus, labelled
   past / future / both / none by two annotators following a one-page guide; agreement (Cohen's kappa) reported, and
   disagreements resolved. The tagger's precision, recall and F1 by class are a test with thresholds set after the
   first run, and the confusion matrix is published in the help topic.
2. **Against SUTime and the TMV tool, outside the package.** If a collaborator can run the original pipeline on the
   same sentences, its labels are kept as a fixture (data, not code) and agreement with the rules is reported.
   Whether outputs of the GPL tools may be committed as a test fixture is question 8.
3. **A published series.** If the authors' document-level shares or their corpus are public, the plugin's monthly
   future share is compared with their figure: correlation and the mean difference, with a stated tolerance, as the
   multivariate-filter note did with Benes et al.'s Table 4.
4. **Unit tests** for each date pattern and tense cue, with the anchor fixed, including the edge cases above.

## 8. Dependencies and licences

Checked on PyPI on 8 December 2026 (latest version and its declared licence). The plugin itself would be BSD-3-Clause,
as pymetrix and its other plugins are.

| Library | Version | Licence | Role | Proposed status |
| --- | --- | --- | --- | --- |
| pymetrix | ≥ the release with extension API 1.16 | BSD-3-Clause | host | required |
| scikit-learn | 1.9.1 (≥ 1.5) | BSD-3-Clause | `CountVectorizer`, `TfidfTransformer`, `LatentDirichletAllocation`, penalised regressions | required (question 1) |
| SciPy | 1.18.1 | BSD | sparse matrices | already a pymetrix dependency |
| tomotopy | 0.14.0 | MIT | LDA by collapsed Gibbs sampling (and other topic models); NumPy only | extra `[gibbs]` |
| spaCy | 3.8.18 | MIT | part-of-speech tags and lemmas for the tense rules; its trained pipelines are downloaded separately, each under its own licence *(verify the English pipeline's)* | extra `[nlp]` |
| sentence-transformers | 6.3.0 | Apache-2.0 | sentence embeddings | extra `[embeddings]` |
| transformers | 5.27.0 | Apache-2.0 | (brought by sentence-transformers) | extra `[embeddings]` |
| torch | 2.15.0 | Apache-2.0 and BSD-style components | (brought by sentence-transformers); large | extra `[embeddings]` |
| pypdf | 7.3.1 | BSD-3-Clause | reading PDF statements | extra `[pdf]` |
| pyphen | 0.19.0 | GPL-2.0+ or LGPL-2.1+ or MPL-1.1 (the user's choice) | hyphenation-based syllable counts, as textstat uses | extra `[readability]`, taken under MPL-1.1; the default counter is the plugin's own |
| pysbd | 0.3.4 | MIT | rule-based sentence splitting; no dependencies | candidate (question 6) |
| dateparser | 1.5.1 | BSD-3-Clause | parsing absolute dates in metadata and text | not needed for the base; candidate for `Corpus.read`'s date guessing |
| textstat | 0.7.13 | MIT | readability reference (brings pyphen and nltk) | tests only |
| gensim | 4.4.0 | LGPL-2.1-only | LDA and tf-idf reference implementation | tests only (question 2) |
| nltk | 3.10.4 | Apache-2.0 (its corpora and word lists are downloaded separately, under their own terms) | — | not used |
| sutime | 1.0.1 | GPL-3.0-or-later, needs Java and CoreNLP | the paper's date tagger | not used |
| cmudict | 1.1.3 | GPL-3.0-or-later | pronunciation-based syllable counts | not used |
| Unidecode | 1.4.0 | GPL-2.0+ | transliteration | not used (the standard library's `unicodedata` suffices) |
| pysentiment2 | 0.1.1 (2020) | MIT code, but it ships the Loughran–McDonald and Harvard IV lists, whose terms are not those of the code | — | not used |
| recognizers-text-date-time | 1.0.2a2 (2019) | MIT | date expressions | not used: an alpha not released since 2019 |
| timexy | 0.1.3 (2022) | MIT | date expressions as a spaCy component | not used: not maintained, needs spaCy |
| lda | 3.0.2 | MPL-2.0 | collapsed Gibbs LDA | not used (tomotopy covers it with a permissive licence) |

So the base install adds scikit-learn to pymetrix's own dependencies and nothing else. `[all]` for the plugin
would be `[gibbs, readability, pdf]`; `[nlp]` and `[embeddings]` stay out of it because of their size, as `[ha]`
stays out of pymetrix's `[all]`.

## 9. What the plugin needs from the core

| Need | In the core | Reachable now? | To do |
| --- | --- | --- | --- |
| Recording, dialogs, views, help, menus, workspace, example datasets | extension 1.0–1.12 | yes | none |
| Provenance from inputs, fingerprints, warnings | `input_provenance`, `fingerprint`, `capture` | yes (1.13, 1.16) | none |
| Seeds | `random_number_generator`, `seed_sequence` | yes | none |
| Optional libraries | `require` | yes | none |
| Confidential inputs | `is_confidential`, `Provenance.from_inputs(..., confidential=True)` | yes (1.14) | none |
| Expanding-window folds for text regression | `pymetrix.ext.sklearn.time_series_folds` | no: `ext.sklearn` is not a stable module | add `time_series_folds` to the extension (API 1.17, additive; question 4) |
| Aggregating irregular dates with counts | `Dataset.to_freq` requires complete periods | partly | none for the plugin (`to_series`); optional core option, question 9 |
| The docs site shows plugins' help topics | `scripts/build_docs_site.py` imports topics from installed plugins | yes, if the docs workflow installs the plugin | add the plugin to the docs workflow's installs when it is released |

So no core change blocks phase 1. One additive export (1.17) is wanted by phase 4.

## 10. Data, licences of texts, and privacy

- **No copyrighted corpora bundled.** The package and the repository ship no third-party text.
- **The example corpus is written for the plugin.** About 60 short statements and 20 press-conference transcripts
  (opening remarks, questions, answers) of a fictional central bank, 2015–2026, written with known properties: a
  policy cycle (easing, then tightening), a planted rise in jargon in one period, a known mix of past- and
  future-oriented sentences, and journalists' questions that track some answers more closely than others. It is
  BSD-licensed with the code, and its known properties are what several tests check (`Corpus.example(
  "fictional_mpc")`, made by a script with a fixed seed, as `pymetrix-fiscal` makes its fictional country).
- **Public statements by script, not by package.** A script in `packages/pymetrix-text/scripts/` may fetch, for
  example, FOMC statements or ECB press-conference statements for a validation run, only after the publisher's terms
  have been read and recorded in the script's docstring *(verify each: the Federal Reserve Board's and the ECB's
  reuse terms are understood to allow reproduction with attribution, which needs checking before relying on it)*.
  Fetched text stays in the user's cache, not in the repository.
- **Word lists.** Loughran–McDonald's lists are distributed by their authors under terms that, as understood, allow
  academic use and restrict commercial use *(verify)*; the plugin reads a copy the user downloads and names the file,
  its fingerprint and the user-stated source in provenance. The same for the Harvard General Inquirer and published
  hawkish–dovish lists *(verify each)*. The plugin ships only small word lists written for it (stop words, negators,
  a toy hawkish–dovish list for the example) and says so on the help page.
- **People in the text.** Speeches name officials in their public role, but press-conference transcripts also name
  journalists and their outlets. `Corpus.pseudonymise(fields=("speaker",))` replaces names with stable codes, and the
  help page advises it for anything published. A corpus can be marked confidential (internal drafts, minutes before
  release): results made from it are marked through core's provenance (decision 8 of
  [provenance.md](provenance.md)), and the assistant plugin's disclosure rules apply, so no text from it is sent to
  an outside assistant.
- **Models.** Embedding models are downloaded by their library from the model's host under the model's licence;
  the plugin records the model's name and revision and prints its declared licence. It does not choose a default
  model (question 10).

## 11. In the app

A **Text** menu and workspace, as the Fiscal menu is built:

- *Load corpus…* (folder, CSV, JSON; date and metadata columns; a preview of the first documents);
- *Clean corpus…*; *Split into sentences*;
- *Document-term matrix…* (n-grams, cut-offs, tf-idf);
- *Topic model…* (topics, engine, priors, seed, iterations; the top-terms view opens with label fields);
- *Tone…* (dictionary file and categories); *Complexity…*; *Conceptual complexity…*;
- *Temporal orientation…* (opens the sentence browser);
- *Similarity…* (two sub-corpora and the pairing field);
- *Text to time series…* (frequency, aggregation, fill), which puts the dataset in the workspace for the core's
  dialogs;
- *Embeddings…* and *Text regression…*, shown with an install message without the extras.

Each dialog builds its call (`to_call`), so its code preview is the code a user would write. Help topics:
`text-as-data` (overview and workflow), `text-topic-models`, `text-tone-and-dictionaries`, `text-complexity`,
`text-temporal-orientation`, `text-embeddings`, and a how-to page, *Measure central bank communication and use it in
a regression*, that runs from the example corpus to a local projection.

## 12. Validation

1. **Tf-idf and cosine similarity (exact).** On the example corpus with fixed settings, the plugin's tf-idf matrix
   and cosine similarities equal scikit-learn's `TfidfVectorizer` and `cosine_similarity` to 1e-12, and a
   three-document example computed by hand is in the test. gensim's `TfidfModel` with matching options (smoothing,
   normalisation) agrees to 1e-10 *(verify which gensim options correspond)*.
2. **Readability (exact and approximate).** With `syllables="pyphen"` and textstat's sentence rule, Flesch–Kincaid
   and reading ease equal textstat's to 1e-9 on the example corpus; with the plugin's own counters, the mean
   absolute difference is reported and held under a stated bound (about half a grade). The formula is also checked
   on a passage whose words, sentences and syllables are counted by hand.
3. **LDA, reproducibility.** The same seed gives the same topic–term matrix twice in one process and in two
   processes; a saved and reopened project gives identical shares.
4. **LDA, recovery.** Corpora simulated from an LDA with known topics (fixed seed; 500 documents, 10 topics): each
   engine recovers the topics, matched by the Hungarian assignment on Hellinger distance, with every matched
   distance under a stated threshold. scikit-learn (variational), tomotopy (Gibbs) and gensim (variational, test
   only) are run on the same corpus and their matched topics compared with each other.
5. **Dictionary tone (exact).** Counts on self-written sentences covering prefixes, phrases, negation and
   overlapping entries, checked by hand.
6. **Conceptual complexity.** The components on a toy corpus computed by hand; the
   index's ranking of the example corpus's planted high-jargon period; and, if the authors' replication files are
   public, their index for a few documents reproduced within a stated tolerance.
7. **Temporal orientation.** Section 7: annotated sample (F1 by class), unit tests per pattern, and comparison with
   the original pipeline's labels and the published series where available.
8. **Published figure.** The candidate is the temporal-orientation paper's series of future-oriented shares, if its
   corpus is public under usable terms; otherwise a readability series of public statements that a paper reports
   *(verify which papers report one with enough detail)*. A documented example, not a pass/fail test, since corpora
   and cleaning differ.
9. **Into the core.** A small end-to-end test: example corpus → tone and topic shares → `to_series("M")` →
   `Equation.fit` and `LocalProjection.fit`, checking that names, dates, counts and provenance survive, and that the
   whole run replays from its recorded calls.

## 13. Left out, and risks

- **Left out:** web scraping of institutions' sites (beyond the one validation script); languages other than
  English (phase 4 at the earliest); structural topic models and dynamic topic models (could follow in tomotopy's
  extra if asked); large language models as classifiers (no outside service; question 10 covers local models only);
  audio and video of press conferences.
- **Risk: published measures not reproduced.** The papers' tools (SUTime, TMV, possibly their own LDA code) are not
  used, so numbers will differ. Mitigation: measure the difference (section 12) and say so in help and provenance.
- **Risk: scope creep into a general NLP toolkit.** Mitigation: the rule in section 3: the plugin is for measures
  that end as dated series; anything else is a reason to use another library directly.
- **Risk: heavy extras break.** torch and spaCy release on their own schedules; they are extras, tested in a
  separate job, never imported by the base.
- **Risk: licence terms of word lists change.** Nothing bundled; provenance names the user's file.

## 14. Phases and size

| Phase | What | Lines | Days |
| --- | --- | --- | --- |
| 1 | package skeleton (`pyproject`, entry points, `PLUGIN`); `Corpus` (read, clean, where, sentences, pair, pseudonymise); `DocumentTermMatrix`, tf-idf, `similarity`; `Dictionary`, `tone`; `complexity` (FK, reading ease, words, jargon share); `to_series`; the example corpus and its script; dialogs and views for these; the `text-as-data` and tone/complexity help topics; checks 1, 2, 5, 9 | 1,800 | 10–12 |
| 2 (built) | `TopicModel` (variational base; Gibbs extra), document and sentence level, `shares`, `transform`, `compare`, labels; topic views; `conceptual_complexity` (name per question 5); checks 3, 4, 6; the how-to page | 1,400 | 9–13 |
| 3 | `temporal` (date grammar, tense cues, combination, sentence browser), `topic_shares` by orientation; the annotation guide and sample; the `[nlp]` method; checks 7 and 8 | 1,500 | 10–15 |
| 4 | `[embeddings]` (`embed`, embedding similarity), `TextRegression` (needs `time_series_folds` in extension 1.17), the `[pdf]` reader, release and docs workflow | 1,000 | 6–10 |
| **Total** | | **about 5,700** | **about 35–50** |

The annotation in phase 3 needs people, not code: about two days of two annotators' time.

## 15. Open questions for the owner

*Decided (8 December 2026): the owner accepted all twelve recommendations below as written.*

1. **scikit-learn as a base dependency, or the base without it** (sparse counts and tf-idf written on SciPy, LDA
   only with an extra)? *Recommendation:* a base dependency. It is permissive, already pymetrix's `[ml]` extra, gives
   tested tf-idf and variational LDA, and writing those again is wasted effort.
2. **gensim in the test suite** (LGPL-2.1, used only as a reference in tests, never imported by the package)?
   *Recommendation:* yes, in the plugin's test extra only; if the owner prefers no LGPL anywhere, tomotopy and
   scikit-learn cross-check each other instead.
3. **How a corpus is saved in a project:** by reference (paths and fingerprints; small files, but the project needs
   the files) or embedded (portable, larger)? *Recommendation:* by reference by default, as large Parquet files are
   kept, with *Embed corpus in project* as an explicit choice; a missing or changed file is reported on opening.
4. **Extension API 1.17 with `time_series_folds`**, for text regression in phase 4? *Recommendation:* yes, when phase 4
   starts; it is one additive name.
5. **The conceptual complexity index.** The formula is now read from the paper (section 4), but the paper is a 2023
   draft marked not to be cited without the authors' permission, and its jargon list merges glossaries we cannot
   redistribute. *Recommendation:* build it from a user-supplied jargon file, and ask the authors' permission before
   the help page names the index after them; until then, release the three components and the index under a neutral
   name with the reference.
6. **Sentence splitting: the plugin's own rules or `pysbd`?** *Recommendation:* the plugin's own rules in phase 1
   (fewer dependencies, tuned to policy text), with pysbd compared on the annotated sample; adopt it only if it is
   clearly better.
7. **Languages.** English only at first, or a second language early (French or German for the ECB, the Banque de
   France, the Bundesbank)? *Recommendation:* English only until a user asks; keep language-specific rules in one
   module per language so a second one is additive.
8. **Fixtures from GPL tools.** May labels produced by SUTime and the TMV tool on public sentences be committed as a
   test fixture (outputs are data, not the tools' code)? *Recommendation:* yes for labels on public-domain or
   self-written sentences, with a note of how they were made; ask the tools' terms be read first *(verify)*.
9. **A core option `to_freq(..., complete=False)`** that averages what is there and adds counts? *Recommendation:* not
   now; the plugin's `to_series` covers it, and a core change can follow if another user needs it.
10. **Embeddings: a default model or none?** *Recommendation:* none; the user names one, and the help page lists a
    few small permissively licensed sentence-embedding models with their licences as checked at the time of writing
    *(verify each model's licence on its model card)*.
11. **A collaboration with the papers' authors** (plugin-split.md calls this "a possible collaboration") for the
    annotated sentences, the index's formula and replication data? *Recommendation:* yes, before phase 2; it decides
    how much of section 12 can be checked against published numbers.
12. **The name.** `pymetrix-text` (the package `pymetrix_text`, the extra `pymetrix[text]`)? *Recommendation:* yes;
    it is short and matches the other plugins' names.

## References

- Blei, D. M., A. Y. Ng and M. I. Jordan (2003), "Latent Dirichlet allocation", *Journal of Machine Learning Research*
  3, 993–1022.
- Byrne, D., R. Goodhead, M. McMahon and C. Parle (2023), "The Central Bank Crystal Ball: temporal information in
  monetary policy communication", Central Bank of Ireland Research Technical Paper 1/RT/23; CEPR DP17930.
- Chang, A. X. and C. D. Manning (2012), "SUTime: a library for recognizing and normalizing time expressions",
  *Proceedings of LREC 2012*.
- Flesch, R. (1948), "A new readability yardstick", *Journal of Applied Psychology* 32(3), 221–233.
- Gentzkow, M., B. Kelly and M. Taddy (2019), "Text as data", *Journal of Economic Literature* 57(3), 535–574.
- Griffiths, T. L. and M. Steyvers (2004), "Finding scientific topics", *Proceedings of the National Academy of
  Sciences* 101(suppl. 1), 5228–5235.
- Hansen, S., M. McMahon and A. Prat (2018), "Transparency and deliberation within the FOMC: a computational
  linguistics approach", *Quarterly Journal of Economics* 133(2), 801–870.
- Hoffman, M., F. Bach and D. M. Blei (2010), "Online learning for latent Dirichlet allocation", *Advances in Neural
  Information Processing Systems* 23 (the method of scikit-learn's `LatentDirichletAllocation`).
- Kincaid, J. P., R. P. Fishburne, R. L. Rogers and B. S. Chissom (1975), "Derivation of new readability formulas
  for Navy enlisted personnel", Research Branch Report 8-75, Naval Technical Training Command.
- Loughran, T. and B. McDonald (2011), "When is a liability not a liability? Textual analysis, dictionaries, and
  10-Ks", *Journal of Finance* 66(1), 35–65.
- McMahon, M. and M. Naylor (2023), "Getting through: communicating complex central bank messages", draft, August
  2023 (preliminary; not to be cited without the authors' permission).
- Reimers, N. and I. Gurevych (2019), "Sentence-BERT: sentence embeddings using Siamese BERT-networks", *Proceedings
  of EMNLP-IJCNLP 2019*.

Not read for this note: all of the above. The two McMahon papers are cited from the owner's summary; the others are
cited from memory, and their details (pages, issues) are to be checked. DOIs are left out until
`scripts/check_references.py` confirms them. Library licences and versions were read from PyPI on 8 December 2026;
the licences of spaCy's trained pipelines, embedding models and published word lists were not checked.
